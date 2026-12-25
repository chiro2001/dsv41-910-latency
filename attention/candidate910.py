"""CPU tests for the 1214 indexer. No torch_npu import or device required."""
from __future__ import annotations

import json
import torch

TOPK = 512
CTILE = 512
BSIZE = 8
BUDGET = 2048


def all_selected(cap, ratio):
    # cap includes the entire current query block.
    return 0 <= cap and ratio in (1, 2) and cap // ratio <= TOPK


def complete_coverage(cap, ratio=1):
    return 0 <= cap and ratio in (1, 2) and (cap // ratio + BSIZE - 1) // BSIZE <= BUDGET


def chronological(selected, positions, ratio):
    valid = (selected >= 0) & (selected < ((positions + 1) // ratio).unsqueeze(-1))
    kept = torch.where(valid, selected, 8192)
    # Reproduce the bit-key encoding in the short 0..8191 postprocess kernel.
    keys = (kept.to(torch.int32) + 0x3F800000).view(torch.float32)
    sorted_ids = keys.sort(-1).values.view(torch.int32) - 0x3F800000
    return sorted_ids.masked_fill(sorted_ids == 8192, -1), valid.sum(-1)


def query_fixture(length=1536, kind="independent", seed=1291):
    """One [6,32,128] query block and one contiguous logical INT8 key table.

    The independent-head case has exactly 192 blocks at the final query.
    Source order starts at the pinned last block, followed by blocks 0..190.
    The consumer's best 512 tokens all live in the third scan tile.
    """
    gen = torch.Generator().manual_seed(seed)
    def rand8(*dims):
        return torch.randint(-110, 111, dims, dtype=torch.int8, generator=gen)
    key = torch.zeros(length, 128, dtype=torch.int8)
    q1 = torch.zeros(6, 32, 128, dtype=torch.int8)
    q2 = torch.zeros_like(q1)
    scale1 = torch.ones(6, 32, dtype=torch.float16)
    scale2 = torch.ones_like(scale1)
    kscale = torch.ones(length, 1, dtype=torch.float16)
    w1 = torch.zeros_like(scale1)
    w2 = torch.zeros_like(scale1)
    if kind in ("independent", "boundary_tie", "same"):
        if length != 1536:
            raise ValueError("The controlled case uses exactly three 512-token tiles")
        block = torch.arange(length) // BSIZE
        rank = (block + 1) % 192
        # Scores 192..1 via a single 128-wide INT8 dot with no rounding.
        score = 192 - rank
        key[:, 0] = score % 100
        key[:, 1] = score // 100
        key[:, 2] = torch.where(rank < 64, 30, torch.where(rank < 128, 1, 60))
        if kind == "boundary_tie":
            key[:, 2].fill_(1)
        q1[:, 0, 0] = 1
        q1[:, 0, 1] = 100
        q2[:, 0, 2] = 1
        if kind == "same":
            q2.copy_(q1)
        w1[:, 0] = w2[:, 0] = 1
    elif kind in ("random", "repeated"):
        key = rand8(length, 128)
        q1 = rand8(6, 32, 128)
        q2 = rand8(6, 32, 128)
        if kind == "repeated":
            key[:] = key[:64].clone()[torch.arange(length) % 64]
        else:
            kscale = (torch.rand((length, 1), generator=gen) / 64 + 0.001).half()
        scale1 = (torch.rand((6, 32), generator=gen) / 64 + 0.001).half()
        scale2 = (torch.rand((6, 32), generator=gen) / 64 + 0.001).half()
        w1 = (torch.randn((6, 32), generator=gen) / 64).half()
        w2 = (torch.randn((6, 32), generator=gen) / 64).half()
    else:
        raise ValueError(kind)
    return key, kscale, (q1, scale1, w1), (q2, scale2, w2)


def scores(key, kscale, query):
    q, qs, w = query
    raw = (q[-1].float() @ key.float().t()).relu()
    return (raw * (qs[-1].float() * w[-1].float()).unsqueeze(1)).sum(0) * kscale[:, 0].float()


def source_order(s):
    n = s.numel()
    nb = (n + BSIZE - 1) // BSIZE
    padded = torch.full((nb * BSIZE,), -torch.inf)
    padded[:n] = s
    blocks = padded.view(nb, BSIZE).amax(1)
    blocks[-1] = torch.inf
    ranked = torch.argsort(blocks, descending=True, stable=True)[:BUDGET]
    ids = (ranked[:, None] * BSIZE + torch.arange(BSIZE)).reshape(-1)
    return ids[ids < n]


def pick(s, ids):
    ranked = torch.argsort(s[ids], descending=True, stable=True)[:TOPK]
    return ids[ranked]


def consumer_nonsplit(s, order, early):
    # Model the single-partition 512-position scan, not the >2560 FD path.
    assert order.numel() <= 5 * CTILE
    best = torch.empty(0, dtype=torch.int64)
    visited = 0
    for tile in order.split(CTILE):
        visited += 1
        if early and best.numel() == TOPK and s[tile].max() < s[best[-1]]:
            break
        best = pick(s, torch.cat((best, tile)))
    return best.sort().values, visited


def check_cases():
    for case in ("same", "independent", "boundary_tie"):
        key, ks, q1, q2 = query_fixture(kind=case)
        order = source_order(scores(key, ks, q1))
        assert torch.equal(order.sort().values, torch.arange(1536))
        s = scores(key, ks, q2)
        full = pick(s, torch.arange(s.numel())).sort().values
        normal, _ = consumer_nonsplit(s, order, False)
        early, seen = consumer_nonsplit(s, order, True)
        if case == "same":
            assert torch.equal(full, early)
        elif case == "independent":
            assert seen == 2 and torch.equal(full, normal)
            assert torch.equal(full, torch.arange(1016, 1528))
            assert torch.equal(early, torch.cat((torch.arange(504), torch.arange(1528, 1536))))
            assert s[full].min() == 60 and s[early].max() == 30
        else:
            assert not torch.equal(full, normal)
        print(json.dumps({"case": case, "blocks": 192, "visited_tiles": seen,
                          "full_only": int((~torch.isin(full, early)).sum()),
                          "full_only_without_break": int((~torch.isin(full, normal)).sum())}))


def verify():
    torch.set_num_threads(2)
    assert all_selected(512, 1) and not all_selected(513, 1)
    assert all_selected(1025, 2) and not all_selected(1026, 2)
    assert complete_coverage(8192) and complete_coverage(16384) and not complete_coverage(16385)
    for r in (1, 2):
        # All six-token starts inside 8192, including partial C2 groups.
        ends = torch.arange(6, 8193)
        pos = ends[:, None] - torch.arange(6, 0, -1)
        counts = (pos + 1) // r
        assert torch.all(counts[:, -1] == ends // r)
        assert torch.all((counts + 7) // 8 <= 1024)
        assert torch.equal((counts <= TOPK).all(-1), ends <= (TOPK + 1) * r - 1)
        test = torch.tensor([-1, 0, 1, 510, 511, 512, 1024, 1025, 8190, 8191])
        cols = torch.randint(-32, 8250, (test.numel(), 512), dtype=torch.int32)
        ids, lengths = chronological(cols, test, r)
        for j, p in enumerate(test):
            expected = sorted(k for k in cols[j].tolist() if 0 <= k < int((p + 1) // r))
            assert len(expected) == lengths[j]
            assert ids[j].tolist() == expected + [-1] * (512 - len(expected))
    check_cases()
    print("PASS all 8,187 starting positions, both ratios, masked chronological sort and counterexamples")


if __name__ == "__main__":
    verify()
