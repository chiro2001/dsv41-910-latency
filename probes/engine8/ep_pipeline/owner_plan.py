"""CPU reference for pair-local compute IDs and canonical EP8 merge ownership."""
import numpy as np


def plan(ids, copies, pair):
    """Return physical-slot indices, merge metadata and the transfer."""
    ids = np.asarray(ids)
    copies = np.asarray(copies)
    if (ids.shape != (6, 6) or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0 or ids.max() >= 384 or not 0 <= pair < 4
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
        raise ValueError('Invalid Top6 inputs')
    if (copies.shape != (2, 3) or not np.issubdtype(copies.dtype, np.integer)
            or copies.min() < 0 or copies.max() >= 48
            or np.any(np.diff(np.sort(copies, axis=1), axis=1) == 0)):
        raise ValueError('Expected three distinct local IDs per owner')
    local = ids.astype(np.int32).reshape(-1)-pair*96
    owners = local//48
    slots = local%48
    live = np.stack([np.bincount(slots[owners == i], minlength=48) for i in range(2)])
    count = np.count_nonzero(live, axis=1)
    src = int(count[1] > count[0])
    dst = 1-src
    quota = (count[src]-count[dst])//2
    # Never alias a foreign global ID with a replica. Compute IDs are private
    # and zero-based. The high sentinel stays out of the 51-bit active mask.
    compute = np.where(owners[None] == np.arange(2)[:, None], slots[None], 255)
    moved = []
    for i, eid in enumerate(copies[src]):
        hits = int(live[src, eid])
        if quota and hits and len(moved)+hits <= 4:
            rows = np.flatnonzero((owners == src) & (slots == eid))
            compute[src, rows] = 255
            compute[dst, rows] = 48+i
            moved.extend(rows.tolist())
            quota -= 1
    merge_idx = np.full((2, 36), -1, dtype=np.int32)
    merge_tag = np.full((2, 36), -1, dtype=np.int32)
    work = []
    for lane in range(2):
        order = np.argsort(compute[lane], kind='stable')
        order = order[compute[lane, order] < 51]
        work.append(order)
        # Rows received from the other lane follow all retained local rows.
        restored = order[owners[order] == lane].tolist()
        if lane == src:
            restored += moved
        merge_idx[lane, restored] = np.arange(len(restored))
        expert = slots[restored]
        merge_tag[lane, :len(restored)] = (expert << 8) | live[lane, expert]
    if moved and work[dst][-len(moved):].tolist() != moved:
        raise ValueError('Replica rows not contiguous')
    return compute, work, merge_idx, merge_tag, src, moved


def verify(ids, copies, pair):
    compute, work, index, tags, src, moved = plan(ids, copies, pair)
    original = np.asarray(ids).reshape(-1)
    for lane, order in enumerate(work):
        base = (2*pair+lane)*48
        # Index the physical weights and identify the global expert in each row.
        table = np.r_[base+np.arange(48), (2*pair+1-lane)*48+copies[1-lane]]
        if not np.array_equal(table[compute[lane, order]], original[order]):
            raise ValueError('Mismatched expert identity')
        rows = np.r_[order, np.asarray(moved, dtype=int)] if lane == src else order[:len(order)-len(moved)]
        local = np.flatnonzero(original//48 == 2*pair+lane)
        if (len(rows) != len(local) or not np.array_equal(np.flatnonzero(index[lane] >= 0), local)
                or np.any(index[lane, local] >= len(rows))
                or not np.array_equal(rows[index[lane, local]], local)):
            raise ValueError('Mismatched row identity')
        uid = original[local]
        expected = (uid%48 << 8) | np.bincount(original, minlength=384)[uid]
        if not np.array_equal(tags[lane, index[lane, local]], expected):
            raise ValueError('Mismatched bias or hit count')
    return len(moved)
