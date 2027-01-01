"""按整行写入和分块读取，复核每个 POST 接收块所需的发布记录。"""
from verify import require

WIDTH, PEERS, TILE = 640, 8, 128
READS = ((0, 1728, 1728), (1728, 3456, 3392), (3392, 5120, 5120))


def make_header(token, source, generation):
    require(generation > 0 and 0 <= source < PEERS and 0 <= token < 6, "无效消息")
    return (generation, source, *range(5*token, 5*token+5), generation)


def check_header(data, token, source, generation):
    require(len(data) == 8 and data[0] == data[7] == generation and generation > 0, "代次")
    require(data[1] == source and 0 <= source < 8 and 0 <= token < 6, "来源")
    require(all(divmod(v, 5) == (token, j) for j, v in enumerate(data[2:7])), "列号")


def order(rank, token, reverse):
    hops = reversed(range(PEERS)) if reverse else range(PEERS)
    return [(rank + token + hop) % PEERS for hop in hops]


def verify(build, fence=True):
    require(2476 <= build <= 2481, "构建")
    require(fence, "必须等全部数据写完再发布")
    read_backward, send = divmod(build-2476, 3)
    before = after = 0
    for token in range(6):
        for reverse in (send == 2, send > 0):
            rounds = [order(r, token, reverse) for r in range(PEERS)]
            for seq in (*rounds, *zip(*rounds)):
                require(sorted(seq) == list(range(PEERS)), "重复目的地或轮次冲突")
        writes = []
        for left, right, stop in READS:
            selected = range(left//WIDTH, (right-1)//WIDTH+1)
            spans = []
            for src in reversed(selected) if read_backward else selected:
                lo, hi = max(left, WIDTH*src), min(right, WIDTH*(src+1))
                require(lo < hi and lo % 16 == hi % 16 == 0, "读取对齐")
                spans.append((lo, hi))
                record = make_header(token, src, 37)
                check_header(record, token, src, 37)
                blocks = range((lo % WIDTH)//TILE, ((hi-1) % WIDTH)//TILE+1)
                require(all(record[2+b] == 5*token+b for b in blocks), "缺列")
                before += len(blocks)
                after += 1
            spans.sort()
            require(spans[0][0] == left and spans[-1][1] == right and
                    all(a[1] == b[0] for a, b in zip(spans, spans[1:])), "接收块不完整")
            writes.extend(range(left, stop))
        require(writes == list(range(WIDTH * PEERS)), "写回重复或缺失")
    return before, after, 6*8*5*32, 6*8*32


if __name__ == "__main__":
    for n in range(2476, 2482):
        print(n, verify(n))
