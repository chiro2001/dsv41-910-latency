"""POST 在目的路或列上分工，核验写入集合、生产者代价与等待范围。"""
from itertools import product
from post_overlap import graph
from verify import require


def senders(build, rank, token):
    require(2633 <= build <= 2644 and 0 <= rank < 8 and 0 <= token < 6, "广播配置")
    choice = (build-2633) % 6
    groups = (1, 2, 4, 2, 4, 1)[choice]
    for k in range(groups):
        peers = range(k, 8, groups) if choice in (3, 4) else range(k*8//groups, (k+1)*8//groups)
        order = tuple((rank+token+p) % 8 for p in peers)
        if choice == 5:
            for j in range(5):
                yield token*5+j, (j,), order
        else:
            yield token+k*6, tuple(range(5)), order


def verify(build, *, drop=False, duplicate=False):
    for terminal in (True, False):
        graph(4*int(build >= 2639), terminal)
    columns, writes, widths, fan = 0, 0, [], []
    for src in range(8):
        occupied = set()
        for t in range(6):
            marked = set()
            for core, chunks, peers in senders(build, src, t):
                require(0 <= core < 30 and core not in occupied, "发送核冲突")
                occupied.add(core)
                require(chunks == tuple(range(min(chunks), max(chunks)+1)), "列块不连续")
                widths.append(128*len(chunks))
                fan.append(len(peers))
                columns += widths[-1]
                writes += len(peers)
                # 同一核排空自己面向全部目标的数据写入后才逐路发标记。
                drained = set(product(peers, chunks))
                for dest, chunk in product(peers + peers[:int(duplicate)], chunks):
                    if drop and not dest and not chunk:
                        continue
                    key = dest, chunk
                    require(key in drained and key not in marked, "未写先发或重复")
                    marked.add(key)
            require(marked == set(product(range(8), range(5))), "缺失或越界")
    # 每路六行。只统计归并列次数、数据写指令数和单核上限。
    return columns//8, writes//8, max(widths), max(fan)


if __name__ == "__main__":
    for b in range(2633, 2645):
        print(b, *verify(b))
