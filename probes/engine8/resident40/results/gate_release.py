"""门控退出时，共享专家写回、六行掩码和量化结果到 W1 的依赖。"""
from graphlib import TopologicalSorter
from verify import require


def dependencies(build, *, omit=-1, no_fix=False, skip=-1, premature=False):
    require(2681 <= build <= 2692, "门控交接构建")
    key = (build-2681) % 6
    paired = key >= 2
    defer = key in (3, 5)
    graph = Edges()
    for c in range(24):
        graph.add("all_logits", ("gate", c))
        # 12～23 号核还有一到两次共享投影写回。
        source = ("gate", c)
        if c >= 12:
            source = ("shared", c)
            graph.add(source, ("gate", c))
        graph.add(("drain", c), source)
        graph.add(("notify", c), "all_logits")
        if paired and not no_fix:
            graph.add(("notify", c), ("drain", c) if key >= 4 else source)
    for v in range(48):
        finish = ("out", v)
        graph.add(finish, ("notify", v//2))
        if 18 <= v < 24:
            graph.add(("top", v-18), ("notify", v//2))
            graph.add(finish, ("top", v-18))
        if 30 <= v < 36:
            graph.add(finish, ("packed", v-30))
        if v != omit:
            graph.add("join", finish)
        if v < 6:
            graph.add(("shared_act", v), "join")
    for c in range(24):
        if not paired:
            graph.add("join", ("drain", c))
        if c != skip:
            graph.add(("release", c), "join")
        graph.add(("init", c), ("drain", c))
        if not defer:
            graph.add(("init", c), ("release", c))
        graph.add(("read", c), ("init", c))
        if defer and not premature:
            graph.add(("read", c), ("release", c))
    path = {}
    for node in graph.static_order():
        parents = graph.parents[node]
        path[node] = set(parents)
        for p in parents:
            path[node].update(path[p])
    for c in range(24):
        deps = path["read", c]
        require(all((k, t) in deps for t in range(6) for k in ("packed", "top")),
                "掩码或激活不可见")
        require(("drain", c) in deps, "片上存储过早覆盖")
        require(all(("out", v) in deps for v in range(48)), "遗漏向量核")
    for v in range(6):
        require(all(("shared", c) in path["shared_act", v] for c in range(12, 24)),
                "共享投影尚未写回")
    return path


class Edges(TopologicalSorter):
    def __init__(self):
        self.parents = {}
        super().__init__()

    def add(self, node, *parents):
        super().add(node, *parents)
        self.parents.setdefault(node, set()).update(parents)
        for parent in parents:
            self.parents.setdefault(parent, set())
