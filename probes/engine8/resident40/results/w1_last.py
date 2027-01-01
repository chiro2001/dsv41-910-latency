"""检查 W1 两专家尾波的 64 列块、跨面读取和输出映射。"""
from verify import require


def layout(mode):
    require(0 <= mode <= 5, "尾波策略")
    for c in range(20):
        if mode == 0:
            if c == 8:
                yield c, 1, 576, 192
            elif 15 <= c <= 17:
                yield c, 1, 768+(c-15)*128, 128
            elif c != 19:
                v = {18: 8, 4: 11, 11: 4}.get(c, c)
                yield c, v//10, v//5%2*576+v%5*128, 64 if v%5 == 4 else 128
        elif mode == 5:
            yield c, c//10, c//5%2*576+c%5*128, 64 if c%5 == 4 else 128
        else:
            if c >= 18 and (mode != 4 or c != 18) or mode == 4 and c == 11:
                continue
            v = (c, c%2*9+c//2, c%3*6+c//3, 11 if c == 18 else c)[mode-1]
            yield c, v//9, v%9*128, 128


def blocks(expert, col, width):
    require(width in (64, 128, 192) and col % 64 == 0 and 0 <= col <= 1152-width, "列")
    plane = expert*18+col//64
    base, lane = divmod(plane, 3)
    if width == 192:
        require(lane == 0, "整面起点")
    for k in range(80):
        src = base*240+k*3+lane
        for j in range(width//64):
            actual = src+j if lane+j < 3 else src+240-2
            face, local = divmod(plane+j, 3)
            require(actual == face*240+k*3+local, "跨面读址")
            yield actual
