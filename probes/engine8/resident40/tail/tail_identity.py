"""六个 T5 文件的离线 SHA-256 复核。只读，不加载代码或动态库。"""
from hashlib import sha256
from pathlib import Path
import re


ROLES = {"hook", "audit", "layout", "ipc", "entry", "ffn"}


def _digest(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("签名项必须是包内相对路径")
    path = Path(root)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("包目录异常")
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("签名路径不允许符号链接")
    if not path.is_file():
        raise ValueError("签名项必须是普通文件")
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(source, deployed, names, pins, mode, *, check_hook=None):
    """外部受信清单指定六个角色及原始摘要。采集版只允许替换 hook 的预期值。"""
    if set(names) != ROLES or set(pins) != ROLES or len(set(map(Path, names.values()))) != 6:
        raise ValueError("必须明确六个独立文件及其原始摘要")
    if mode not in ("on", "check") or (mode == "on" and check_hook is not None):
        raise ValueError("正式模式不接受采集版摘要")
    if any(not re.fullmatch("[0-9a-f]{64}", x) for x in pins.values()):
        raise ValueError("需要完整的 SHA-256")
    expected = dict(pins)
    if check_hook is not None:
        if not re.fullmatch("[0-9a-f]{64}", check_hook):
            raise ValueError("采集版摘要无效")
        expected["hook"] = check_hook
    for root in (source, deployed):
        for role, name in names.items():
            if _digest(root, name) != expected[role]:
                raise ValueError(f"{role} 文件与受信清单不符")
    return expected
