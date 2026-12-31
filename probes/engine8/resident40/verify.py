"""集中运行四组主机测试，不导入设备内核。"""

from pathlib import Path
import sys
import unittest


def main():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root.parents[2]))
    suite = unittest.TestSuite()
    for name in ('replay', 'kernel', 'tail', 'schedule'):
        tests = unittest.TestLoader().discover(str(root / name))
        if not tests.countTestCases():
            raise RuntimeError(f'{name} 缺少测试')
        suite.addTests(tests)
    return unittest.TextTestRunner().run(suite).wasSuccessful()


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
