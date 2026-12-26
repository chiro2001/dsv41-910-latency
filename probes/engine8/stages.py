"""Offline helper for the rank-zero dummy traces."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'deploy/ascend'))
from stages910 import analyze, dump_table, kernel_table, operations, stages, main

if __name__ == '__main__':
    main()
