"""Recompute the byte ranges and coverage of a successful scatter_probe.check run."""
import csv
import sys

from scatter_probe import draft_plan, plan


def summary(draft=False):
    yield ('blocks', 'page_bytes', 'rows_per_page', 'width', 'flat', 'graphs',
           'replays', 'writes', 'ignored_slots', 'writes_above_4gib', 'max_byte')
    for p, sizes in (draft_plan() if draft else plan()):
        high = ignored = written = highest = 0
        for rows in sizes:
            for variant in range(3):
                for page, index in p.coords(rows, variant):
                    if page < 0:
                        ignored += 1
                        continue
                    start, width = p.span(page, index)
                    highest = max(highest, start + width - 1)
                    high += start >= 2**32
                    written += 1
        yield (p.blocks, p.stride, p.page, p.width, int(p.flat), len(sizes),
               len(sizes) * 3, written, ignored, high, highest)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true")
    csv.writer(sys.stdout, lineterminator='\n').writerows(summary(parser.parse_args().draft))
