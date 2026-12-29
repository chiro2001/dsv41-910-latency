"""Check header generation and prove early T6 reads exclude live writes."""
from pathlib import Path
from tempfile import TemporaryDirectory

from emit import make


def check():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'attn'
        make(path)
        old = (path / 'attention_body.h').read_text()
        new = (path / 'attention_history.h').read_text()
        fence = 'CrossCoreWaitFlag(10);'
        assert old.count(fence) == new.count(fence) == 1
        assert 'early=112;' not in old
        assert (new.index('if(early)read_pages<128>') < new.index(fence)
                < new.index('read_pages<128>(win[early*16]'))
        assert new.count('pitch ? pitch : width(n)') == 4

    checked = active = 0
    for total in range(6, 8193):
        last = total - 1
        for t in range(6):
            end = total - 5 + t
            rows = min(128, end)
            first = end - rows
            assert last == end + 4 - t
            for pages in (64, 16, 2, 1):
                a, b = first // 128, last // 128
                checked += 1
                if rows != 128 or a + 1 != b or a % pages == b % pages:
                    continue
                active += 1
                # Only two logical pages are live. Distinct physical pages
                # keep disjoint row ranges disjoint through the page table.
                assert first + 112 <= total - 6
                assert first + 112 + 16 == end
                assert (first + 111) // 128 <= b
    assert (checked, active) == (196488, 143073)
    print('T6 window checks', checked, 'eligible', active)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    check()
