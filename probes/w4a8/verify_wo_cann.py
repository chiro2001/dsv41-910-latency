"""Replay the accounting for two native tiling budgets on a 24-Cube A3."""
import json
from pathlib import Path
from statistics import median


def verify(root):
    checked = 0
    for cubes, ordered, sequential, down in [(20,'e','g','f'), (24,'d','c','b')]:
        data = [json.loads(line) for line in (root/f'wo_cann{cubes}.jsonl').read_text().splitlines()]
        assert len(data) == 6
        for i, row in enumerate(data):
            layout = ['2/2','29/29','2/29'][i//2]
            assert row['cores'] == dict(physical=[24,48], effective=[cubes, cubes*2], grid=cubes)
            assert row['seed'] == 6202 + i//2 and row['t'] == 6 - i%2
            assert row['mixed'] == (i >= 4) and row['nz'] == (i//2 == 1)
            assert row['capture'] and row['layers'] == 40 and row['replays'] == 32
            assert row['errors'] == 0 and row['checked'] == row['t'] * 32 * 40 * 3 * 6144
            checked += row['checked']
            c = row['coverage']
            assert not c['rejected'] and c['layouts'] == {layout:40}
            for side, tag in [('a', sequential if row['nz'] else ordered), ('b', down)]:
                for t in (6,5):
                    key = side + str(t)
                    assert c[key] == (40 if t >= row['t'] else 0)
                    assert c['paths'][key] == ({tag:40} if c[key] else {})
            assert len(row['us']) == 4 and all(len(v) == 32 and min(v) > 0 for v in row['us'])
            assert list(map(median,row['us'])) == row['median_us']
            print('Wo CANN limit',cubes,layout,row['t'],*[round(v,3) for v in row['median_us']])
    print('BF16 outputs checked',checked)


if __name__ == '__main__':
    verify(Path(__file__).resolve().parent)
