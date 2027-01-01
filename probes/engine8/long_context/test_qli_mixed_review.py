import unittest

from qli_mixed import gather_map, views
from qli_mixed_probe import CASES, SEED, STYLES, full_view, page_plan
from qli_mixed_review import summarize


def examples():
    for name, ends in CASES:
        source=full_view(ends)
        parts=views(source.cu,ends)
        pitch,_=gather_map(parts)
        for style in STYLES:
            yield dict(name=name,style=style,seed=SEED,cu=source.cu,ends=ends,keys=source.keys,
                       residual=source.residual,pitch=pitch,padding=pitch*8-2048,
                       rows=[p.rows for p in parts],match=True,stable=True,unpad=True,
                       causal=[True,True],differences=[[0,0]]*3,ld_tiles=1,ld_tail_tiles=0,
                       meta_sha256='fixture')


class MixedReviewTest(unittest.TestCase):
    def test_all(self):
        rows=list(examples())
        data=list(summarize(rows))
        self.assertEqual(len(data),10)
        self.assertEqual(sum(r[-1] for r in data),20)
        self.assertEqual(data[0][3:5],(258,16))
        self.assertEqual(data[-1][3:5],(256,0))
        for _,ends in CASES:
            tables,owners=page_plan(ends,SEED)
            used=[]
            for i,(end,pages) in enumerate(zip(ends,tables)):
                n=(end+127)//128
                self.assertTrue(all(owners[j]==i+1 for j in pages[:n]))
                self.assertFalse(any(pages[n:]))
                used.extend(pages[:n])
            self.assertEqual(sorted(used),list(range(1,len(owners))))

    def test_bad(self):
        rows=list(examples())
        with self.assertRaises(ValueError):
            list(summarize(rows[1:]))
        for field, value in [('match',False),('stable',False),('ld_tiles',24),('cu',[0,2048]),
                             ('padding',0),('differences',[[1,1],[0,0],[0,0]]),
                             ('meta_sha256','changed'),('causal',[True,False])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                list(summarize([dict(rows[0],**{field:value}),*rows[1:]]))

    def test_many(self):
        import qli_many as may
        from pathlib import Path
        import csv
        with Path(may.__file__).with_suffix('.csv').open() as f:
            records=list(csv.DictReader(f))
        self.assertEqual(len(records),len(may.CASES))
        rows=[]
        for record,(name,ends) in zip(records,may.CASES,strict=True):
            source=may.view(ends)
            parts=views(source.cu,ends)
            pitch,_=gather_map(parts)
            self.assertEqual(sum(p.rows for p in parts),2048)
            self.assertEqual(int(record['pitch']),pitch)
            for style in STYLES:
                rows.append(dict(name=name,style=style,seed=SEED,cu=source.cu,ends=ends,keys=source.keys,
                                 residual=source.residual,pitch=pitch,padding=pitch*8-2048,
                                 rows=[p.rows for p in parts],match=True,stable=True,unpad=True,
                                 causal=[True,True],differences=[[0,0]]*3,
                                 ld_tiles=int(record['ld_tiles']),ld_tail_tiles=int(record['ld_tail_tiles']),
                                 meta_sha256='fixture'))
        verified=may.check(rows)
        self.assertEqual([list(map(str,r)) for r in verified],[list(r.values()) for r in records])
        self.assertEqual(sum(r[-1] for r in verified),46)
        for i in (0,17,45):
            changed=[dict(row)for row in rows]
            changed[i]['cu']=[0,2048]
            with self.assertRaises(ValueError):
                may.check(changed)
