import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pair_outputs import compare


class OutputTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.paths = [Path(work.name, name) for name in ('a', 'b')]
        for path in self.paths:
            path.mkdir()
            row = dict(prompt=128, tokens=64, seed=77, temperature=0., counters={'steps': 42},
                       prompt_sha256='e'*64, output_sha256='a'*64)
            (path/'canary.json').write_text(json.dumps(dict(row, prefix_sha256=['a'*64]*64)))
            (path/'requests.jsonl').write_text(json.dumps(row))
            (path/'prepare.jsonl').write_text(json.dumps(dict(row, mode='single', sha256='b'*64)))

    def test_canary(self):
        self.assertTrue(compare(*self.paths)['greedy']['equal'])
        f = self.paths[-1]/'canary.json'
        r = json.loads(f.read_text())
        r.update(output_sha256='c'*64, prefix_sha256=['a'*64]*7 + ['c'*64]*57)
        f.write_text(json.dumps(r))
        self.assertEqual(compare(*self.paths)['greedy']['first_different_token'], 8)

    def test_prepare_digest_and_workload(self):
        f = self.paths[-1]/'prepare.jsonl'
        row = json.loads(f.read_text())
        row.update(sha256='c'*64)
        f.write_text(json.dumps(row))
        self.assertEqual(compare(*self.paths)['groups']['prepare']['output_matches'], 0)
        f.write_text(json.dumps(dict(row, seed=78)))
        with self.assertRaisesRegex(Exception, 'Workload'):
            compare(*self.paths)

    def test_missing_digest(self):
        f = self.paths[-1]/'requests.jsonl'
        r = json.loads(f.read_text())
        del r['output_sha256']
        f.write_text(json.dumps(r))
        with self.assertRaisesRegex(Exception, 'output_sha256'):
            compare(*self.paths)
