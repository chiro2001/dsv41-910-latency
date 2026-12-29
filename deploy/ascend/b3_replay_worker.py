"""Run only the off arm after the standard four-worker startup and warm canary."""
import json

from prepare_pair import check_coverage, host_details
from report import measure
from weights import require

LABELS = ('reference', 'ordinary_a', 'ordinary_b', 'cpu_a', 'cpu_b')
FIELDS = ('prompt', 'prompt_sha256', 'tokens', 'temperature', 'seed', 'output_sha256', 'prefix_sha256')


def replay(llm, sampling, tokenizer, args, engine, warm):
    def switch(mode):
        replies = llm.collective_rpc('lx_prepare_t6', args=(mode,))
        require(len(replies) == 4 and all(m == mode for m in replies), 'Incomplete mode switch')

    def record(file, name, req):
        check_coverage(req, 'off', physical=4)
        spans = measure(req, args.profile, 'graph', physical=4)
        row = {k: req[k] for k in FIELDS}
        row.update(label=name, intervals=len(spans[0]))
        if name.startswith('cpu_'):
            row['host'] = host_details(req, physical=4)
        else:
            require(not any(r.get('prepare_cpu') for d in req['details'] for r in d['rows']),
                    'CPU probe active on an ordinary request')
        file.write(json.dumps(row, allow_nan=False) + '\n')
        file.flush()

    switch('off')
    with (args.prepare_output / 'replays.jsonl').open('x') as file:
        for length in (128, 2048):
            prompt = engine.prompt(tokenizer, length)

            def generate():
                return engine.generate(llm, sampling, prompt, 64, 0., 77)

            record(file, LABELS[0], warm if length == 128 else generate())
            for name in LABELS[1:3]:
                record(file, name, generate())
            try:
                switch('cpu-on')
                for name in LABELS[3:]:
                    record(file, name, generate())
            finally:
                switch('cpu-off')


if __name__ == '__main__':
    import b3_replay_base as base

    config = base.options()
    require(config.physical == 4 and config.prepare_t6 == 'compare' and config.reject
            and config.profile == 'fast-qb-wo-overlap-ep' and config.kernel_cores == '20'
            and config.hccl_mode == 'inherit' and config.engram_nodes,
            'Expected four physical ranks with the original A2 shard settings')
    # Replace only the request schedule in this process. Keep engine launch, inspection,
    # weight staging, graph capture, workers and warm reference identical to task 06.
    base.crossover = replay
    base.launch(config)
