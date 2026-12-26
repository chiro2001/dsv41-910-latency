"""Compare greedy canaries across runs locally, including pre-diagnostic images."""
import argparse
import json
from pathlib import Path
from diagnostics import first_difference
from weights import require


def compare(roots,profile):
    anchor=None
    seen={}
    lines=[]
    for i,root in enumerate(roots,1):
        plan=json.loads((root/'plan.json').read_text())
        require(profile in plan['profiles'],f'Run {i} lacks {profile}')
        p=root/profile
        warm=json.loads((p/'canary.json').read_text())
        require(warm['tokens']==64 and warm['prompt']==128 and warm['temperature']==0,
                f'Run {i} has a different probe')
        signature=(plan['soc'],plan['checkpoint'].get('metadata_sha256'),warm['prompt_sha256'],warm['seed'])
        require(all(signature[:3]),'Missing checkpoint or prompt fingerprint')
        if anchor is None:
            anchor=(signature,warm)
        require(signature==anchor[0],f'Run {i} differs in SoC, checkpoint, prompt or seed')
        rows=[warm]
        if (p/'diagnostics.json').is_file():
            detail=json.loads((p/'diagnostics.json').read_text())
            rows.extend(x for x in detail['greedy'] if x['prompt']==128)
        require(all(all(x[k]==warm[k] for k in ('prompt_sha256','tokens','temperature','seed')) for x in rows),
                'Different probes in one run')
        # Assign stable local class numbers. Do not print prompts or hashes.
        classes=[seen.setdefault(x['output_sha256'],len(seen)+1) for x in rows]
        lines.append(dict(run=i,profile=profile,warm_and_rechecks=classes,
                          stable=None if len(rows)==1 else len(set(classes))==1,
                          first_difference_from_run_1=first_difference(anchor[1],warm)))
    return lines


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--profile',default='native-ep')
    opts=parser.parse_args()
    print(json.dumps(compare(opts.runs,opts.profile),indent=2))
