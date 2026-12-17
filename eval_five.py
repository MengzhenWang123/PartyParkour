"""Evaluate published checkpoints serially without blocking the five-skill trainer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'training'
DATA = ROOT / 'layouts_no94'
FIVE = {'locomotion': 100, 'low-step': 56, 'high-step': 60, 'low-climb-76': 40, 'high-climb-76': 40}


def score(data, manifest, split, label, policy):
    rows = [r for r in manifest['layouts'] if r['split'] == split]
    cases = data['cases']
    if (data['fixture'] or manifest['fixture'] or data['mesh'] != manifest['sha256']
            or data['policy'] != str(policy) or data['split'] != split
            or data['perturbed'] != (label == 'push') or len(rows) != 498 or len(cases) != 498
            or [r['clip'] for r in rows] != list(range(498))):
        raise ValueError(f'Incompatible evaluation: {policy}, {split}, {label}')
    counts = {name: [0, 0, 0] for name in manifest['groups']}
    for row, case in zip(rows, cases):
        group = manifest['clips'][row['clip']]['group']
        if ((case['slot'], case['clip']) != (row['slot'], row['clip'])
                or case['outcome'] not in (0, 1, 2) or case['steps'] <= 0
                or (group in FIVE) != (case['clip'] < 296)):
            raise ValueError(f'Unexpected evaluation case {case}')
        counts[group][case['outcome']] += 1
    for name, (failed, passed, timed) in counts.items():
        s = data['summary'][name]
        if ((failed, passed, timed, sum(counts[name])) !=
                (s['hard_terminations'], s['completed'], s['timeouts'], s['total'])
                or (name in FIVE and s['total'] != FIVE[name])):
            raise ValueError(f'Coverage mismatch: {name}')
    return {name: counts[name][1] for name in FIVE}


def run(args, log, timeout):
    print(time.strftime('%F %T'), 'starting', log.name, flush=True)
    with log.open('a') as stream:
        subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=timeout)


def wait_gpu(card):
    # A 192-environment evaluator previously used about 4 GiB. Leave additional headroom.
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        free = subprocess.check_output(['nvidia-smi', '-i', card, '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'], text=True, timeout=15)
        if int(free) >= 12288:
            return
        print('Waiting for GPU', card, 'free MiB:', free.strip(), flush=True)
        time.sleep(30)
    raise TimeoutError('Not enough evaluation headroom; trainer unaffected')


def evaluate(step, policy, split, label, manifest, card):
    path = OUT / f'{step}_{split}_{label}.json'
    if not path.exists():
        wait_gpu(card)
        cmd = ['bash', 'isaac.sh', 'evaluate.py', str(policy), str(DATA), str(path),
               '--envs', '192', '--split', split]
        if label == 'push':
            cmd.append('--perturbed')
        run(cmd, path.with_suffix('.log'), 1800)
    return score(json.loads(path.read_text()), manifest, split, label, policy)


def main(pid):
    import fcntl
    card = os.environ['CUDA_VISIBLE_DEVICES']
    if not card.isdigit() or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' or pid <= 0:
        raise ValueError('Specify one physical GPU in PCI order and a positive trainer PID')
    lock = (OUT / 'eval.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.nice(10)
    manifest = json.loads((DATA / 'manifest.json').read_text())
    history = OUT / 'evaluation_history.json'
    records = json.loads(history.read_text()) if history.exists() else []
    deadline = time.monotonic() + 48 * 3600
    print('Waiting for 2k through 20k on GPU', card, 'trainer', pid, flush=True)
    for step in range(2000, 20001, 2000):
        ckpt = OUT / f'ckpt_{step:06d}.pt'
        while not ckpt.is_file():  # train_isaac publishes with os.replace
            stats = Path(f'/proc/{pid}/stat')
            try:
                alive = stats.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
            except FileNotFoundError:
                alive = False
            if not alive or time.monotonic() > deadline:
                if ckpt.is_file():
                    break
                raise SystemExit(f'Trainer finished or deadline reached before {step}')
            time.sleep(15)
        policy = OUT / f'teacher_{step:06d}.ts'
        if not policy.exists() or not policy.with_suffix('.events.ts').exists():
            temp = policy.with_suffix('.partial.ts')
            run(['bash', 'run.sh', 'export', str(ckpt), str(temp)], OUT / f'export_{step}.log', 300)
            temp.with_suffix('.events.ts').replace(policy.with_suffix('.events.ts'))
            temp.replace(policy)
        splits = ('validation', 'confirmation') if step % 10000 == 0 else ('validation',)
        for split in splits:
            for label in ('clean', 'push'):
                passed = evaluate(step, policy, split, label, manifest, card)
                row = dict(iteration=step, split=split, condition=label, completed=passed,
                           total=FIVE, five_completed=sum(passed.values()), five_total=296)
                records = [r for r in records if (r['iteration'], r['split'], r['condition']) != (step, split, label)]
                records.append(row)
                temp = history.with_suffix('.partial')
                temp.write_text(json.dumps(records, indent=2))
                temp.replace(history)
                print(time.strftime('%F %T'), row, flush=True)
    print('Five-skill evaluations complete.', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
