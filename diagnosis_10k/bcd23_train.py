"""Run bcd23_train.py B|C|D [--probe] with two ranks. The probe uses CPU only."""
import argparse
import os
import shlex
import sys
import time
from dataclasses import replace
from pathlib import Path

ARM = sys.argv[1] if len(sys.argv) > 1 else ''
if ARM not in ('B', 'C', 'D') or not __debug__:
    raise ValueError('Expected B, C or D with assertions enabled')
os.environ['PHP_BCD23_ARM'] = ARM
RUN, SAVE_EVERY = f'bcd23_{ARM}', 250

HERE = Path(__file__).resolve().parent
OUT = HERE / 'vision45' / RUN


def worker(probe):
    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 2 and rank in (0, 1)
    cache = OUT / f'kit_rank{rank}'
    cache.mkdir(parents=True, exist_ok=True)
    kit = shlex.split(os.environ['PHP_KIT_ARGS'])
    kit[kit.index('--portable-root') + 1] = str(cache)
    kit.extend([f'--/renderer/activeGpu={rank}', f'--/log/file={cache}/isaac.log'])
    os.environ['PHP_KIT_ARGS'] = shlex.join(kit)
    sys.argv = sys.argv[:1]
    if not probe:
        time.sleep(rank * 4)
    import torch
    import torch.distributed as dist
    from phase_train import check_inputs, configuration, TEACHER, SEED, require
    from bcd23_student import BCD23Student, restore_inputs, unpack, FIRST, SWITCH, LAST, SAVE
    from bcd23_sampler import cpu_check
    from holosoma.train_agent import train
    from holosoma.utils.sim_utils import setup_simulator_imports
    torch.set_num_threads(4)
    _, manifest = check_inputs()
    require(SAVE == OUT / 'train' and OUT.resolve() == OUT and not list(SAVE.glob('model_*.pt')),
            'Unexpected branch path or previous run')
    cfg = configuration(argparse.Namespace(manifest=manifest, root=OUT, iterations=LAST+1,
        save_interval=SAVE_EVERY, num_mini_batches=96, seed=SEED, num_envs=8192,
        label=RUN, teacher=TEACHER))
    cfg = replace(cfg, algo=replace(cfg.algo, _target_='bcd23_student.BCD23Student'))
    opt = cfg.algo.config
    assert (opt.num_steps_per_env, opt.num_learning_epochs, opt.dagger_loss_coef,
            opt.distillation_warmup_steps, opt.num_mini_batches) == (24, 2, 10., 0, 96)
    if probe:
        dist.init_process_group('gloo')
        try:
            manifest2, meta, schedule, skills, pending = restore_inputs('cpu')
            require(manifest2 == manifest and (FIRST, SWITCH, LAST) == (22501, 22681, 23000),
                    'Unexpected resume boundaries')
            counts = torch.tensor([cfg.training.num_envs // dist.get_world_size()])
            dist.all_reduce(counts)
            require(counts.item() == 8192 and dist.get_world_size() == 2, 'GPU split')
            if rank == 0:
                cpu_check(ARM)
            dist.barrier()
            marks = {}
            for i in range(FIRST, LAST+1):
                if i == SWITCH:
                    schedule, skills = unpack(pending)
                if i >= SWITCH:
                    schedule.advance()
                require(schedule.last == skills['last'] == (22000 if i < SWITCH else 22500)
                        and schedule.ppo == .9 and schedule.tenths == 0, 'Control clock mismatch')
                if i in (FIRST, SWITCH-1, SWITCH, LAST):
                    marks[i] = skills['last']
            print('BCD23_PROBE_OK', rank, ARM, counts.item(), BCD23Student.__name__, marks,
                  'gate_seen', meta['gate_seen'], 'clock', meta['common_step_counter'],
                  'assist', schedule.tenths / 10, 'probs', skills['probs'], flush=True)
        finally:
            dist.destroy_process_group()
        return
    setup_simulator_imports(cfg)
    train(cfg)


if __name__ == '__main__':
    probe = '--probe' in sys.argv
    if '--worker' in sys.argv:
        worker(probe)
    else:
        assert sys.argv[2:] in ([], ['--probe'])
        if probe:
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        else:
            cards = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
            assert len(cards) == len(set(cards)) == 2 and all(cards)
        os.environ['PYTHONPATH'] = str(HERE) + os.pathsep + os.environ['PYTHONPATH']
        os.execv(sys.executable, [sys.executable, '-m', 'torch.distributed.run', '--standalone',
            '--nproc-per-node=2', '--max-restarts=0', '--no-python', sys.executable, '-u',
            str(Path(__file__).resolve()), ARM, '--worker', *sys.argv[2:]])
