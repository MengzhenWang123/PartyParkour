"""Two-rank 11001-12000 five-skill adaptive sampling experiment. --probe runs on CPU."""
import argparse
import os
import shlex
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'vision45/skill_dynamic_dual'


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
    from skill_dynamic_student import (DynamicStudent, restore_inputs, FIRST, MID, LAST, SAVE,
                                       initial_decision, next_decision, share_decision, unpack)
    from holosoma.train_agent import train
    from holosoma.utils.sim_utils import setup_simulator_imports
    torch.set_num_threads(4)
    _, manifest = check_inputs()
    require(SAVE == OUT / 'train' and OUT.resolve() == OUT and not list(SAVE.glob('model_*.pt')),
            'Unexpected branch path or previous run')
    cfg = configuration(argparse.Namespace(manifest=manifest, root=OUT, iterations=LAST+1,
        save_interval=250, num_mini_batches=96, seed=SEED, num_envs=8192,
        label='skill_dynamic_dual', teacher=TEACHER))
    cfg = replace(cfg, algo=replace(cfg.algo, _target_='skill_dynamic_student.DynamicStudent'))
    opt = cfg.algo.config
    assert (opt.num_steps_per_env, opt.num_learning_epochs, opt.dagger_loss_coef,
            opt.distillation_warmup_steps, opt.num_mini_batches) == (24, 2, 10., 0, 96)
    if probe:
        dist.init_process_group('gloo')
        try:
            manifest2, meta, schedule = restore_inputs()
            require(manifest2 == manifest and FIRST == 11001 and LAST == 12000, 'Resume boundaries')
            counts = torch.tensor([cfg.training.num_envs // dist.get_world_size()])
            dist.all_reduce(counts)
            require(counts.item() == 8192 and dist.get_world_size() == 2, 'GPU split')
            state = initial_decision(schedule, 'cpu')
            require(abs(state['probs'][3] - .225) < 1e-10, 'Wrong first probability')
            marks = {}
            for i in range(FIRST, MID+1):
                schedule.advance()
                if i in (FIRST, 11250, MID):
                    marks[i] = schedule.ppo
            require(marks == {11001: .7731, 11250: .798, 11500: .823}, 'PPO progression')
            # Only for this dry run: use a historical evaluation to exercise the second update.
            # No history or decisions from this worker are written to training output.
            packet = None
            if rank == 0:
                from tempfile import TemporaryDirectory
                from shutil import copyfile
                with TemporaryDirectory(dir=OUT) as temp:
                    tmp = Path(temp)
                    for name in ('train/model_11500.pt', 'eval/11500/result.json', 'eval/11500/cases.json'):
                        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
                        copyfile(OUT.parent / 'adaptive_dual' / name, tmp / name)
                    packet = next_decision(schedule, state, MID, tmp)
            reloaded, trial = unpack(share_decision(packet, 'cpu'))
            require(trial['last'] == MID and state['last'] == FIRST-1 and trial['probs'] != state['probs']
                    and reloaded.ppo == .823 and reloaded.tenths == 4, 'Midpoint transition failed')
            print('DYNAMIC_PROBE_OK', rank, counts.item(), DynamicStudent.__name__, marks,
                  'gate_seen', meta['gate_seen'], 'clock', meta['common_step_counter'],
                  'initial', state['probs'], 'test_only', trial['probs'], flush=True)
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
        assert sys.argv[1:] in ([], ['--probe'])
        if probe:
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        else:
            cards = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
            assert len(cards) == len(set(cards)) == 2 and all(cards)
        os.environ['PYTHONPATH'] = str(HERE) + os.pathsep + os.environ['PYTHONPATH']
        os.execv(sys.executable, [sys.executable, '-m', 'torch.distributed.run', '--standalone',
            '--nproc-per-node=2', '--max-restarts=0', '--no-python', sys.executable, '-u',
            str(Path(__file__).resolve()), '--worker', *sys.argv[1:]])
