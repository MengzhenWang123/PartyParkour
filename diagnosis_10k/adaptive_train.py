"""Launch the two-rank PHP continuation via the same Isaac runtime as student19_dual."""
import argparse
import os
import shlex
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'vision45/adaptive_dual'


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
    from phase_train import check_inputs, configuration, TEACHER, SEED
    from adaptive_student import AdaptiveStudent
    from holosoma.train_agent import train
    from holosoma.utils.sim_utils import setup_simulator_imports
    torch.set_num_threads(4)
    ckpt, manifest = check_inputs()
    cfg = configuration(argparse.Namespace(manifest=manifest, root=OUT, iterations=12001,
        save_interval=250, num_mini_batches=96, seed=SEED, num_envs=8192,
        label='assist19_dual', teacher=TEACHER))
    cfg = replace(cfg, algo=replace(cfg.algo, _target_='adaptive_student.AdaptiveStudent'))
    opt = cfg.algo.config
    assert (opt.num_steps_per_env, opt.num_learning_epochs, opt.dagger_loss_coef,
            opt.distillation_warmup_steps, opt.num_mini_batches) == (24, 2, 10., 0, 96)
    if probe:
        dist.init_process_group('gloo')
        check = torch.load(ckpt, map_location='cpu', weights_only=False)
        assert check['iter'] == 5500 and check['ppo_coef'] == .55
        assert {int(v['step']) for v in check['optimizer_state_dict']['state'].values()} == {5501*192}
        count = torch.tensor([cfg.training.num_envs // dist.get_world_size()])
        dist.all_reduce(count)
        assert count.item() == 8192
        print('ADAPTIVE_PROBE_OK', rank, count.item(), AdaptiveStudent.__name__, flush=True)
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
