"""Run through isaac.sh. One torchrun group trains one PHP depth student."""
import json
import os
from pathlib import Path
import shlex
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'vision45'
LABEL = 'student19_dual'
TEACHER = ROOT / 'training/teacher_019000.ts'
ARGS = ['--train', '--root', str(DATA / 'train'), '--teacher', str(TEACHER),
        '--label', LABEL, '--num-envs', '8192', '--iterations', '30000',
        '--num-mini-batches', '96', '--save-interval', '500']


def worker(probe):
    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 2 and rank in (0, 1)
    cache = DATA / LABEL / f'kit_rank{rank}'
    cache.mkdir(parents=True, exist_ok=True)
    kit = shlex.split(os.environ['PHP_KIT_ARGS'])
    kit[kit.index('--portable-root') + 1] = str(cache)
    kit.extend([f'--/renderer/activeGpu={rank}', f'--/log/file={cache}/isaac.log'])
    os.environ['PHP_KIT_ARGS'] = shlex.join(kit)
    sys.argv = [str(HERE / 'vision_student.py'), *ARGS]
    if not probe:
        time.sleep(rank * 4)
    import vision_student as student
    if not probe:
        student.main()
        return
    import torch
    import torch.distributed as dist
    args = student.arguments()
    cfg = student.configuration(args)
    assert cfg.training.num_envs == 8192 and cfg.algo.config.num_learning_iterations == 30000
    assert cfg.algo.config.num_mini_batches == 96 and cfg.algo.config.save_interval == 500
    dist.init_process_group('gloo')
    total = torch.tensor([cfg.training.num_envs // dist.get_world_size()])
    dist.all_reduce(total)
    assert total.item() == 8192
    print('DDP_CONFIG_OK', json.dumps(dict(rank=rank, local_envs=4096, total=total.item(),
          teacher=args.teacher.name, cache=str(cache))), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker('--probe' in sys.argv)
    else:
        if sys.argv[1:] not in ([], ['--probe']):
            raise SystemExit('Expected --probe or no arguments')
        if '--probe' in sys.argv:
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        else:
            cards = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
            if len(cards) != 2 or len(set(cards)) != 2 or not all(cards):
                raise RuntimeError('Two distinct GPUs required')
        os.environ['PYTHONPATH'] = str(HERE) + os.pathsep + os.environ['PYTHONPATH']
        os.execv(sys.executable, [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                 '--nproc-per-node=2', '--max-restarts=0', '--no-python', sys.executable, '-u',
                 str(Path(__file__).resolve()), '--worker', *sys.argv[1:]])
