"""Build the held-out +/-20° mesh, paired to eval45 and independent of train20.

Run on CPU with `bash isaac.sh diagnosis_10k/phase_eval_yaw.py`.
The deployment root for A and G is vision45/eval20/cache.
"""
import phase_yaw as yaw


def check_eval_yaw_cache():
    return yaw.check_yaw_cache(split='eval')


def prepare():
    return yaw.prepare(split='eval')


if __name__ == '__main__':
    import torch

    torch.set_num_threads(2)
    print('READY EVAL20', *prepare(), flush=True)
