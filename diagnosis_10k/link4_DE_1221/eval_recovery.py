"""Replay the unchanged 888-case validation on the verified D/E checkpoint."""
import os
import sys

from eval_course_d import run, verified_checkpoint
import adaptive_eval as replay


if __name__ == '__main__':
    k = int(sys.argv[1])
    sys.argv = sys.argv[:1]
    checkpoint, _ = verified_checkpoint(k)
    alias = run / 'train' / checkpoint.name
    alias.parent.mkdir(exist_ok=True)
    if not alias.exists():
        os.link(checkpoint, alias)
    if not os.path.samefile(checkpoint, alias):
        raise ValueError('Validation alias is not the verified student file')
    replay.ROOT = run
    replay.run_validation(k)
