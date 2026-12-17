"""Run exactly one standard autonomous validation for a B, C or D student."""
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import adaptive_eval as replay

if __name__ == '__main__':
    try:
        arm, = sys.argv[1:]
        if arm not in ('B', 'C', 'D'):
            raise ValueError('Only B/C/D have new checkpoints')
        branch = Path(__file__).resolve().parent / 'vision45' / ('bcd23_' + arm)
        if branch.resolve() != branch or not (branch / 'train/model_23000.pt').is_file():
            raise RuntimeError('Invalid branch or incomplete training')
        sys.argv = sys.argv[:1]
        with patch.object(replay, 'ROOT', branch):
            replay.run_validation(23000)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
