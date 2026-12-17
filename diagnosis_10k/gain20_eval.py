"""Dynamic student resumed from dyn14 at 15500, independent autonomous validation every 500 updates."""
from pathlib import Path
import os
import sys
import traceback
from unittest.mock import patch

import adaptive_eval as replay

OUT = Path(__file__).resolve().parent / 'vision45/gain20_dual'

if __name__ == '__main__':
    try:
        value, = sys.argv[1:]
        step = int(value)
        if step not in range(16000, 20001, 500) or OUT.resolve() != OUT:
            raise ValueError('Unexpected checkpoint or validation root')
        sys.argv = sys.argv[:1]
        with patch.object(replay, 'ROOT', OUT):
            replay.run_validation(step)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
