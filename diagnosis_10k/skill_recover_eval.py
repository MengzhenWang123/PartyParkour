"""Evaluate only the recovered dynamic student, using the original 888 paired scenes."""
import os
import sys
import traceback
from unittest.mock import patch

import skill_dynamic_eval as original
from skill_recover_paths import RUN

OUT = original.paired.BASE / RUN


if __name__ == '__main__':
    try:
        if sys.argv[1:] not in (['12000'], ['--compare', '12000']):
            raise SystemExit('Expected [--compare] 12000')
        with patch.object(original, 'OUT', OUT):
            rc = original.main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.exit(rc)
