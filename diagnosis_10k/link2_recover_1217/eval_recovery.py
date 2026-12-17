"""Run a frozen checkpoint on the original clean Isaac validation set."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(D))
import adaptive_eval as replay
if __name__=='__main__':
    k=int(sys.argv[1]);sys.argv=sys.argv[:1]
    assert k in range(17000,21501,500)
    replay.ROOT=D/'vision45/link2_recovery_B'
    replay.run_validation(k)
