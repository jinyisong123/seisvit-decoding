from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from eval_parihaka import cli_main
if __name__ == "__main__":
    cli_main()
