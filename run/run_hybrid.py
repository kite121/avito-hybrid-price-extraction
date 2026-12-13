"""Apply the frozen hybrid to stored Classical ML predictions."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.hybrid.pipeline import run_final

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["validation", "test"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=float, default=0.0)
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--cache", type=Path, nargs="*", default=[])
    run_final(ROOT, **vars(parser.parse_args()))
