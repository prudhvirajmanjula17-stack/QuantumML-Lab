"""Run the local Phase 4 variational classifier experiment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quantumml_lab.experiments.phase4 import run_phase4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("results/phase2-seed-42"))
    parser.add_argument("--phase3", type=Path, default=Path("results/phase3-seed-42"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4-seed-42"))
    args = parser.parse_args()
    rows, _ = run_phase4(args.source, args.phase3, args.output)
    for row in rows:
        print(f"{row['dataset']} VQC test accuracy {row['test_accuracy']:.3f}")
    print(f"Saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
