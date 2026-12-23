"""Run the local Phase 3 fidelity-kernel experiment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quantumml_lab.experiments.phase3 import run_phase3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("results/phase2-seed-42"))
    parser.add_argument("--output", type=Path, default=Path("results/phase3-seed-42"))
    args = parser.parse_args()
    for row in run_phase3(args.source, args.output):
        print(f"{row['dataset']}: QSVC test accuracy {row['test_accuracy']:.3f}")
    print(f"Saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
