"""Local QuantumML Lab entry point."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quantumml_lab.experiments.benchmark_classical import run_classical


def main():
    parser = argparse.ArgumentParser(description="Run classical QuantumML Lab baselines")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"results/phase2-seed-{args.seed}")
    rows = run_classical(output, args.seed)
    for row in rows:
        print(f"{row['dataset']:8} {row['model']:10} test accuracy {row['test_accuracy']:.3f}")
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()
