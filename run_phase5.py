"""Run the projected-kernel benchmark without overwriting existing results."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from quantumml_lab.experiments.phase5 import run_phase5

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name, default in (("source", "phase2"), ("phase3", "phase3"), ("phase4", "phase4"), ("output", "phase5")):
        p.add_argument("--" + name, type=Path, default=Path(f"results/{default}-seed-42"))
    args = p.parse_args()
    for row in run_phase5(args.source, args.phase3, args.phase4, args.output):
        print(row["dataset"], row["test_accuracy"])
