"""Separate audit, estimate, search and frozen evaluation commands."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["audit", "estimate", "search", "evaluate"])
    p.add_argument("--source", type=Path, default=Path("results/phase2-seed-42"))
    p.add_argument("--output", type=Path, default=Path("results/phase6-seed-42"))
    a = p.parse_args()
    if a.stage == "audit":
        from quantumml_lab.research.audit import audit
        audit(a.source, a.output)
    elif a.stage == "estimate":
        from quantumml_lab.research.audit import estimate
        estimate(a.source, a.output)
    elif a.stage == "search":
        from quantumml_lab.research.validation import run_search
        run_search(a.source, a.output)
    else:
        from quantumml_lab.research.evaluation import evaluate
        evaluate(a.source, a.output)
