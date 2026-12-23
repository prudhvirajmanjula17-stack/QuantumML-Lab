"""Estimate and run the local frozen-model noise benchmark."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from quantumml_lab.experiments.phase7 import estimate,run

if __name__=="__main__":
 p=argparse.ArgumentParser()
 p.add_argument("stage",choices=["estimate","run"])
 p.add_argument("--source",type=Path,default=Path("results/phase2-seed-42"))
 p.add_argument("--output",type=Path,default=Path("results/phase7-current"))
 a=p.parse_args()
 if a.stage=="estimate":estimate(a.source,a.output)
 else:
  import faulthandler
  faulthandler.dump_traceback_later(30,repeat=True)
  try: run(a.source,a.output)
  finally: faulthandler.cancel_dump_traceback_later()
