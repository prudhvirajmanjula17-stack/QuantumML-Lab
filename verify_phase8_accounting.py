"""Read-only audit of saved Phase 7 accounting; writes a new Phase 8 summary."""
import json
import sqlite3
from pathlib import Path

root=Path(__file__).resolve().parent
p=root/"results/phase7-seed-42-v2"
rows=json.loads((p/"results.json").read_text())
optional=json.loads((p/"optional/results.json").read_text())

def db_totals(path):
    with sqlite3.connect(f"file:{path}?mode=ro",uri=True) as db:
        batches,circuits,shots,seconds=db.execute(
            "SELECT COUNT(*),SUM(circuits),SUM(shots),SUM(seconds) FROM batches").fetchone()
    return dict(batches=batches,circuits=circuits,shots=shots,seconds=seconds)

primary=db_totals(p/"batches.sqlite")
extra=db_totals(p/"optional/batches.sqlite")
new=sum(r["executed_circuits"] for r in rows)
cached=sum(r["cached_circuits"] for r in rows)
assert new+cached==primary["circuits"]
assert sum(r["executed_circuits"] for r in optional)==extra["circuits"]
assert primary["shots"]==primary["circuits"]*2048
assert extra["shots"]==sum(r["executed_circuits"]*r["noise"]["shots"] for r in optional)
templates=set().union(*(set(r.get("gate_metadata",{})) for r in rows))
result=dict(primary=primary,optional=extra,primary_new_in_v2=new,primary_cached_in_v2=cached,
    logical_evaluations=new+cached+sum(r["executed_circuits"]+r["cached_circuits"] for r in optional),
    total_recorded_simulator_circuit_instances=primary["circuits"]+extra["circuits"],
    total_sampled_shots=primary["shots"]+extra["shots"],
    recorded_aer_submissions=primary["batches"]+extra["batches"],
    distinct_primary_compiled_template_hashes=len(templates),
    globally_unique_bound_circuits=None,physical_hardware_executions=0,
    completed_invocation_seconds=sum(json.loads(f.read_text())["invocation_seconds"] for f in
       (p/"execution_summary.json",p/"optional/execution_summary.json")),
    interrupted_invocation_seconds=None,
    note="Batch keys include scope, seed and input values. Distinct compiled templates are not globally unique bound circuits. "
         "Database rows record successful Aer batches; unrecorded interrupted work and pilot/tests are excluded. "
         "Shots are simulated samples, with no hardware executions.")
(root/"api/phase7_accounting.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
