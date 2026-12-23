"""Verify Phase 6 artifacts against a training-only search replay."""
import json,sys,sqlite3,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from quantumml_lab.research.validation import training_data
from quantumml_lab.research.search_space import canonical

p=Path("results/phase6-seed-42"); replay=Path("/private/tmp/quantumml-phase6-audit-replay")
out=Path("results/phase7-seed-42")
def read(path):return json.loads(path.read_text())
def identity(r):
 return canonical({k:r[k] for k in ("dataset","context","family","config","seed","train_ids","validation_ids","stage")})
def rows(root):
 with sqlite3.connect(root/"trials.sqlite") as db:
  return [json.loads(x[0]) for x in db.execute("SELECT payload FROM trials ORDER BY rowid")]
a,b=rows(p),rows(replay)
A={identity(r):r for r in a}; B={identity(r):r for r in b}
assert len(A)==len(a)==len(B)==len(b)==3630 and A.keys()==B.keys()
for k in A:
 assert A[k]["scores"]==B[k]["scores"],k
 assert not set(A[k]["train_ids"]) & set(A[k]["validation_ids"])
jsonl=[json.loads(l) for l in (p/"trial_history.jsonl").read_text().splitlines()]
assert jsonl==a
frozen=read(p/"frozen_configurations.json")
assert frozen["configurations"]==read(replay/"frozen_configurations.json")["configurations"]
assign=read(p/"fold_assignments.json")
for name in ("moons","circles","wine"):
 _,_,ids=training_data(Path("results/phase2-seed-42"),name)
 for outer in assign[name]["outer"]:
  assert set(outer["train"])|set(outer["validation"])==set(ids)
  assert not set(outer["train"]) & set(outer["validation"])
 for context,folds in assign[name].items():
  if context=="outer":continue
  allowed=set(ids) if context=="full-training" else set(assign[name]["outer"][int(context[-1])]["train"])
  for fold in folds:
   assert set(fold["train"])|set(fold["validation"])==allowed
   assert not set(fold["train"]) & set(fold["validation"])
# Every stored trial uses only approved original training IDs.
allowed_ids={n:set(training_data(Path("results/phase2-seed-42"),n)[2]) for n in ("moons","circles","wine")}
for r in a:
 allowed=allowed_ids[r["dataset"]]
 assert set(r["train_ids"])|set(r["validation_ids"])<=allowed
snap=p/"search_code_snapshot"
h=hashlib.sha256(b"".join(x.read_bytes() for x in sorted(snap.glob("*.py")))).hexdigest()
assert h==read(p/"search_plan.json")["code_hash"]
# Logical cache opportunities from the original fold-scoped implementation.
enc=set(); kern=set()
for r in a:
 if r["family"] not in ("qsvc","pqk","vqc"):continue
 scope=(r["dataset"],r["context"],tuple(r["train_ids"]),tuple(r["validation_ids"]),
        r["family"] if r["stage"].startswith("outer") else "inner")
 c=r["config"]
 enc.add((scope,c["map"],c["feature_reps"],c["entanglement"],c["bandwidth"]))
 if r["family"]!="vqc":
  kern.add((scope,r["family"],canonical({k:v for k,v in c.items() if k!="C"})))
report=dict(sqlite_records=len(a),jsonl_equal=True,replayed_scores_equal=len(B),
 unique_family_configurations=len({(r["family"],canonical(r["config"])) for r in a}),
 trial_stages=dict(Counter(r["stage"] for r in a)),logical_distinct_encoding_scopes=len(enc),
 logical_distinct_kernel_scopes=len(kern),
 cache_note="Logical cache keys, not measured cache hits or circuit executions. C variations reuse kernels; VQC optimizer evaluations are additional.",
 search_seconds=read(p/"search_summary.json")["elapsed_seconds"],
 search_scope="After plan setup through fold fitting, prediction, cache use, SQLite writes, progress logging, fold/score and JSONL export. Excludes preflight, final evaluation and plotting.",
 replay_seconds=read(replay/"search_summary.json")["elapsed_seconds"],
 folds_verified=True,frozen_configs_replayed_equal=True,source_hash_verified=True,
 freeze_note="Evaluation code requires frozen_configurations.json before reading historical snapshots. Original file timestamps are supporting evidence, not a signed chronology.",
 frozen_mtime=(p/"frozen_configurations.json").stat().st_mtime,
 evaluation_protocol_mtime=(p/"evaluation/evaluation_protocol.json").stat().st_mtime)
(out/"phase6_verification.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
