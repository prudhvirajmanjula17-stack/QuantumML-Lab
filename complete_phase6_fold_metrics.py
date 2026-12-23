"""Enrich recorded outer-fold scores with predictions and binary metrics."""
import json,sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from quantumml_lab.research.validation import training_data
from quantumml_lab.research.models import FoldCache,fit_model
from quantumml_lab.data.preprocessing import make_preprocessor
from quantumml_lab.classical.svm import classification_metrics
from quantumml_lab.research.evaluation import dump

p=Path("results/phase6-seed-42")
outer=json.loads((p/"outer_scores.json").read_text())
assign=json.loads((p/"fold_assignments.json").read_text())
rows=[]; start=perf_counter()
folder=p/"outer_predictions";folder.mkdir(exist_ok=False)
for name in ("moons","circles","wine"):
 X,y,ids=training_data(p.parent/"phase2-seed-42",name)
 lookup={int(v):i for i,v in enumerate(ids)}
 for row in (r for r in outer if r["dataset"]==name):
  fold=row["fold"]; split=assign[name]["outer"][fold]
  tr=np.array([lookup[i] for i in split["train"]]); va=np.array([lookup[i] for i in split["validation"]])
  prep=make_preprocessor(name,42)
  A,B=prep.fit_transform(X[tr]),prep.transform(X[va])
  family=row["family"].removesuffix("-baseline")
  t=perf_counter()
  pred,info,_=fit_model(family,row["config"],FoldCache(A,B,(name,"outer-replay",fold,42)),y[tr],42)
  fit=perf_counter()-t;t=perf_counter()
  result=pred(B);infer=perf_counter()-t
  metrics=classification_metrics(y[va],result)
  metrics["balanced_accuracy"]=float(balanced_accuracy_score(y[va],result))
  for k in ("accuracy","balanced_accuracy","f1"):
   np.testing.assert_allclose(metrics[k],row[k],atol=1e-12)
  stem=f"{name}_{row['family']}_{fold}"
  np.savez_compressed(folder/f"{stem}.npz",validation_ids=ids[va],labels=y[va],predictions=result)
  rows.append(dict(dataset=name,family=row["family"],fold=fold,config=row["config"],
                   **metrics,fit_seconds=fit,inference_seconds=infer,info=info))
dump(p/"outer_detailed_metrics.json",rows)
dump(p/"outer_replay_cost.json",dict(seconds=perf_counter()-start,refits=len(rows),
                                    scope="Training-only replay of frozen outer-fold configurations"))
print(f"{len(rows)} outer refits match the original nested scores.")
