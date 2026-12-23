"""Render clear validation and seed comparisons from saved Phase 6 trials."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
import pandas as pd
from quantumml_lab.visualization.plots import _style,_save,plt,COLORS
p=Path("results/phase6-seed-42"); fig=p/"evaluation/figures"
_style()
outer=pd.DataFrame(json.loads((p/"outer_scores.json").read_text()))
figu,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained",sharey=True)
families=["linear","rbf","qsvc","vqc","pqk"]
for ax,name in zip(axes,("moons","circles","wine")):
 for suffix,label,color,offset in (("-baseline","Original",COLORS[1],-.18),("","Selected",COLORS[0],.18)):
  values=[outer[(outer.dataset==name)&(outer.family==fam+suffix)].balanced_accuracy for fam in families]
  ax.errorbar(np.arange(5)+offset,[v.mean() for v in values],yerr=[v.std() for v in values],
              fmt="o",capsize=3,color=color,label=label)
 ax.set(title=name.title(),xticks=range(5),xticklabels=["Linear","RBF","QSVC","VQC","PQK"],ylim=(.3,1.04))
 ax.tick_params(axis="x",rotation=30)
axes[0].set_ylabel("Outer balanced accuracy")
axes[-1].legend()
figu.suptitle("Nested validation · mean ± fold SD")
_save(figu,fig/"nested_scores.png")

t=pd.read_json(p/"trial_history.jsonl",lines=True)
figu,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained",sharey=True)
for ax,name in zip(axes,("moons","circles","wine")):
 v=t[(t.dataset==name)&(t.family=="vqc")&(t.context=="full-training")]
 finalists=v[v.stage=="finalist"]["index"].unique()
 v=v[(v["index"].isin(finalists))&v.stage.isin(["screen","finalist"])].copy()
 v["score"]=v.scores.map(lambda s:s["balanced_accuracy"])
 for ci,g in v.groupby("index"):
  m=g.groupby("seed").score.mean().reindex([42,7,19])
  ax.plot(range(3),m,"o-",label=f"Candidate {ci}")
 ax.set(title=name.title(),xticks=range(3),xticklabels=["42","7","19"],xlabel="Initialization seed")
 ax.legend(fontsize=8)
axes[0].set_ylabel("Mean inner balanced accuracy")
figu.suptitle("VQC finalists · fixed initialization seeds")
_save(figu,fig/"initialization.png")
manifest=sorted(str(f.relative_to(fig.parent)) for f in fig.glob("*.png"))
(fig.parent/"figure_manifest.json").write_text(json.dumps(manifest,indent=2))
