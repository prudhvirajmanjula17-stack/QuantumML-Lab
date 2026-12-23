"""Create tables and plots from saved Phase 7 measurements."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
import pandas as pd
from quantumml_lab.visualization.plots import _style,_save,plt,COLORS
from quantumml_lab.experiments.storage import write_json

p=Path(sys.argv[1]) if len(sys.argv)>1 else Path("results/phase7-seed-42-v2")
rows=json.loads((p/"results.json").read_text())
fig=p/"figures";fig.mkdir(exist_ok=True)
flat=[]
for r in rows:
 m=r["metrics"]
 common={k:r[k] for k in ("dataset","family","variant","mode","seed")}
 common.update(simulation_seconds=r["simulation_seconds"],wall_seconds=r["wall_seconds"])
 ideal=m["ideal"]["accuracy"]
 if r["family"]=="qsvc":
  for mitigation,s in m["mitigation"].items():
   timing=m["timing"]
   flat.append(dict(**common,mitigation=mitigation,ideal_accuracy=ideal,accuracy=s["accuracy"],
    balanced_accuracy=s["balanced_accuracy"],precision=s["precision"],recall=s["recall"],f1=s["f1"],
    degradation=ideal-s["accuracy"],disagreement=s["prediction_disagreement"],
    training_seconds=timing["train_kernel_seconds"]+s["classifier_fit_seconds"],
    inference_seconds=timing["test_kernel_seconds"]+s["classifier_predict_seconds"],
    **s["diagnostics"]))
 else:
  flat.append(dict(**common,mitigation="refit" if r["family"]=="pqk" else "frozen",
   ideal_accuracy=ideal,accuracy=m["accuracy"],balanced_accuracy=m["balanced_accuracy"],
   precision=m["precision"],recall=m["recall"],f1=m["f1"],degradation=ideal-m["accuracy"],
   disagreement=m["prediction_disagreement"],training_seconds=m.get("training_seconds",0.),
   inference_seconds=m["inference_seconds"],feature_mae=m.get("feature_mae"),
   probability_mae=m.get("probability_mae"),cross_entropy=m.get("cross_entropy")))
df=pd.DataFrame(flat)
df.to_csv(p/"metrics.csv",index=False)
primary=df[((df.family=="qsvc")&(df.mitigation=="normalized"))| (df.family!="qsvc")].copy()
primary.groupby(["dataset","family","variant","mode"])[["accuracy","degradation","disagreement","inference_seconds"]].agg(["mean","std","count"]).to_csv(p/"noise_summary.csv")
hist=json.loads(Path("results/phase6-seed-42/evaluation/historical_results.json").read_text())
write_json(p/"classical_reference.json",[r for r in hist if r["family"] in ("linear","rbf")])

_style()
for name in ("moons","circles","wine"):
 figu,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained",sharey=True)
 for ax,fam in zip(axes,("qsvc","pqk","vqc")):
  part=primary[(primary.dataset==name)&(primary.family==fam)]
  for v,color,offset in (("original",COLORS[1],-.08),("optimized",COLORS[0],.08)):
   g=part[part.variant==v]
   means=[g.ideal_accuracy.iloc[0]];sd=[0.]
   for mode in ("shots","gate","readout","combined"):
    vals=g[g["mode"]==mode].accuracy
    means.append(vals.mean());sd.append(vals.std() if len(vals)>1 else 0.)
   ax.errorbar(np.arange(5)+offset,means,yerr=sd,fmt="o-",capsize=3,color=color,label=v)
  ax.set(title=fam.upper(),xticks=range(5),xticklabels=["Exact","Shots","Gate","Readout","Combined"],ylim=(0,1.05))
  ax.tick_params(axis="x",rotation=30)
 axes[0].set_ylabel("Accuracy");axes[-1].legend()
 figu.suptitle(f"{name.title()} · Noise modes, combined mean ± SD over 3 seeds")
 _save(figu,fig/f"{name}_accuracy_modes.png")
 figu,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
 for j,fam in enumerate(("qsvc","pqk","vqc")):
  g=primary[(primary.dataset==name)&(primary.family==fam)&(primary.variant=="optimized")]
  for ax,metric,label in ((axes[0,j],"degradation","Accuracy change (ideal − noisy)"),
                          (axes[1,j],"inference_seconds","Batch inference (s)")):
   vals=[g[g["mode"]==m][metric].mean() for m in ("shots","gate","readout","combined")]
   ax.bar(range(4),vals,color=COLORS[0]);ax.set(title=f"{fam.upper()} · {label}",xticks=range(4),
       xticklabels=["Shots","Gate","Readout","Combined"])
   ax.tick_params(axis="x",rotation=25)
 figu.suptitle(f"{name.title()} · Optimized noise sensitivity")
 _save(figu,fig/f"{name}_sensitivity_time.png")

 for variant in ("original","optimized"):
  stem=f"{name}_qsvc_{variant}_combined_42"
  with np.load(p/f"{stem}.npz") as f:
   raw,norm,psd,ideal=(f[k].copy() for k in ("raw","normalized_train","psd_train","ideal"))
  figu,axes=plt.subplots(1,3,figsize=(11,3.7),layout="constrained")
  for ax,K,title in zip(axes,(ideal,raw,norm),("Ideal","Raw measured","Normalized")):
   im=ax.imshow(K,vmin=0,vmax=1,cmap="viridis");ax.set(title=title,xlabel="Training row",ylabel="Training row")
   figu.colorbar(im,ax=ax)
  figu.suptitle(f"{name.title()} · {variant} fidelity · handbook seed 42")
  _save(figu,fig/f"{name}_{variant}_kernel.png")
  figu,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
  for K,label in ((ideal,"Ideal"),(raw,"Raw"),(norm,"Normalized"),(psd,"PSD repaired")):
   axes[0].plot(np.linalg.eigvalsh((K+K.T)/2)[::-1],label=label)
  axes[0].set(title="Symmetric-part eigenvalues",xlabel="Index",ylabel="Eigenvalue");axes[0].legend(fontsize=8)
  axes[1].plot(np.diag(raw),".",label="Measured self-overlap")
  axes[1].axhline(1,color="gray",ls="--",label="Ideal")
  axes[1].set(title="Diagonal degradation",xlabel="Training row",ylabel="Self-overlap");axes[1].legend(fontsize=8)
  _save(figu,fig/f"{name}_{variant}_spectrum.png")

figu,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
for ax,name in zip(axes,("moons","circles","wine")):
 g=df[(df.dataset==name)&(df.family=="qsvc")&(df["mode"]=="combined")&(df.seed==42)]
 for v,color,offset in (("original",COLORS[1],-.18),("optimized",COLORS[0],.18)):
  vals=[g[(g.variant==v)&(g.mitigation==m)].accuracy.iloc[0] for m in ("raw","symmetric","normalized","psd")]
  ax.bar(np.arange(4)+offset,vals,.35,label=v,color=color)
 ax.set(title=name.title(),xticks=range(4),xticklabels=["Raw","Sym","Norm","PSD"],ylim=(0,1.05))
axes[0].set_ylabel("Accuracy");axes[-1].legend()
figu.suptitle("Handbook noise · kernel repair, seed 42")
_save(figu,fig/"mitigation.png")

figu,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
for ax,name in zip(axes,("moons","circles","wine")):
 g=df[(df.dataset==name)&(df.family=="qsvc")&(df["mode"]=="combined")&
      (df.mitigation=="normalized")]
 for v,color,offset in (("original",COLORS[1],-.18),("optimized",COLORS[0],.18)):
  h=g[g.variant==v]
  ax.bar(np.arange(3)+offset,[h.kta.mean(),h.effective_rank.mean()/100,h.off_diagonal_mae.mean()],.35,
         label=v,color=color)
 ax.set(title=name.title(),xticks=range(3),xticklabels=["KTA","Rank / 100","Off-diag MAE"])
axes[-1].legend();figu.suptitle("Normalized kernel diagnostics · combined noise, seed mean")
_save(figu,fig/"kernel_diagnostics.png")

figu,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for ax,fam,metric,label in zip(axes,("vqc","pqk"),("probability_mae","feature_mae"),
                              ("Probability MAE","Pauli feature MAE")):
 g=primary[(primary.family==fam)&(primary["mode"]=="combined")]
 for v,color,offset in (("original",COLORS[1],-.18),("optimized",COLORS[0],.18)):
  h=g[g.variant==v]
  ax.bar(np.arange(3)+offset,[h[h.dataset==n][metric].mean() for n in ("moons","circles","wine")],
         .35,label=v,color=color)
 ax.set(title=f"{fam.upper()} · {label}",xticks=range(3),xticklabels=["Moons","Circles","Wine"])
axes[-1].legend();figu.suptitle("Combined noise · mean over three seeds")
_save(figu,fig/"feature_probability_distortion.png")
write_json(p/"figure_manifest.json",[str(f.relative_to(p)) for f in sorted(fig.glob("*.png"))])
print(len(rows),"noise runs;",len(flat),"metric rows;",len(list(fig.glob("*.png"))),"figures")
