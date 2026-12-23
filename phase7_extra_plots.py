"""Render alignment, mitigation and optional sweep figures from saved results."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
import pandas as pd
from quantumml_lab.visualization.plots import _style,_save,plt,COLORS
p=Path("results/phase7-seed-42-v2");fig=p/"figures"
df=pd.read_csv(p/"metrics.csv")
_style()
figu,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained",sharey=True)
for ax,name in zip(axes,("moons","circles","wine")):
 for variant,color in (("original",COLORS[1]),("optimized",COLORS[0])):
  g=df[(df.dataset==name)&(df.family=="qsvc")&(df.variant==variant)&(df.mitigation=="normalized")]
  vals=[g[g["mode"]==mode].kta.mean() for mode in ("shots","gate","readout","combined")]
  ax.plot(range(4),vals,"o-",label=variant,color=color)
 ax.set(title=name.title(),xticks=range(4),xticklabels=["Shots","Gate","Readout","Combined"])
 ax.tick_params(axis="x",rotation=25)
axes[0].set_ylabel("Training KTA");axes[-1].legend()
figu.suptitle("Normalized fidelity kernel alignment · seed means")
_save(figu,fig/"alignment_modes.png")
opt=p/"optional"
if (opt/"results.json").exists():
 rows=json.loads((opt/"results.json").read_text())
 levels=("low","handbook","high","severe")
 figu,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained",sharey=True)
 for ax,fam in zip(axes,("qsvc","pqk","vqc")):
  for variant,color in (("original",COLORS[1]),("optimized",COLORS[0])):
   vals=[]
   for level in levels:
    if level=="handbook":
     s=df[(df.dataset=="moons")&(df.family==fam)&(df.variant==variant)&
          (df["mode"]=="combined")&(df.seed==42)]
     s=s[s.mitigation==("normalized" if fam=="qsvc" else "refit" if fam=="pqk" else "frozen")]
     vals.append(s.accuracy.iloc[0])
    else:
     r=next(r for r in rows if r["level"]==level and r["family"]==fam and r["variant"]==variant)
     vals.append(r["metrics"]["mitigation"]["normalized"]["accuracy"] if fam=="qsvc" else r["metrics"]["accuracy"])
   ax.plot(range(4),vals,"o-",label=variant,color=color)
  ax.set(title=fam.upper(),xticks=range(4),xticklabels=levels,ylim=(0,1.05))
  ax.tick_params(axis="x",rotation=25)
 axes[0].set_ylabel("Accuracy");axes[-1].legend()
 figu.suptitle("Moons · combined noise sweep, seed 42")
 _save(figu,fig/"noise_sweep.png")
 shots=[256,512,1024,2048,4096]; vals=[]
 for shot in shots:
  if shot==2048:
   vals.append(df[(df.dataset=="moons")&(df.family=="qsvc")&(df.variant=="original")&
    (df["mode"]=="combined")&(df.seed==42)&(df.mitigation=="normalized")].accuracy.iloc[0])
  else:
   vals.append(next(r for r in rows if r["level"]==f"shots_{shot}")["metrics"]["mitigation"]["normalized"]["accuracy"])
 figu,ax=plt.subplots(figsize=(6,4),layout="constrained")
 ax.plot(shots,vals,"o-",color=COLORS[0])
 ax.set(title="Moons · original QSVC, combined noise",xlabel="Shots per circuit",
        ylabel="Normalized-kernel accuracy",ylim=(0,1.05))
 _save(figu,fig/"shot_sensitivity.png")
(p/"figure_manifest.json").write_text(json.dumps([str(f.relative_to(p)) for f in sorted(fig.glob("*.png"))],indent=2))
