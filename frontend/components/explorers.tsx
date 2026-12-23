"use client";
import {useMemo,useState} from "react";
import {Download,ExternalLink,FileText,Maximize2} from "lucide-react";
import {API,Dataset,Family,Variant,Row,NoiseRow,request,names,colors,families,pct,titleCase} from "../lib/api";
import {Heading,Panel,State,useData,DatasetSelect,ModelSelect,VariantSelect,Select,Note,Segments} from "./shared";
import {Chart,baseAxis} from "./chart";

const opts=(values:string[])=>values.map(v=>({value:v,label:titleCase(v)}));
const pctAxis={...baseAxis,ticksuffix:"%",range:[0,105]};
function AccuracyChart({rows}:{rows:Row[]}) {
 const data=useMemo(()=>["original","optimized"].map((v,i)=>({type:"bar",name:titleCase(v),
 x:rows.filter(r=>r.variant===v).map(r=>names[r.family]),y:rows.filter(r=>r.variant===v).map(r=>r.historical_holdout_accuracy*100),
 marker:{color:i?"#8c83ff":"#526480"}})),[rows]);
 const layout=useMemo(()=>({barmode:"group",yaxis:pctAxis,legend:{orientation:"h",y:-.22},margin:{l:48,r:12,t:12,b:70}}),[]);
 return <Chart data={data} layout={layout} height={320} label="Original and optimized historical accuracy"/>;
}
export function ComparisonPage(){
 const [dataset,setDataset]=useState<Dataset>("moons"),[model,setModel]=useState("all"),[variant,setVariant]=useState("all");
 const [protocol,setProtocol]=useState("historical");
 const h=useData<Row[]>(`/benchmarks?dataset=${dataset}`);
 const n=useData<NoiseRow[]>(protocol==="combined"?`/noise?dataset=${dataset}`:null);
 const rows=(h.data||[]).filter(r=>(model==="all"||r.family===model)&&(variant==="all"||r.variant===variant));
 const chartRows=(h.data||[]).filter(r=>model==="all"||r.family===model);
 return <><Heading eyebrow="BENCHMARK ANALYSIS" title="Model comparison" description="Compare measured metrics and local simulator timings across classifiers."/>
 <div className="filters"><DatasetSelect value={dataset} onChange={setDataset}/>
 <Select label="Model" value={model} onChange={setModel} options={[{value:"all",label:"All models"},...families.map(f=>({value:f,label:names[f]}))]}/>
 <Select label="Configuration" value={variant} onChange={setVariant} options={opts(["all","original","optimized"])}/>
 <Select label="Protocol" value={protocol} onChange={setProtocol} options={[{value:"historical",label:"Historical holdout"},{value:"combined",label:"Combined noise"}]}/></div>
 <State {...h}>{protocol==="historical"?<>
 <Panel title="Accuracy comparison" sub="Historical holdout · exact local simulation"><AccuracyChart rows={chartRows}/></Panel>
 <Panel title="Measured metrics" sub="Times in seconds · unavailable values are omitted">
 <div className="table-wrap"><table><thead><tr>{["Model","Configuration","Accuracy","Balanced","Precision","Recall","F1","Fit (s)","Infer (s)","Per sample (s)","Depth","Gates","Weights"].map(t=><th key={t}>{t}</th>)}</tr></thead>
 <tbody>{rows.map(r=><tr key={r.family+r.variant}><td style={{color:colors[r.family]}}>{names[r.family]}</td><td>{r.variant}</td>
 <td>{pct(r.historical_holdout_accuracy)}</td><td>{pct(r.balanced_accuracy)}</td><td>{pct(r.precision)}</td><td>{pct(r.recall)}</td><td>{pct(r.f1)}</td>
 <td>{r.training_seconds.toFixed(4)}</td><td>{r.inference_seconds.toFixed(4)}</td><td>{r.inference_seconds_per_sample.toExponential(2)}</td>
 <td>{r.complexity?.depth??"—"}</td><td>{r.complexity?Object.values(r.complexity.gates).reduce((a,b)=>a+b,0):"—"}</td><td>{r.complexity?.quantum_weights??"—"}</td></tr>)}</tbody></table></div></Panel>
 <Panel title="Confusion matrices" sub="Rows are true labels · columns are predictions"><div className="two-col">
 {rows.map(r=><div key={r.family+r.variant}><h3>{names[r.family]} · {r.variant}</h3><MatrixTable m={r.confusion_matrix}/></div>)}</div></Panel>
 </>:<State {...n}><Panel title="Combined-noise results" sub="Finite-shot simulation · one row per saved seed">
 <div className="table-wrap"><table><thead><tr><th>Model</th><th>Configuration</th><th>Seed</th><th>Accuracy</th><th>Balanced</th><th>Precision</th><th>Recall</th><th>F1</th><th>Fit (s)</th><th>Infer (s)</th><th>Per sample (s)</th><th>Ideal</th></tr></thead><tbody>
 {(n.data||[]).filter(r=>r.mode==="combined"&&(model==="all"||r.family===model)&&(variant==="all"||r.variant===variant))
 .map(r=><tr key={r.family+r.variant+r.seed}><td>{names[r.family]}</td><td>{r.variant}</td><td>{r.seed}</td><td>{pct(r.accuracy)}</td>
 <td>{pct(r.balanced_accuracy)}</td><td>{pct(r.precision)}</td><td>{pct(r.recall)}</td><td>{pct(r.f1)}</td>
 <td>{r.training_seconds?.toFixed(4)??"—"}</td><td>{r.inference_seconds?.toFixed(4)??"—"}</td>
 <td>{r.inference_seconds_per_sample?.toExponential(2)??"—"}</td><td>{pct(r.ideal)}</td></tr>)}
 </tbody></table></div><Note>Classical models have no quantum noise mode. Other noisy metrics are available in the downloadable benchmark file.</Note></Panel>
 <Panel title="Seed confusion matrices" sub="Combined noise · rows are true labels">
 <div className="two-col">{(n.data||[]).filter(r=>r.mode==="combined"&&r.confusion_matrix&&(model==="all"||r.family===model)&&(variant==="all"||r.variant===variant))
 .map(r=><div key={r.family+r.variant+r.seed}><h3>{names[r.family]} · {r.variant} · seed {r.seed}</h3><MatrixTable m={r.confusion_matrix!}/></div>)}</div></Panel></State>}</State>
 <Note>Timings describe local computation. A dash means the metric is unavailable or inapplicable.</Note></>;
}
function MatrixTable({m}:{m:number[][]}){return <table className="matrix-table"><thead><tr><th>True / Pred.</th><th>0</th><th>1</th></tr></thead>
 <tbody>{m.map((r,i)=><tr key={i}><th>{i}</th>{r.map((v,j)=><td key={j} style={{background:i===j?"#263b53":"transparent"}}>{v}</td>)}</tr>)}</tbody></table>}

type CircuitInfo={depth:number;qubits:number;gates:Record<string,number>;parameters:number;entanglement:string;explanation:string;image_url:string};
export function CircuitPage(){
 const [dataset,setDataset]=useState<Dataset>("moons"),[variant,setVariant]=useState<Variant>("original");
 const [kind,setKind]=useState("feature"),[zoom,setZoom]=useState(false);
 const [model,setModel]=useState("qsvc"),[basis,setBasis]=useState("X");
 const s=useData<CircuitInfo>(`/circuits?dataset=${dataset}&variant=${variant}&kind=${kind}&basis=${basis}${kind==="feature"?"&model="+model:""}`);
 return <><Heading eyebrow="QUANTUM CIRCUITS" title="Circuit explorer" description="Inspect diagrams generated from the research engine’s Qiskit circuits."/>
 <div className="filters"><DatasetSelect value={dataset} onChange={setDataset}/><VariantSelect value={variant} onChange={setVariant}/>
 <Select label="Circuit" value={kind} onChange={setKind} options={[{value:"feature",label:"Feature map"},{value:"fidelity",label:"Compute–uncompute"},
 {value:"ansatz",label:"Variational ansatz"},{value:"vqc",label:"VQC circuit"},{value:"projection",label:"Projected measurement"}]}/>
 {kind==="feature"&&<Select label="Model" value={model} onChange={setModel} options={["qsvc","vqc","pqk"].map(v=>({value:v,label:names[v as Family]}))}/>}
 {kind==="projection"&&<Select label="Measurement basis" value={basis} onChange={setBasis} options={opts(["X","Y","Z"])}/>}</div>
 <State {...s}>{s.data&&<><Panel title="Circuit diagram" sub="Qiskit-generated circuit view" action={<div className="actions">
 <button className="secondary-btn" onClick={()=>setZoom(!zoom)}><Maximize2 size={15}/>{zoom?"Fit":"Zoom"}</button>
 <a className="secondary-btn" download href={API+s.data.image_url+"&download=true"}><Download size={15}/> PNG</a></div>}>
 <div style={{overflow:"auto"}}><img className="diagram" style={{minWidth:zoom?"150%":undefined}} src={API+s.data.image_url} alt="Qiskit circuit diagram"/></div>
 </Panel><Panel title="Circuit properties" sub="Properties of the displayed circuit"><div className="stats-grid">
 {[["Qubits",s.data.qubits],["Depth",s.data.depth],["Parameters",s.data.parameters],["Entanglement",s.data.entanglement]].map(([k,v])=>
 <div className="stat" key={k}><small>{k}</small><strong>{v}</strong></div>)}</div>
 <p className="copy">{s.data.explanation}</p><pre className="code">{JSON.stringify(s.data.gates,null,2)}</pre></Panel></>}</State></>;
}

type Kernel={matrix:number[][];labels:number[];eigenvalues:number[];diagnostics:Record<string,number>;source:string};
const heatScale=[[0,"#17243b"],[.3,"#35356d"],[.65,"#7971e8"],[1,"#5be2db"]];
export function KernelPage(){
 const [dataset,setDataset]=useState<Dataset>("moons"),[variant,setVariant]=useState<Variant>("optimized");
 const [kind,setKind]=useState("fidelity"),[sorted,setSorted]=useState(true),[mode,setMode]=useState("combined");
 const [seed,setSeed]=useState("42");
 const s=useData<Kernel>(`/kernels?dataset=${dataset}&variant=${variant}&kind=${kind}&mode=${mode}&seed=${seed}&sorted_view=${sorted}`);
 const heat=useMemo(()=>{
   if(!s.data)return [];
   const d=s.data;let ids=d.labels.map((_,i)=>i);
   return [{type:"heatmap",z:ids.map(i=>ids.map(j=>d.matrix[i][j])),colorscale:heatScale,hovertemplate:"Row %{y}, column %{x}<br>K = %{z:.4f}<extra></extra>"}];
 },[s.data,sorted]);
 const eig=useMemo(()=>s.data?[{type:"histogram",x:s.data.eigenvalues,nbinsx:25,marker:{color:"#8c83ff"}}]:[],[s.data]);
 const layout=useMemo(()=>({xaxis:{...baseAxis,title:"Training sample"},yaxis:{...baseAxis,title:"Training sample",autorange:"reversed"}}),[]);
 return <><Heading eyebrow="KERNEL GEOMETRY" title="Kernel explorer" description="Inspect saved similarities, spectra and training-only diagnostics."/>
 <div className="filters"><DatasetSelect value={dataset} onChange={setDataset}/><VariantSelect value={variant} onChange={setVariant}/>
 <Select label="Kernel" value={kind} onChange={setKind} options={[["rbf","Classical RBF"],["fidelity","Quantum fidelity"],["projected","Projected"],["raw","Raw noisy"],["normalized","Normalized noisy"],["psd","PSD corrected"]].map(([value,label])=>({value,label}))}/>
 {["raw","normalized","psd"].includes(kind)&&<><Select label="Noise mode" value={mode} onChange={v=>{setMode(v);setSeed("42")}} options={opts(["shots","gate","readout","combined"])}/>
 <Select label="Seed" value={seed} onChange={setSeed} options={(mode==="combined"?["42","7","19"]:["42"]).map(v=>({value:v,label:v}))}/></>}
 <label className="check"><input type="checkbox" checked={sorted} onChange={e=>setSorted(e.target.checked)}/> Class sorted</label></div>
 <State {...s}>{s.data&&<><div className="two-col"><Panel title="Kernel matrix" sub={s.data.source}><Chart data={heat} layout={layout} height={380}/></Panel>
 <Panel title="Eigenvalue distribution" sub="Eigenvalues of the symmetric part"><Chart data={eig} height={380}/></Panel></div>
 <Panel title="Kernel diagnostics" sub="Computed from the selected training matrix"><div className="stats-grid">
 {Object.entries(s.data.diagnostics).map(([k,v])=><div className="stat" key={k}><small>{k.replaceAll("_"," ")}</small><strong>{v.toFixed(3)}</strong></div>)}</div>
 <div className="copy">Alignment measures agreement with class labels. Effective rank summarizes how many eigenvalue directions carry weight. Diagonal values describe self-similarity. Within-class and between-class averages describe separation.</div></Panel></>}</State></>;
}

type Nested={dataset:string;family:string;fold:number;balanced_accuracy:number;accuracy:number;f1:number};
type Opt={nested:Nested[];fresh:{dataset:string;family:string;variant:string;seed:number;accuracy:number;balanced_accuracy:number}[];
 selected:Record<string,Record<string,unknown>>;trials:{trials:number;elapsed_seconds:number}};
type Trial={context:string;config:Record<string,unknown>;stage:string;index:number;seed:number;scores:{balanced_accuracy:number};seconds:number};
type Convergence={optimizer?:{history:number[];objective_calls:number;success:boolean;message:string};note:string};
export function OptimizationPage(){
 const [dataset,setDataset]=useState<Dataset>("moons"),[model,setModel]=useState<Family>("qsvc");
 const [variant,setVariant]=useState<Variant>("optimized");
 const s=useData<Opt>(`/optimization?dataset=${dataset}&model=${model}`);
 const trials=useData<Trial[]>(`/optimization/trials?dataset=${dataset}&model=${model}`);
 const conv=useData<Convergence>(model==="vqc"?`/optimization/convergence?dataset=${dataset}&variant=${variant}`:null);
 const historical=useData<Row[]>(`/benchmarks?dataset=${dataset}&model=${model}`);
 const alignment=useData<{model:Family;variant:Variant;kta:number;effective_rank:number}[]>(`/optimization/alignment?dataset=${dataset}`);
 const foldData=useMemo(()=>s.data?[false,true].map((baseline)=>({type:"scatter",mode:"lines+markers",
  name:baseline?"Original":"Selected procedure",x:s.data!.nested.filter(r=>r.family.endsWith("-baseline")===baseline).map(r=>r.fold+1),
  y:s.data!.nested.filter(r=>r.family.endsWith("-baseline")===baseline).map(r=>100*r.balanced_accuracy),
  line:{color:baseline?"#8294ae":"#8c83ff"}})):[],[s.data]);
 const trialData=useMemo(()=>trials.data?[{type:"scatter",mode:"markers",name:"Validation score",
  x:trials.data.map(t=>typeof t.config.bandwidth==="number"?t.config.bandwidth:t.index),
  y:trials.data.map(t=>100*t.scores.balanced_accuracy),text:trials.data.map(t=>t.stage),
  marker:{color:"#4bc9cf",size:7,opacity:.65},hovertemplate:"Setting %{x}<br>Balanced accuracy %{y:.1f}%<extra></extra>"}]:[],[trials.data]);
 const convergence=useMemo(()=>conv.data?.optimizer?[{type:"scatter",mode:"lines",x:conv.data.optimizer.history.map((_,i)=>i+1),
  y:conv.data.optimizer.history,line:{color:"#c18bf0"}}]:[],[conv.data]);
 const sensitivity=useMemo(()=>{
  const rows=(trials.data||[]).filter(r=>r.context==="full-training"&&r.stage==="screen");
  const base=rows[0]?.config;
  if(!base)return [];
  const controlled=rows.filter(r=>Object.keys(base).every(k=>k==="bandwidth"||r.config[k]===base[k])&&typeof r.config.bandwidth==="number");
  const groups=new Map<number,number[]>();
  controlled.forEach(r=>{const b=Number(r.config.bandwidth);groups.set(b,[...(groups.get(b)||[]),r.scores.balanced_accuracy])});
  const keys=[...groups.keys()].sort((a,b)=>a-b);
  return [{type:"scatter",mode:"lines+markers",x:keys,y:keys.map(k=>100*groups.get(k)!.reduce((a,b)=>a+b,0)/groups.get(k)!.length),
   line:{color:"#4bc9cf"},name:"Bandwidth sensitivity"}];
 },[trials.data]);
 const sensitivityRows=useMemo(()=>{
  const groups=new Map<string,number[]>();
  (trials.data||[]).filter(r=>r.context==="full-training"&&["screen","finalist"].includes(r.stage)).forEach(r=>{
   const key=JSON.stringify([r.stage,r.config.optimizer??"—",r.config.initialization??"—",r.seed]);
   groups.set(key,[...(groups.get(key)||[]),r.scores.balanced_accuracy]);
  });
  return [...groups].map(([k,v])=>({key:k,values:JSON.parse(k) as string[],score:v.reduce((a,b)=>a+b,0)/v.length,count:v.length}));
 },[trials.data]);
 return <><Heading eyebrow="TRAINING-ONLY SELECTION" title="Optimization laboratory" description="Explore nested validation, search records and frozen configurations."/>
 <div className="filters"><DatasetSelect value={dataset} onChange={setDataset}/><ModelSelect value={model} onChange={setModel}/></div>
 <State {...s}>{s.data&&<><div className="stats-grid">
 <div className="stat"><small>All search trials</small><strong>{s.data.trials.trials.toLocaleString()}</strong></div>
 <div className="stat"><small>Search wall time</small><strong>{s.data.trials.elapsed_seconds.toFixed(2)} s</strong></div></div>
 <State {...historical}><Panel title="Historical holdout" sub="Previously observed test partition"><AccuracyChart rows={historical.data||[]}/></Panel></State>
 <Panel title="Outer-fold performance" sub="Balanced accuracy · nested validation"><Chart data={foldData} layout={{yaxis:pctAxis,xaxis:{...baseAxis,title:"Outer fold"},legend:{orientation:"h",y:-.2}}}/></Panel>
 <Panel title="Selected configuration" sub="Frozen after training-only selection"><pre className="code">{JSON.stringify(s.data.selected[dataset]?.[model],null,2)}</pre></Panel>
 <State {...alignment}><Panel title="Kernel alignment" sub="Training-only kernel-target alignment">
 <Chart data={["original","optimized"].map((v,i)=>({type:"bar",name:titleCase(v),
 x:(alignment.data||[]).filter(r=>r.variant===v).map(r=>names[r.model]),
 y:(alignment.data||[]).filter(r=>r.variant===v).map(r=>r.kta),marker:{color:i?"#8c83ff":"#8294ae"}}))}
 layout={{barmode:"group",legend:{orientation:"h",y:-.2}}}/></Panel></State>
 <Panel title="Fresh synthetic evaluation" sub="Original training fit · new generated samples">
 {s.data.fresh.length?<div className="table-wrap"><table><thead><tr><th>Seed</th><th>Configuration</th><th>Accuracy</th><th>Balanced accuracy</th></tr></thead>
 <tbody>{s.data.fresh.map(r=><tr key={r.seed+r.variant}><td>{r.seed}</td><td>{r.variant}</td><td>{pct(r.accuracy)}</td><td>{pct(r.balanced_accuracy)}</td></tr>)}</tbody></table></div>:<div className="empty">No independent fresh Wine dataset is available.</div>}</Panel>
 </>}</State>
 <State {...trials}><Panel title="Search history" sub="Validation scores by bandwidth, or candidate index for classical models"><Chart data={trialData} layout={{yaxis:pctAxis,xaxis:{...baseAxis,title:"Bandwidth / candidate index"}}}/></Panel>
 {["qsvc","pqk","vqc"].includes(model)&&<Panel title="Bandwidth sensitivity" sub="Full-training screen · other baseline settings fixed">
 <Chart data={sensitivity} layout={{yaxis:pctAxis,xaxis:{...baseAxis,title:"Feature bandwidth"}}}/></Panel>}
 {model==="vqc"&&<Panel title="Optimizer and initialization sensitivity" sub="Descriptive validation averages across recorded candidates">
 <div className="table-wrap"><table><thead><tr>{["Stage","Optimizer","Initialization","Seed","Mean balanced","Trials"].map(v=><th key={v}>{v}</th>)}</tr></thead>
 <tbody>{sensitivityRows.map(r=><tr key={r.key}>{r.values.map((v,i)=><td key={i}>{v}</td>)}<td>{pct(r.score)}</td><td>{r.count}</td></tr>)}</tbody></table></div></Panel>}</State>
 {model==="vqc"&&<State {...conv}><Panel title="VQC convergence" sub="Final-fit objective evaluations"><VariantSelect value={variant} onChange={setVariant}/>
 <Chart data={convergence}/><p className="copy">{conv.data?.optimizer?.message}</p></Panel></State>}
 <Note>Nested scores evaluate the selection procedure. Historical holdout scores were previously observed. Fresh synthetic samples share the generator geometry.</Note></>;
}

export function NoisePage(){
 const [dataset,setDataset]=useState<Dataset>("moons"),[model,setModel]=useState<Family>("qsvc");
 const [variant,setVariant]=useState<Variant>("optimized");
 const s=useData<NoiseRow[]>(`/noise?dataset=${dataset}&model=${model}`);
 const settings=useData<{cx:number;readout:number;shots:number}>("/noise/settings");
 type Sweep={level:string;family:Family;variant:Variant;noise:{cx:number;readout:number;shots:number};
  metrics:{mitigation?:Record<string,{accuracy:number}>;accuracy?:number;probability_mae?:number;feature_mae?:number}};
 const sw=useData<Sweep[]>("/noise/sweeps");
 const rows=(s.data||[]).filter(r=>r.variant===variant);
 const noiseChart=useMemo(()=>["ideal","shots","gate","readout","combined"].map(mode=>{
  const a=rows.filter(r=>r.mode===(mode==="ideal"?"shots":mode));
  return {type:"bar",name:titleCase(mode),x:a.map(r=>mode==="ideal"?"Exact":mode+" · "+r.seed),
    y:a.map(r=>100*(mode==="ideal"?r.ideal:r.accuracy)),marker:{color:mode==="ideal"?"#8294ae":"#8c83ff"}};
 }),[rows]);
 const sweepChart=useMemo(()=>{
  const vals=(sw.data||[]).filter(r=>r.family===model&&r.variant===variant&&["low","handbook","high","severe"].includes(r.level)).sort((a,b)=>a.noise.cx-b.noise.cx);
  return [{type:"scatter",mode:"lines+markers",x:vals.map(r=>100*r.noise.cx),y:vals.map(r=>100*(r.metrics.mitigation?.normalized.accuracy??r.metrics.accuracy??NaN)),
   line:{color:"#4bc9cf"},name:"Moons sweep"}];
 },[sw.data,model,variant]);
 const shotChart=useMemo(()=>[{type:"scatter",mode:"lines+markers",name:"Original Moons QSVC",
  x:(sw.data||[]).filter(r=>r.level.startsWith("shots_")).sort((a,b)=>a.noise.shots-b.noise.shots).map(r=>r.noise.shots),
  y:(sw.data||[]).filter(r=>r.level.startsWith("shots_")).sort((a,b)=>a.noise.shots-b.noise.shots).map(r=>100*(r.metrics.mitigation?.normalized.accuracy??NaN)),
  line:{color:"#c18bf0"}}],[sw.data]);
 const combined=rows.filter(r=>r.mode==="combined");
 const mean=combined.length?combined.reduce((a,b)=>a+b.accuracy,0)/combined.length:null;
 const sd=mean!==null&&combined.length>1?Math.sqrt(combined.reduce((a,b)=>a+(b.accuracy-mean)**2,0)/(combined.length-1)):null;
 return <><Heading eyebrow="ROBUSTNESS STUDY" title="Noise laboratory" description="Explore synthetic Aer noise, mitigation and seed sensitivity."/>
 <div className="filters"><DatasetSelect value={dataset} onChange={setDataset}/>
 <Select label="Model" value={model} onChange={v=>setModel(v as Family)} options={["qsvc","vqc","pqk"].map(v=>({value:v,label:names[v as Family]}))}/>
 <VariantSelect value={variant} onChange={setVariant}/></div>
 <div className="stats-grid">{[["CX depolarizing λ",pct(settings.data?.cx)],["Readout error",pct(settings.data?.readout)],["Shots",settings.data?.shots.toLocaleString()??"—"],
 ["Combined mean",pct(mean)]].map(([k,v])=><div className="stat" key={k}><small>{k}</small><strong>{v}</strong></div>)}</div>
 <State {...s}><Panel title="Accuracy by simulation mode" sub="Saved seeds · local finite-shot simulation"><Chart data={noiseChart} layout={{showlegend:false,yaxis:pctAxis}}/>
 <p className="copy">Combined sample SD {pct(sd)} · degradation {mean!==null&&combined.length?((combined[0].ideal-mean)*100).toFixed(2)+" percentage points":"Unavailable"}</p></Panel>
 <Panel title="Robustness by configuration" sub="Combined noise · mean across saved seeds">
 <Chart data={["original","optimized"].map(v=>{const a=(s.data||[]).filter(r=>r.variant===v&&r.mode==="combined");return {
 type:"bar",name:titleCase(v),x:["Ideal","Combined"],y:a.length?[100*a[0].ideal,100*a.reduce((n,r)=>n+r.accuracy,0)/a.length]:[]}})}
 layout={{barmode:"group",yaxis:pctAxis,legend:{orientation:"h",y:-.2}}}/></Panel>
 <Panel title="Seed diagnostics" sub="Raw diagonal and distortion metrics where available"><div className="table-wrap"><table><thead><tr>
 {["Mode","Seed","Accuracy","Diagonal mean","VQC probability MAE","Projected feature MAE"].map(t=><th key={t}>{t}</th>)}</tr></thead>
 <tbody>{rows.map(r=><tr key={r.mode+r.seed}><td>{r.mode}</td><td>{r.seed}</td><td>{pct(r.accuracy)}</td>
 <td>{r.diagnostics?.diagonal_mean?.toFixed(3)??"—"}</td><td>{r.probability_mae?.toFixed(3)??"—"}</td><td>{r.feature_mae?.toFixed(3)??"—"}</td></tr>)}</tbody></table></div></Panel>
 {model==="qsvc"&&<Panel title="Kernel mitigation" sub="Accuracy by repair method and combined-noise seed">
 <Chart data={["raw","symmetric","normalized","psd"].map((k,i)=>({type:"bar",name:k,x:combined.map(r=>"Seed "+r.seed),y:combined.map(r=>100*r.mitigation[k]),marker:{color:["#8294ae","#4bc9cf","#8c83ff","#c18bf0"][i]}}))}
 layout={{barmode:"group",yaxis:pctAxis,legend:{orientation:"h",y:-.2}}}/></Panel>}</State>
 <State {...sw}><Panel title="Reduced noise sweep" sub="Moons only · seed 42 · readout varies with CX"><Chart data={sweepChart} layout={{xaxis:{...baseAxis,title:"CX depolarizing λ (%)"},yaxis:pctAxis}}/></Panel>
 <Panel title="Shot sensitivity" sub="Moons · original QSVC · handbook noise · seed 42"><Chart data={shotChart} layout={{xaxis:{...baseAxis,title:"Simulated shots"},yaxis:pctAxis}}/></Panel></State>
 <Note>These channels are synthetic. No device calibration or physical hardware execution is represented. Full simulations require confirmation in the experiment lab.</Note></>;
}

type Boundary={xx?:number[][];yy?:number[][];prediction?:number[][];projection?:boolean;X:number[][];T:number[][];y:number[];yt:number[];predictions:number[]};
function BoundaryChart({dataset,model,variant}:{dataset:Dataset;model:Family;variant:Variant}){
 const s=useData<Boundary>(`/boundaries?dataset=${dataset}&model=${model}&variant=${variant}`);
 const data=useMemo(()=>{
  if(!s.data)return [];
  const d=s.data; const wrong=d.T.filter((_,i)=>d.yt[i]!==d.predictions[i]);
  return [...(d.xx&&d.yy?[{type:"heatmap",x:d.xx[0],y:d.yy.map(r=>r[0]),z:d.prediction,colorscale:[[0,"#29335d"],[1,"#245659"]],showscale:false,hoverinfo:"skip"}]:[]),
   ...[0,1].flatMap(c=>[{type:"scatter",mode:"markers",name:"Train "+c,x:d.X.filter((_,i)=>d.y[i]===c).map(p=>p[0]),
    y:d.X.filter((_,i)=>d.y[i]===c).map(p=>p[1]),marker:{color:c?"#4bc9cf":"#9a90ff",size:7}},
    {type:"scatter",mode:"markers",name:"Test "+c,x:d.T.filter((_,i)=>d.yt[i]===c).map(p=>p[0]),
    y:d.T.filter((_,i)=>d.yt[i]===c).map(p=>p[1]),marker:{color:c?"#4bc9cf":"#9a90ff",size:9,symbol:"circle-open"}}]),
    {type:"scatter",mode:"markers",name:"Misclassified",x:wrong.map(p=>p[0]),y:wrong.map(p=>p[1]),marker:{color:"#f49d72",symbol:"x",size:12}}];
 },[s.data]);
 return <State {...s}>{dataset==="wine"&&<Note>First two scaled PCA components only. Predictions use all four features, and no two-dimensional decision region is shown.</Note>}<Chart data={data} height={420} layout={{xaxis:{...baseAxis,title:dataset==="wine"?"Scaled PC 1":"Feature 1 (radians)"},yaxis:{...baseAxis,title:dataset==="wine"?"Scaled PC 2":"Feature 2 (radians)"},
 legend:{orientation:"h",y:-.2},margin:{l:58,r:10,t:10,b:85}}}/></State>;
}
export function BoundaryPage(){
 const [dataset,setDataset]=useState<Dataset>("moons"),[model,setModel]=useState<Family>("qsvc"),[variant,setVariant]=useState<Variant>("optimized");
 const [compare,setCompare]=useState(false),[second,setSecond]=useState<Family>("rbf");
 const [comparison,setComparison]=useState("model");
 const secondModel=comparison==="configuration"?model:second;
 const secondVariant=comparison==="configuration"?(variant==="original"?"optimized":"original"):variant;
 return <><Heading eyebrow="CLASSIFICATION GEOMETRY" title="Decision boundaries" description="Inspect saved 30 × 30 model predictions with training and test points."/>
 <div className="filters"><Select label="Dataset" value={dataset} onChange={v=>setDataset(v as Dataset)} options={opts(["moons","circles","wine"])}/>
 <ModelSelect value={model} onChange={setModel}/><VariantSelect value={variant} onChange={setVariant}/>
 <label className="check"><input type="checkbox" checked={compare} onChange={e=>setCompare(e.target.checked)}/> Side-by-side</label>
 {compare&&<Select label="Compare by" value={comparison} onChange={setComparison} options={[{value:"model",label:"Model"},{value:"configuration",label:"Configuration"}]}/>}
 {compare&&comparison==="model"&&<Select label="Second model" value={second} onChange={v=>setSecond(v as Family)} options={families.map(f=>({value:f,label:names[f]}))}/>}</div>
 <div className={compare?"two-col":""}><div className={compare?"stack":""}><Panel title={names[model]} sub={variant+(dataset==="wine"?" · PCA projection":" · saved grid")}><BoundaryChart dataset={dataset} model={model} variant={variant}/></Panel></div>
 {compare&&<Panel title={names[secondModel]} sub={secondVariant+(dataset==="wine"?" · PCA projection":" · saved grid")}><BoundaryChart dataset={dataset} model={secondModel} variant={secondVariant}/></Panel>}</div></>;
}

const methodology=[
 ["Classical machine learning","Linear SVMs separate classes with a hyperplane. RBF SVMs use a distance-based kernel to represent nonlinear boundaries."],
 ["Quantum feature encoding","Parameterized gates map each scaled feature vector to a quantum state. Feature bandwidth controls the input angles."],
 ["Fidelity QSVC","The kernel measures squared state overlap. An SVM uses the resulting similarity matrix to classify samples."],
 ["Variational classifier","A trainable circuit transforms encoded states. An optimizer adjusts rotation angles to minimize training loss."],
 ["Projected quantum kernels","Local Pauli expectations form a classical feature vector. An RBF kernel compares these vectors."],
 ["Model optimization","Inner folds select settings using training data. Outer folds estimate the selection procedure’s performance."],
 ["Noise simulation","Aer samples synthetic gate and readout channels locally. Finite-shot estimates fluctuate."],
 ["Error mitigation","Symmetrization, diagonal normalization and PSD projection alter measured kernels. Effects on accuracy can vary."]
];
type Artifact={id:string;name:string};
export function ReportsPage(){
 const s=useData<Artifact[]>("/artifacts");const [figs,setFigs]=useState(false);
 return <><Heading eyebrow="RESEARCH LIBRARY" title="Reports & guides" description="Download the original research records and review the methodology."/>
 <Panel title="Artifact library" sub="Allowlisted local reports, tables and figures" action={<button className="secondary-btn" onClick={()=>setFigs(!figs)}>{figs?"Show reports":"Show figures"}</button>}>
 <State {...s}><div className="report-list">{(s.data||[]).filter(f=>f.id.startsWith("figure-")===figs).map(f=>
 <a className="report-link" key={f.id} href={API+"/artifacts/"+encodeURIComponent(f.id)}><FileText size={16}/><span>{f.name}</span><Download size={14}/></a>)}</div></State></Panel>
 <Panel title="Methodology" sub="A guide to the methods used in this workspace"><div className="two-col copy">
 {methodology.map(([h,p])=><div key={h}><h3>{h}</h3><p>{p}</p></div>)}</div></Panel></>;
}
