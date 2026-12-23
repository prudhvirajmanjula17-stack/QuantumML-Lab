"use client";
import {useEffect,useMemo,useState} from "react";
import {API,request,Family,families,names,pct} from "../lib/api";
import {Heading,Panel,Select,Note} from "./shared";
import {Chart,baseAxis} from "./chart";

type Column={name:string;missing:number;distinct:number;numeric:boolean;min:number|null;max:number|null};
type Dataset={id:string;name:string;sha256:string;rows:number;dimensions:number[];columns:Column[];preview:Record<string,string>[]};
type Selection={dataset_id:string;target:string;features:string[];qubits:number;test_fraction:number;seed:number};
type Details={classes:string[];class_counts:number[];train_class_counts:number[];test_class_counts:number[];
  preprocessing:{test_values_clipped:number};dimensions:number[]};
type Metrics={accuracy:number;balanced_accuracy:number;precision:number;recall:number;f1:number;
  confusion_matrix:number[][];training_seconds:number;inference_seconds:number;inference_seconds_per_sample:number;train_accuracy:number};
type Row={model:Family;config:Record<string,unknown>;metrics:Metrics;diagnostics:Record<string,unknown>;predictions:number[]};
type Result={dataset:Details;rows:Row[];labels:number[];protocol:string;parameter_origin:string;elapsed_seconds:number};
type CustomJob={id:string;status:string;error:string|null;result:Result|null;request:{kind?:string}};
type Visuals={train:number[][];test:number[][];train_labels:number[];test_labels:number[];
  models:Partial<Record<Family,{boundary?:{x:number[];y:number[];z:number[][]};kernel?:number[][]}>>};
const axis=(title:string)=>({...baseAxis,title:{text:title}});
const errorText=(e:unknown)=>e instanceof Error?e.message:"Request failed";
const seconds=(n:number)=>n.toFixed(4)+" s";
const colors=["#4bc9cf","#a49aff"];

export function CustomDatasetsPage() {
  const [datasets,setDatasets]=useState<Dataset[]>([]);
  const [id,setId]=useState("");
  const [target,setTarget]=useState("");
  const [features,setFeatures]=useState<string[]>([]);
  const [qubits,setQubits]=useState(2);
  const [fraction,setFraction]=useState(.25);
  const [seed,setSeed]=useState("42");
  const [models,setModels]=useState<Family[]>(["linear"]);
  const [confirmed,setConfirmed]=useState(false);
  const [validated,setValidated]=useState<Details|null>(null);
  const [busy,setBusy]=useState("");
  const [error,setError]=useState("");
  const [job,setJob]=useState<CustomJob|null>(null);
  const [visuals,setVisuals]=useState<Visuals|null>(null);
  const [view,setView]=useState<Family>("linear");
  const [history,setHistory]=useState<CustomJob[]>([]);
  const dataset=datasets.find(d=>d.id===id);
  const running=job?.status==="running"||job?.status==="queued";
  const quantum=models.some(m=>["qsvc","vqc","pqk"].includes(m));
  function choose(d:Dataset) {
    setId(d.id);
    const t=d.columns.find(c=>c.distinct===2&&!c.missing)?.name||d.columns[d.columns.length-1].name;
    setTarget(t);
    setFeatures(d.columns.filter(c=>c.name!==t&&c.numeric&&!c.missing).map(c=>c.name).slice(0,32));
    setValidated(null);setError("");
  }
  useEffect(()=>{
    let live=true;
    request<Dataset[]>("/custom/datasets").then(ds=>{if(live)setDatasets(ds)}).catch(e=>{if(live)setError(errorText(e))});
    return ()=>{live=false};
  },[]);
  useEffect(()=>{
    request<CustomJob[]>("/experiments").then(js=>setHistory(js.filter(j=>j.request.kind==="custom_dataset"))).catch(e=>setError(errorText(e)));
  },[job?.id,job?.status]);
  useEffect(()=>{setValidated(null)},[id,target,features,qubits,fraction,seed]);
  useEffect(()=>{
    if(!job||!["running","queued"].includes(job.status))return;
    const timer=setTimeout(()=>{
      request<CustomJob>("/experiments/"+job.id).then(setJob).catch(e=>setError(errorText(e)));
    },1200);
    return ()=>clearTimeout(timer);
  },[job]);
  useEffect(()=>{
    if(job?.status!=="completed")return;
    let live=true;
    request<Visuals>("/experiments/"+job.id+"/visuals").then(v=>{if(live)setVisuals(v)}).catch(e=>{if(live)setError(errorText(e))});
    return ()=>{live=false};
  },[job]);
  const selection=():Selection=>{
    if(!id||!target||features.length<qubits||features.length>32)
      throw new Error("Select a target and between the qubit count and 32 numeric features.");
    const n=Number(seed);
    if(!/^\d+$/.test(seed)||!Number.isSafeInteger(n)||n>2147483647)throw new Error("Enter a whole seed from 0 to 2147483647.");
    return {dataset_id:id,target,features,qubits,test_fraction:fraction,seed:n};
  };
  async function upload(file:File|undefined) {
    if(!file)return;
    setBusy("upload");setError("");
    try {
      if(file.size>1048576)throw new Error("CSV exceeds the 1 MiB limit.");
      const res=await fetch(API+"/custom/datasets?name="+encodeURIComponent(file.name),{
        method:"POST",headers:{"Content-Type":"text/csv"},body:file});
      const value=await res.json();
      if(!res.ok)throw new Error(typeof value.detail==="string"?value.detail:"Upload failed");
      const d=value as Dataset;
      setDatasets(prev=>[d,...prev.filter(x=>x.id!==d.id)]);choose(d);
    } catch(e){setError(errorText(e))} finally{setBusy("")}
  }
  async function validate() {
    setBusy("validate");setError("");
    try{setValidated(await request<Details>("/custom/validate",selection()))}
    catch(e){setValidated(null);setError(errorText(e))} finally{setBusy("")}
  }
  async function run() {
    setBusy("submit");setError("");
    try {
      const j=await request<CustomJob>("/custom/experiments",{...selection(),kind:"custom_dataset",models,confirm_quantum:confirmed});
      setVisuals(null);setView(models[0]);setJob(j);
    } catch(e){setError(errorText(e))} finally{setBusy("")}
  }
  async function cancel() {
    if(!job)return;
    try{setJob(await request<CustomJob>("/experiments/"+job.id+"/cancel",{}))}
    catch(e){setError(errorText(e))}
  }
  function toggleFeature(name:string) {
    setFeatures(prev=>prev.includes(name)?prev.filter(x=>x!==name):[...prev,name]);
  }
  function toggleModel(m:Family) {
    setModels(prev=>prev.includes(m)?prev.filter(x=>x!==m):[...prev,m]);
    setConfirmed(false);
  }
  const result=job?.result;
  const selectedRow=result?.rows.find(r=>r.model===view);
  const boundary=visuals?.models[view]?.boundary;
  const kernel=visuals?.models[view]?.kernel;
  const scatter=useMemo(()=>{
    if(!visuals||!result)return [];
    return [0,1].flatMap(label=>[
      {x:visuals.train.filter((_,i)=>visuals.train_labels[i]===label).map(p=>p[0]),
       y:visuals.train.filter((_,i)=>visuals.train_labels[i]===label).map(p=>p[1]),
       type:"scatter",mode:"markers",name:result.dataset.classes[label]+" train",marker:{color:colors[label],size:8}},
      {x:visuals.test.filter((_,i)=>visuals.test_labels[i]===label).map(p=>p[0]),
       y:visuals.test.filter((_,i)=>visuals.test_labels[i]===label).map(p=>p[1]),
       type:"scatter",mode:"markers",name:result.dataset.classes[label]+" test",marker:{color:colors[label],size:10,symbol:"x"}}
    ]);
  },[visuals,result]);
  return <>
    <Heading eyebrow="LOCAL EXPERIMENTS" title="Custom datasets" description="Explore a local binary classification CSV with the same scientific engines used in the lab."/>
    <Panel title="1. Load a CSV" sub="Files stay on this computer. UTF-8 CSV with a header, up to 1 MiB and 1,000 stored rows.">
      <div className="form-grid">
        <label className="field"><span>Upload CSV</span><input aria-label="Upload CSV" type="file" accept=".csv,text/csv" disabled={!!busy||running}
          onChange={e=>{void upload(e.target.files?.[0]);e.target.value=""}}/></label>
        <Select label="Local dataset" value={id} onChange={v=>{const d=datasets.find(x=>x.id===v);if(d)choose(d)}}
          options={[{value:"",label:"Select a dataset"},...datasets.map(d=>({value:d.id,label:d.name+" · "+d.rows+" rows"}))]}/>
      </div>
      {dataset&&<><p className="copy">Dimensions: {dataset.rows} rows × {dataset.columns.length} columns</p>
        <div className="table-wrap"><table><thead><tr>{dataset.columns.map(c=><th key={c.name}>{c.name}</th>)}</tr></thead>
        <tbody>{dataset.preview.map((r,i)=><tr key={i}>{dataset.columns.map(c=><td key={c.name}>{r[c.name]}</td>)}</tr>)}</tbody></table></div>
        <details className="copy"><summary>Column statistics</summary><div className="table-wrap"><table><thead><tr>
          <th>Column</th><th>Type</th><th>Missing</th><th>Distinct</th><th>Min</th><th>Max</th></tr></thead>
          <tbody>{dataset.columns.map(c=><tr key={c.name}><td>{c.name}</td><td>{c.numeric?"Numeric":"Text / mixed"}</td>
          <td>{c.missing}</td><td>{c.distinct}</td><td>{c.min??"—"}</td><td>{c.max??"—"}</td></tr>)}</tbody></table></div></details></>}
    </Panel>
    {dataset&&<Panel title="2. Configure preprocessing" sub="Choose a binary target and at least as many numeric features as qubits.">
      <div className="form-grid">
        <Select label="Target column" value={target} onChange={v=>{setTarget(v);setFeatures(f=>f.filter(x=>x!==v))}}
          options={dataset.columns.map(c=>({value:c.name,label:c.name}))}/>
        <Select label="Qubits / processed dimensions" value={String(qubits)} onChange={v=>setQubits(Number(v))}
          options={[{value:"2",label:"2 qubits"},{value:"4",label:"4 qubits"}]}/>
        <Select label="Test fraction" value={String(fraction)} onChange={v=>setFraction(Number(v))}
          options={[.2,.25,.3].map(v=>({value:String(v),label:(v*100)+"%"}))}/>
        <label className="field"><span>Random seed</span><input type="number" min="0" max="2147483647" value={seed}
          onChange={e=>setSeed(e.target.value)}/></label>
      </div>
      <p className="copy">Numeric features</p><div className="feature-options">{dataset.columns.filter(c=>c.name!==target).map(c=>
        <label className="check" key={c.name}><input type="checkbox" checked={features.includes(c.name)}
          disabled={!c.numeric||!!c.missing} onChange={()=>toggleFeature(c.name)}/>{c.name}{(!c.numeric||c.missing>0)&&" (invalid)"}</label>)}</div>
      <Note>Training rows determine scaling and PCA. Test values outside the training range are clipped to [0, π]. PCA is used when selected features exceed the qubit count.</Note>
      <button className="primary-btn" disabled={!!busy||running} onClick={()=>void validate()}>{busy==="validate"?"Validating…":"Validate split"}</button>
      {validated&&<><p className="pill">Split validated</p>
        <div className="two-col"><Chart height={240} label="Class distribution" data={[{type:"bar",name:"Train",x:validated.classes,y:validated.train_class_counts},
          {type:"bar",name:"Test",x:validated.classes,y:validated.test_class_counts}]} layout={{xaxis:axis("Class"),yaxis:axis("Samples"),barmode:"group"}}/>
        <Note>{validated.preprocessing.test_values_clipped} test feature values clipped. Class 1 is “{validated.classes[1]}” for precision and recall.</Note></div></>}
    </Panel>}
    {dataset&&<Panel title="3. Run models" sub="All models share the same split and processed features. Parameters use generic research baselines.">
      <div className="feature-options">{families.map(m=><label key={m} className="check"><input type="checkbox"
        checked={models.includes(m)} onChange={()=>toggleModel(m)} disabled={running}/>{names[m]}</label>)}</div>
      {quantum&&<><Note>Quantum simulation can be expensive. Limit 120 rows for 2 qubits or 64 for 4 qubits. VQC uses a reduced optimization budget.</Note>
        <label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/>I understand the local quantum workload</label></>}
      <div className="actions"><button className="primary-btn" disabled={!validated||!models.length||(quantum&&!confirmed)||!!busy||running}
        onClick={()=>void run()}>{busy==="submit"?"Submitting…":"Run selected models"}</button>
        {running&&<button onClick={()=>void cancel()}>Cancel experiment</button>}</div>
    </Panel>}
    <Panel title="Concepts and limitations" sub="A short guide to the experiment">
      <div className="copy">
        <details><summary>How do the models differ?</summary><p>Linear SVM separates classes with a straight boundary in processed space. RBF SVM can learn curved boundaries. Fidelity QSVC compares simulated quantum states. Projected SVM uses local Pauli measurements from those states. VQC trains rotation angles in a simulated circuit.</p></details>
        <details><summary>How should I read the metrics?</summary><p>Accuracy is the fraction of correct predictions. Balanced accuracy averages recall across classes. Precision measures how often positive predictions are correct, recall measures how many positives were found, and F1 combines precision and recall. The confusion matrix counts actual and predicted classes.</p></details>
        <details><summary>What do the quantum results mean?</summary><p>These are ideal local simulations. Circuit depth and gate counts describe the constructed circuits. A four-coordinate scatter plot shows only the first two coordinates. No physical hardware or quantum advantage is demonstrated.</p></details>
      </div>
    </Panel>
    {history.length>0&&<Panel title="Saved custom experiments" sub="Local runs are stored separately from historical benchmarks.">
      <details className="copy"><summary>Show saved runs</summary><div className="stack">{history.slice(0,20).map(h=><button className="report-link" key={h.id} disabled={running}
        onClick={()=>{setVisuals(null);setView(h.result?.rows[0]?.model||"linear");setJob({...h})}}>
        {h.id.slice(0,8)} · {h.result?.dataset.classes.join(" / ")||"CSV"} · {h.status}</button>)}</div></details>
    </Panel>}
    {error&&<div role="alert" className="state error">{error}</div>}
    {job&&<Panel title="4. Experiment results" sub={"Local run · "+job.id}>
      <div role="status" className="pill">{job.status}</div>
      {running&&<Note>Simulation is running locally. Results will appear when the job finishes.</Note>}
      {job.error&&<div role="alert" className="state error">{job.error}</div>}
      {result&&<><p className="copy">{result.protocol}. {result.parameter_origin}</p>
        <div className="table-wrap"><table><thead><tr>{["Model","Accuracy","Balanced","Precision","Recall","F1","Train","Inference","Per sample"].map(x=><th key={x}>{x}</th>)}</tr></thead>
          <tbody>{result.rows.map(r=><tr key={r.model}><td>{names[r.model]}</td><td>{pct(r.metrics.accuracy)}</td>
          <td>{pct(r.metrics.balanced_accuracy)}</td><td>{pct(r.metrics.precision)}</td><td>{pct(r.metrics.recall)}</td>
          <td>{pct(r.metrics.f1)}</td><td>{seconds(r.metrics.training_seconds)}</td><td>{seconds(r.metrics.inference_seconds)}</td>
          <td>{seconds(r.metrics.inference_seconds_per_sample)}</td></tr>)}</tbody></table></div>
        <div className="actions"><a className="primary-btn" href={API+"/experiments/"+job.id+"/download"}>Download results and configuration</a></div>
        <Select label="Visualize model" value={view} onChange={v=>setView(v as Family)} options={result.rows.map(r=>({value:r.model,label:names[r.model]}))}/>
        {selectedRow&&<><div className="two-col"><div><h3>Confusion matrix</h3>
          <Chart height={270} label="Confusion matrix" data={[{type:"heatmap",z:selectedRow.metrics.confusion_matrix,
            x:result.dataset.classes,y:result.dataset.classes,colorscale:"Viridis"}]}
            layout={{xaxis:axis("Predicted class"),yaxis:axis("Actual class")}}/></div>
          {visuals&&<div><h3>{visuals.train[0].length===4?"First two coordinates · projection":"Processed feature space"}</h3>
            <Chart height={270} label="Dataset split" data={scatter} layout={{xaxis:axis("Processed coordinate 1 (rad)"),
              yaxis:axis("Processed coordinate 2 (rad)"),margin:{l:60,r:15,t:12,b:80}}}/></div>}</div>
          {boundary&&<><h3>Decision boundary · 30 × 30 grid</h3>
            <Chart height={330} label="Decision boundary" data={[{type:"heatmap",x:boundary.x,y:boundary.y,z:boundary.z,
              colorscale:[[0,"#164c58"],[1,"#554694"]],showscale:false},...scatter]}
              layout={{xaxis:axis("Processed coordinate 1 (rad)"),yaxis:axis("Processed coordinate 2 (rad)")}}/></>}
          {kernel&&<><h3>Training kernel</h3><Chart height={320} label="Training kernel heatmap"
            data={[{type:"heatmap",z:kernel,colorscale:"Viridis"}]} layout={{xaxis:axis("Training sample"),yaxis:axis("Training sample")}}/></>}
          <details className="copy"><summary>Parameters and circuit properties</summary>
            <pre className="code">{JSON.stringify({config:selectedRow.config,diagnostics:selectedRow.diagnostics},null,2)}</pre></details></>}
      </>}
    </Panel>}
  </>;
}
