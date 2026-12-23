"use client";
import {useEffect,useMemo,useState} from "react";
import {Download,LoaderCircle,Play,Square} from "lucide-react";
import {API,Dataset,Family,Job,request,names,pct} from "../lib/api";
import {Heading,Panel,DatasetSelect,ModelSelect,Select,Note,State,useData} from "./shared";

type Estimate={train_samples:number;test_samples:number;simulated_circuits:number;simulated_shots:number;confirmation_required:boolean;note:string};
const applicability:Record<Family,string[]>={linear:["C"],rbf:["C","gamma"],
 qsvc:["C","bandwidth","feature_reps","entanglement","map"],
 pqk:["C","gamma","bandwidth","feature_reps","entanglement","map"],
 vqc:["bandwidth","feature_reps","entanglement","map","ansatz_reps","optimizer","budget"]};
const numeric:Record<string,{label:string;min:number;max:number;step:number;value:number}>={
 C:{label:"SVM regularization",min:.01,max:100,step:.01,value:1},
 gamma:{label:"Kernel gamma multiplier",min:.01,max:100,step:.01,value:1},
 bandwidth:{label:"Feature bandwidth",min:.1,max:2,step:.1,value:1},
 feature_reps:{label:"Feature-map repetitions",min:1,max:3,step:1,value:2},
 ansatz_reps:{label:"Ansatz depth",min:1,max:3,step:1,value:3},
 budget:{label:"Optimization budget",min:10,max:300,step:1,value:150}
};
const choices:Record<string,string[]>={entanglement:["linear","circular","full"],map:["zz","z","pauli"],optimizer:["COBYLA","SLSQP","L-BFGS-B"]};
export function LabPage(){
 const [dataset,setDataset]=useState<Dataset>("moons"),[model,setModel]=useState<Family>("linear");
 const [variant,setVariant]=useState("original"),[seed,setSeed]=useState(42);
 const [custom,setCustom]=useState<Record<string,string|number>>({});
 const [noise,setNoise]=useState(false),[noiseMode,setNoiseMode]=useState("combined");
 const [size,setSize]=useState("demo"),[shots,setShots]=useState(2048),[cx,setCx]=useState(.015),[readout,setReadout]=useState(.03);
 const [confirmed,setConfirmed]=useState(false),[estimate,setEstimate]=useState<Estimate|null>(null);
 const [job,setJob]=useState<Job|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState<string|null>(null);
 const history=useData<Job[]>("/experiments");
 const payload=useMemo(()=>({dataset,model,variant,seed,overrides:variant==="custom"?Object.fromEntries(
   Object.entries(custom).filter(([k])=>applicability[model].includes(k))):{},
   noise:noise?{mode:noiseMode,cx,readout,shots,size,confirmed}:null}),
   [dataset,model,variant,seed,custom,noise,noiseMode,cx,readout,shots,size,confirmed]);
 useEffect(()=>{setEstimate(null);setConfirmed(false)},[dataset,model,variant,seed,custom,noise,noiseMode,size,shots,cx,readout]);
 useEffect(()=>{
   if(!job||!["queued","running"].includes(job.status))return;
   const id=setInterval(()=>request<Job>("/experiments/"+job.id).then(j=>{
     setJob(j);if(!["queued","running"].includes(j.status))history.retry();
   }).catch(e=>setError(e.message)),1000);
   return()=>clearInterval(id);
 },[job,history.retry]);
 async function preview(){setError(null);try{setEstimate(await request<Estimate>("/experiments/estimate",payload));}catch(e){setError((e as Error).message)}}
 async function run(){setBusy(true);setError(null);try{setJob(await request<Job>("/experiments",payload));history.retry()}catch(e){setError((e as Error).message)}finally{setBusy(false)}}
 async function cancel(){if(job)try{setJob(await request<Job>("/experiments/"+job.id+"/cancel",{}));history.retry()}catch(e){setError((e as Error).message)}}
 const active=job&&["queued","running"].includes(job.status);
 return <><Heading eyebrow="LOCAL EXECUTION" title="Experiment lab" description="Configure and run a bounded experiment on your local machine."/>
 <div className="lab-grid"><Panel title="Experiment configuration" sub="Parameters are validated by the API">
 <div className="stack">
 <div className="form-grid"><DatasetSelect value={dataset} onChange={setDataset}/><ModelSelect value={model} onChange={v=>{setModel(v);setCustom({});if(v==="linear"||v==="rbf")setNoise(false)}}/></div>
 <Select label="Configuration" value={variant} onChange={setVariant} options={["original","optimized","custom"].map(v=>({value:v,label:v[0].toUpperCase()+v.slice(1)}))}/>
 <label className="field"><span>Random seed</span><input type="number" min={0} max={2147483647} value={seed} onChange={e=>setSeed(Number(e.target.value))}/></label>
 {variant==="custom"&&<div className="form-grid">{applicability[model].map(k=>numeric[k]?
   <label className="field" key={k}><span>{numeric[k].label}</span><input type="number" min={numeric[k].min} max={numeric[k].max}
   step={numeric[k].step} value={custom[k]??numeric[k].value} onChange={e=>setCustom({...custom,[k]:Number(e.target.value)})}/></label>:
   <Select key={k} label={k==="map"?"Feature map":k[0].toUpperCase()+k.slice(1)} value={String(custom[k]??choices[k][0])}
   onChange={v=>setCustom({...custom,[k]:v})} options={choices[k].map(v=>({value:v,label:v}))}/>)}</div>}
 {model!=="linear"&&model!=="rbf"&&<label className="check"><input type="checkbox" checked={noise} onChange={e=>setNoise(e.target.checked)}/> Finite-shot simulation</label>}
 {noise&&<><div className="form-grid">
 <Select label="Noise mode" value={noiseMode} onChange={setNoiseMode} options={["shots","gate","readout","combined"].map(v=>({value:v,label:v}))}/>
 <Select label="Workload" value={size} onChange={setSize} options={[{value:"demo",label:"Small demonstration"},{value:"full",label:"Full split"}]}/>
 <label className="field"><span>Shots</span><input type="number" min={128} max={4096} value={shots} onChange={e=>setShots(+e.target.value)}/></label>
 <label className="field"><span>CX depolarizing λ</span><input type="number" min={0} max={.2} step={.005} value={cx} onChange={e=>setCx(+e.target.value)}/></label>
 <label className="field"><span>Readout error</span><input type="number" min={0} max={.2} step={.01} value={readout} onChange={e=>setReadout(+e.target.value)}/></label>
 </div><button className="secondary-btn" onClick={preview}>Estimate workload</button>
 {estimate&&<Note>{estimate.simulated_circuits.toLocaleString()} circuit instances · {estimate.simulated_shots.toLocaleString()} simulated shots</Note>}
 {size==="full"&&<label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> I confirm the full simulation workload</label>}</>}
 <div className="actions"><button className="primary-btn" disabled={busy||!!active||(noise&&size==="full"&&(!confirmed||!estimate))} onClick={run}><Play size={15}/> Run experiment</button>
 {active&&<button className="secondary-btn" onClick={cancel}><Square size={14}/> Cancel</button>}</div>
 {error&&<div className="state error" role="alert">{error}</div>}
 </div></Panel>
 <div><Panel title="Execution status" sub="Status is reported by the local worker">
 {job?<><span className="pill">{active&&<LoaderCircle className="spin" size={13}/>} {job.status}</span><p className="copy">Elapsed {((job.finished_at??Date.now()/1000)-(job.started_at??job.created_at)).toFixed(1)} s</p>
 {active&&<p className="copy">Worker running. Completion percentage is unavailable.</p>}
 {job.error&&<div className="state error">{job.error}</div>}
 {job.result&&<><div className="stats-grid result-stats"><div className="stat"><small>Test accuracy</small><strong>{pct(Number(job.result.metrics.accuracy))}</strong></div>
 <div className="stat"><small>F1 score</small><strong>{pct(Number(job.result.metrics.f1))}</strong></div></div>
 <p className="copy">{job.result.protocol}</p>
 <div className="table-wrap"><table><tbody>{["balanced_accuracy","precision","recall","f1","training_seconds","inference_seconds","inference_seconds_per_sample"].map(k=>
 <tr key={k}><th>{k.replaceAll("_"," ")}</th><td>{typeof job.result!.metrics[k]==="number"?Number(job.result!.metrics[k]).toPrecision(4):"—"}</td></tr>)}</tbody></table></div>
 <pre className="code">{JSON.stringify(job.result.config,null,2)}</pre>
 <a className="secondary-btn" href={API+"/experiments/"+job.id+"/download"}><Download size={15}/> Download result</a></>}</>:
 <div className="empty">No experiment selected. Run a configuration to see its results.</div>}
 </Panel><Panel title="Local history" sub="Saved independently from historical benchmarks">
 <State {...history}>{history.data?.length?<div className="stack">{history.data.filter(j=>j.request.kind!=="custom_dataset").map(j=><button className="report-link" key={j.id} onClick={()=>setJob(j)}>
 {String(j.request.dataset)} · {names[j.request.model as Family]} · {j.status}</button>)}</div>:<div className="empty">No saved local runs.</div>}</State>
 </Panel></div></div></>;
}
