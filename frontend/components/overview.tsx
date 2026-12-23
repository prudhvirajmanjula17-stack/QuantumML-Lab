"use client";
import {useMemo,useState} from "react";
import Link from "next/link";
import {ArrowRight,BarChart3,Boxes,CheckCircle2,Cpu,FlaskConical,Layers3,Radio,ScanLine,Target} from "lucide-react";
import {Overview,Dataset,Variant,datasets,families,names,colors,pct} from "../lib/api";
import {Heading,Panel,State,useData,DatasetSelect,Segments,Note} from "./shared";
import {Chart,baseAxis} from "./chart";
import {Button} from "./ui/button";

export function OverviewPage(){
 const state=useData<Overview>("/overview");
 const [dataset,setDataset]=useState<Dataset>("moons");
 const [variant,setVariant]=useState<Variant>("optimized");
 const [mode,setMode]=useState("ideal");
 const data=state.data;
 const rows=data?.historical.filter(r=>r.dataset===dataset&&r.variant===variant)||[];
 const chartData=useMemo(()=>families.map(f=>{
   const row=data?.historical.find(r=>r.dataset===dataset&&r.variant===variant&&r.family===f);
   const ns=data?.noise.filter(r=>r.dataset===dataset&&r.variant===variant&&r.family===f&&r.mode==="combined")||[];
   const val=mode==="noisy"&&ns.length ? ns.reduce((a,b)=>a+b.accuracy,0)/ns.length : row?.historical_holdout_accuracy;
   return {type:"bar",name:names[f],x:[names[f]],y:val==null?[]:[val*100],marker:{color:colors[f]},
     hovertemplate:"%{x}<br>Accuracy %{y:.2f}%<extra></extra>",text:val==null?[]:[pct(val)],textposition:"outside"};
 }),[data,dataset,variant,mode]);
 const layout=useMemo(()=>({showlegend:false,margin:{l:48,r:14,t:25,b:58},
   xaxis:{...baseAxis,showgrid:false,automargin:true},yaxis:{...baseAxis,range:[0,110],ticksuffix:"%",dtick:25},
   bargap:.38}),[]);
 const best=rows.length?[...rows].sort((a,b)=>b.historical_holdout_accuracy-a.historical_holdout_accuracy)[0]:null;
 const acc=data?.accounting;
 const cards=[
  {label:"Supported datasets",value:data?.datasets,detail:"Binary classification",icon:Boxes},
  {label:"Implemented models",value:data?.models,detail:"Classical & quantum",icon:Layers3},
  {label:"Validation trials",value:data?.trials?.toLocaleString(),detail:"Nested search records",icon:Target},
  {label:"Simulated shots",value:typeof acc?.total_shots==="number"?(acc.total_shots/1e9).toFixed(2)+"B":undefined,detail:"Finite-shot sampling",icon:ScanLine}
 ];
 return <><Heading eyebrow="RESEARCH WORKSPACE" title="Research overview"
  description="Explore verified quantum and classical machine learning experiments."
  action={<Button asChild><Link href="/laboratory"><FlaskConical size={17}/> Open experiment lab <ArrowRight size={16}/></Link></Button>}/>
 <State {...state}>
 {data&&<>
 <div className="stats-grid">{cards.map(({label,value,detail,icon:Icon})=><div className="stat" key={label}>
   <div className="stat-top"><span>{label}</span><Icon size={18}/></div><strong>{value??"Unavailable"}</strong><small>{detail}</small></div>)}</div>
 <div className="overview-grid"><Panel title="Model performance" sub="Historical holdout · local simulation" className="performance"
  action={<BarChart3 size={19} className="muted-icon"/>}>
   <div className="filter-row"><DatasetSelect value={dataset} onChange={setDataset}/>
     <Segments label="Configuration" value={variant} onChange={v=>setVariant(v as Variant)} items={[{value:"original",label:"Original"},{value:"optimized",label:"Optimized"}]}/>
     <Segments label="Simulation" value={mode} onChange={setMode} items={[{value:"ideal",label:"Ideal"},{value:"noisy",label:"Combined noise"}]}/></div>
   <Chart data={chartData} layout={layout} height={330} label="Historical model accuracy comparison"/>
   <div className="chart-caption"><span className="dot cyan"/> {mode==="ideal"?"Exact historical holdout":"Quantum: mean of saved combined-noise seeds; classical: ideal reference"}</div>
 </Panel>
 <Panel title="Research notes" sub="Context for interpreting results" className="notes-panel">
  <div className="note-item"><div className="note-icon"><Target size={17}/></div><div><strong>Best ideal holdout</strong>
    <p>{best?`${names[best.family]} · ${pct(best.historical_holdout_accuracy)} on ${dataset}`:"Unavailable"}</p></div></div>
  <div className="note-item"><div className="note-icon"><Radio size={17}/></div><div><strong>Simulation accounting</strong>
    <p>{typeof acc?.total_circuits==="number"?acc.total_circuits.toLocaleString():"Unavailable"} sampled circuit instances across saved benchmarks.</p></div></div>
  <div className="note-item"><div className="note-icon"><CheckCircle2 size={17}/></div><div><strong>Scientific verification</strong>
   <p>{data.scientific_tests.passed!=null?`${data.scientific_tests.passed} tests passed in recorded verification.`:"Verification unavailable."}</p></div></div>
  <Note>Local simulations provide no evidence of quantum advantage. Historical holdouts were previously observed.</Note>
  <Link className="text-link" href="/reports">Read methodology <ArrowRight size={14}/></Link>
 </Panel></div>
 <Panel title="Recent local experiments" sub="Runs submitted from this workspace" action={<Link className="text-link" href="/laboratory">View lab <ArrowRight size={14}/></Link>}>
 {data.recent.length?<div className="table-wrap"><table><thead><tr><th>Dataset</th><th>Model</th><th>Status</th></tr></thead><tbody>{data.recent.map(j=><tr key={j.id}><td>{String(j.request.dataset ?? "Custom CSV")}</td><td>{String(j.request.model ?? (j.request.models as string[] | undefined)?.join(", ") ?? "—")}</td><td>{j.status}</td></tr>)}</tbody></table></div>:
 <div className="empty">No local experiments yet. Start a run in the experiment lab.</div>}
 </Panel>
 </>}
 </State></>;
}
