"use client";
import {useCallback,useEffect,useState,ReactNode} from "react";
import {request,datasets,families,names,Dataset,Family,Variant,titleCase} from "../lib/api";
import {AlertCircle,LoaderCircle,RefreshCw} from "lucide-react";

export function useData<T>(path:string|null) {
  const [data,setData]=useState<T|null>(null);
  const [error,setError]=useState<string|null>(null);
  const [loading,setLoading]=useState(false);
  const [version,setVersion]=useState(0);
  const retry=useCallback(()=>setVersion(v=>v+1),[]);
  useEffect(()=>{
    let active=true;
    setData(null); setError(null);
    if (!path) {setLoading(false);return;}
    setLoading(true);
    request<T>(path).then(v=>{if(active)setData(v)}).catch(e=>{if(active)setError(e.message)}).finally(()=>{if(active)setLoading(false)});
    return ()=>{active=false};
  },[path,version]);
  return {data,error,loading,retry};
}
export function State({loading,error,retry,children}:{loading:boolean;error:string|null;retry?:()=>void;children:ReactNode}) {
  if(loading)return <div className="state"><LoaderCircle className="spin" size={18}/> Loading research data</div>;
  if(error)return <div className="state error"><AlertCircle size={18}/> {error} {retry&&<button onClick={retry}><RefreshCw size={14}/> Retry</button>}</div>;
  return <>{children}</>;
}
export function Heading({eyebrow,title,description,action}:{eyebrow:string;title:string;description:string;action?:ReactNode}) {
  return <div className="page-heading"><div><div className="eyebrow"><span className="tiny-line"/>{eyebrow}</div>
    <h1>{title}</h1><p>{description}</p></div>{action}</div>;
}
export function Panel({title,sub,action,children,className=""}:{title:string;sub?:string;action?:ReactNode;children:ReactNode;className?:string}) {
  return <section className={"panel "+className}><div className="panel-head"><div><h2>{title}</h2>{sub&&<p>{sub}</p>}</div>{action}</div>{children}</section>;
}
export function Select({label,value,onChange,options}:{label:string;value:string;onChange:(v:string)=>void;options:{value:string;label:string}[]}) {
  return <label className="field"><span>{label}</span><select aria-label={label} value={value} onChange={e=>onChange(e.target.value)}>
    {options.map(o=><option key={o.value} value={o.value}>{o.label}</option>)}</select></label>;
}
export const datasetOptions=datasets.map(d=>({value:d,label:titleCase(d)}));
export const modelOptions=families.map(f=>({value:f,label:names[f]}));
export const variantOptions=[{value:"original",label:"Original"},{value:"optimized",label:"Optimized"}];
export function DatasetSelect({value,onChange}:{value:Dataset;onChange:(v:Dataset)=>void}) {
  return <Select label="Dataset" value={value} onChange={v=>onChange(v as Dataset)} options={datasetOptions}/>;
}
export function ModelSelect({value,onChange}:{value:Family;onChange:(v:Family)=>void}) {
  return <Select label="Model" value={value} onChange={v=>onChange(v as Family)} options={modelOptions}/>;
}
export function VariantSelect({value,onChange}:{value:Variant;onChange:(v:Variant)=>void}) {
  return <Select label="Configuration" value={value} onChange={v=>onChange(v as Variant)} options={variantOptions}/>;
}
export function Segments({value,onChange,items,label}:{value:string;onChange:(v:string)=>void;items:{value:string;label:string}[];label:string}) {
  return <div className="segments" role="group" aria-label={label}>{items.map(i=><button key={i.value}
    aria-pressed={value===i.value} className={value===i.value?"active":""} onClick={()=>onChange(i.value)}>{i.label}</button>)}</div>;
}
export function Note({children}:{children:ReactNode}) {return <div className="note"><AlertCircle size={16}/><span>{children}</span></div>}
