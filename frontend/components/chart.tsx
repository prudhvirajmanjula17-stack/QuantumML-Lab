"use client";
import {useEffect,useRef,useState} from "react";
const EMPTY_LAYOUT:Record<string,unknown>={};
export function Chart({data,layout=EMPTY_LAYOUT,height=360,label="Interactive scientific chart"}:
  {data:unknown[];layout?:Record<string,unknown>;height?:number;label?:string}) {
  const ref=useRef<HTMLDivElement>(null);
  const [error,setError]=useState(false);
  useEffect(()=>{
    const host=ref.current;if(!host)return;
    const el=document.createElement("div");el.style.width="100%";el.style.height=height+"px";host.appendChild(el);
    let cancelled=false;let cleanup:(()=>void)|undefined;
    import("plotly.js-dist-min").then(async mod=>{
      if(cancelled)return;
      const p=mod.default;
      await p.react(el,data,{paper_bgcolor:"transparent",plot_bgcolor:"transparent",
        font:{family:"Inter, -apple-system, sans-serif",color:"#aab8ce",size:12},
        margin:{l:55,r:20,t:16,b:50},autosize:true,
        xaxis:{gridcolor:"#26334a",zerolinecolor:"#354158"},
        yaxis:{gridcolor:"#26334a",zerolinecolor:"#354158"},
        ...layout},{responsive:true,displaylogo:false,modeBarButtonsToRemove:["lasso2d","select2d"]});
      if(cancelled){p.purge(el);return;}
      setError(false);
      cleanup=()=>p.purge(el);
    }).catch(()=>{if(!cancelled)setError(true)});
    return ()=>{cancelled=true;cleanup?.();el.remove()};
  },[data,layout,height]);
  return <div className="chart-wrap" style={{minHeight:height}} role="img" aria-label={label}>
    {error&&<div className="state error">Chart could not be rendered. Refresh the page to retry.</div>}
    <div ref={ref} style={{width:"100%",height}}/>
  </div>;
}
export const baseAxis={gridcolor:"#26334a",zerolinecolor:"#354158",automargin:true};
