"use client";
import Link from "next/link";
import {usePathname} from "next/navigation";
import {Activity,Atom,BarChart3,BookOpen,Boxes,ChevronRight,CircuitBoard,FlaskConical,Grid2X2,
  Layers3,Menu,Database,MousePointer2,PanelLeftClose,SlidersHorizontal,Waypoints,X} from "lucide-react";
import {useEffect,useState,ReactNode} from "react";
import {request} from "../lib/api";

const nav=[
  {href:"/",label:"Research overview",icon:Grid2X2},
  {href:"/laboratory",label:"Experiment lab",icon:FlaskConical},
  {href:"/comparison",label:"Model comparison",icon:BarChart3},
  {href:"/circuits",label:"Circuit explorer",icon:CircuitBoard},
  {href:"/kernels",label:"Kernel explorer",icon:Layers3},
  {href:"/optimization",label:"Optimization",icon:SlidersHorizontal},
  {href:"/noise",label:"Noise laboratory",icon:Activity},
  {href:"/boundaries",label:"Decision boundaries",icon:Waypoints},
  {href:"/datasets",label:"Custom datasets",icon:Database},
  {href:"/reports",label:"Reports & guides",icon:BookOpen}
];
export function Shell({children}:{children:ReactNode}) {
  const path=usePathname(); const [open,setOpen]=useState(false);
  const [online,setOnline]=useState<boolean|null>(null);
  useEffect(()=>{setOpen(false)},[path]);
  useEffect(()=>{let live=true;const check=()=>request("/health").then(()=>live&&setOnline(true)).catch(()=>live&&setOnline(false));
    check();const id=setInterval(check,30000);return()=>{live=false;clearInterval(id)}},[]);
  const current=nav.find(n=>n.href===path)?.label||"Workspace";
  return <div className="app-shell">
    {open&&<button className="scrim" aria-label="Close navigation" onClick={()=>setOpen(false)}/>}
    <aside className={"sidebar "+(open?"open":"")}>
      <Link href="/" className="brand"><span className="brand-mark"><Atom size={29} strokeWidth={1.7}/></span>
        <span><strong>QuantumML</strong><small>LAB WORKSPACE</small></span></Link>
      <div className="nav-caption">WORKSPACE</div>
      <nav aria-label="Workspace navigation">{nav.map(({href,label,icon:Icon},i)=><Link key={href} href={href}
        aria-current={path===href?"page":undefined} className={"nav-item "+(path===href?"selected":"")+(i===5?" nav-break":"")}>
        <Icon size={18} strokeWidth={1.7}/><span>{label}</span>{path===href&&<ChevronRight size={14} className="nav-arrow"/>}</Link>)}</nav>
      <div className="sidebar-foot"><div className="local-icon"><Boxes size={18}/></div><div><strong>Local workspace</strong>
        <small>Research environment</small></div></div>
    </aside>
    <div className="workspace"><header className="topbar"><button className="mobile-menu" onClick={()=>setOpen(true)} aria-label="Open navigation"><Menu size={20}/></button>
      <div className="crumb"><span>Workspace</span><ChevronRight size={14}/><strong>{current}</strong></div>
      <div className={"connection "+(online===false?"offline":"")}><i/>{online===null?"Connecting":online?"API connected":"API offline"}</div>
    </header><main className="content">{children}</main><footer>QuantumML Lab <span>·</span> Local simulation workspace</footer></div>
  </div>;
}
