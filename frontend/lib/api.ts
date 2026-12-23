export const API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
export type Dataset = "moons" | "circles" | "wine";
export type Family = "linear" | "rbf" | "qsvc" | "vqc" | "pqk";
export type Variant = "original" | "optimized";
export const datasets: Dataset[] = ["moons","circles","wine"];
export const families: Family[] = ["linear","rbf","qsvc","vqc","pqk"];
export const names: Record<Family,string> = {linear:"Linear SVM",rbf:"RBF SVM",qsvc:"Fidelity QSVC",vqc:"VQC",pqk:"Projected SVM"};
export const colors: Record<Family,string> = {linear:"#8a9bb4",rbf:"#4bc9cf",qsvc:"#8c83ff",vqc:"#df9b62",pqk:"#c18bf0"};
export async function request<T>(path:string, body?:unknown):Promise<T> {
  const res=await fetch(API+path, body===undefined ? {cache:"no-store"} : {
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)
  });
  if (!res.ok) {
    let detail:unknown;
    try { detail=(await res.json()).detail; } catch {}
    const message=Array.isArray(detail)
      ? detail.map((item:unknown)=>typeof item==="object"&&item!==null&&"msg" in item?String(item.msg):"Invalid input").join("; ")
      : null;
    throw new Error(typeof detail==="string" ? detail : message || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}
export type Row = {dataset:Dataset; family:Family; variant:Variant; config:Record<string,unknown>;
  historical_holdout_accuracy:number; train_accuracy:number; balanced_accuracy:number; precision:number;
  recall:number; f1:number; confusion_matrix:number[][]; training_seconds:number; inference_seconds:number;
  inference_seconds_per_sample:number; complexity?:{depth:number; gates:Record<string,number>; quantum_weights:number; support_vectors:number|null}|null};
export type NoiseRow={dataset:Dataset;family:Family;variant:Variant;mode:string;seed:number;accuracy:number;ideal:number;
  balanced_accuracy:number|null;precision:number|null;recall:number|null;f1:number|null;
  confusion_matrix:number[][]|null;training_seconds:number|null;inference_seconds:number|null;
  inference_seconds_per_sample:number|null;
  diagnostics:Record<string,number>|null; probability_mae:number|null;feature_mae:number|null;mitigation:Record<string,number>};
export type Job={id:string;status:"queued"|"running"|"completed"|"cancelled"|"failed";request:Record<string,unknown>;
  created_at:number;started_at:number|null;finished_at:number|null;error:string|null;
  result: null|{metrics:Record<string,unknown>; config:Record<string,unknown>; elapsed_seconds:number; protocol:string;
    predictions:number[]; labels:number[]; simulated_circuits?:number; simulated_shots?:number}};
export type Overview={datasets:number;models:number;trials:number;accounting:Record<string,unknown>;
  scientific_tests:{status:string;passed?:number;verified_at?:string};historical:Row[];noise:NoiseRow[];recent:Job[]};
export const pct=(n:number|null|undefined)=>n==null?"Unavailable":(100*n).toFixed(1)+"%";
export const titleCase=(s:string)=>s.charAt(0).toUpperCase()+s.slice(1);
