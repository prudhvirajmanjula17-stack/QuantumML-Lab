"""Local-only FastAPI adapter. Start with uvicorn api.main:app."""
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Literal
import json
import platform
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from . import artifacts as a
from .schemas import (Dataset, Family, Variant, Mode, ExperimentRequest, Job, Overview,
                      MatrixResponse, CircuitResponse, HistoricalRow, NoiseRow, EstimateResponse, ArtifactInfo,
                      DatasetInfo, ModelInfo, OptimizationInfo, TrialInfo, BoundaryInfo)
from .jobs import JobManager, estimate
from .circuits import circuit_data
from quantumml_lab.data.data_loader import DATASET_PARAMETERS

@asynccontextmanager
async def lifespan(app):
    app.state.jobs=JobManager()
    yield
    app.state.jobs.close()

app=FastAPI(title="QuantumML Lab",version="1.0.0",lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:3000","http://127.0.0.1:3000"],
                   allow_methods=["GET","POST"],allow_headers=["Content-Type"],allow_credentials=False)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
LOCAL_ORIGINS = {"http://localhost:3000", "http://127.0.0.1:3000",
                 "http://localhost:8000", "http://127.0.0.1:8000"}

@app.middleware("http")
async def local_write_origin(request: Request, call_next):
    # Reject browser cross-origin writes even when they are simple form requests.
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origin and origin not in LOCAL_ORIGINS:
        return Response("Untrusted origin", status_code=403)
    return await call_next(request)


@app.exception_handler(FileNotFoundError)
async def missing(request,exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=404,content={"detail":"Requested research artifact is unavailable"})

@app.get("/health")
def health():
    return {"status":"ok","service":"QuantumML Lab","python":platform.python_version()}

@app.get("/overview",response_model=Overview)
def overview(request:Request):
    rows=a.overview_rows()
    verification=a.ROOT/"api/verification.json"
    tests=json.loads(verification.read_text()) if verification.exists() else {"status":"unavailable"}
    return dict(datasets=len(a.DATASETS),models=len(a.FAMILIES),
        trials=a.read_json(a.P6/"search_summary.json")["trials"],accounting=a.accounting(),
        scientific_tests=tests,historical=rows,noise=a.noise_summary(),recent=request.app.state.jobs.history()[:5])

@app.get("/datasets",response_model=list[DatasetInfo])
def datasets():
    return [a.read_json(a.P2/f"datasets/{name}/metadata.json") for name in a.DATASETS]

@app.get("/models",response_model=list[ModelInfo])
def models():
    descriptions={"linear":"Linear SVC on processed features","rbf":"RBF SVC on processed features",
        "qsvc":"SVM using statevector fidelity","vqc":"Variational circuit with trainable rotations",
        "pqk":"RBF SVM on local Pauli expectations"}
    return [{"id":f,"description":descriptions[f],"original":a.config("moons",f,"original")}
            for f in a.FAMILIES]

@app.get("/benchmarks",response_model=list[HistoricalRow])
def benchmarks(dataset:Dataset|None=None,model:Family|None=None,
               variant:Literal["original","optimized"]|None=None):
    return [r for r in a.overview_rows() if (not dataset or r["dataset"]==dataset)
            and (not model or r["family"]==model) and (not variant or r["variant"]==variant)]

@app.get("/optimization",response_model=OptimizationInfo)
def optimization(dataset:Dataset|None=None,model:Family|None=None):
    data=a.optimization()
    def match(r):
        return (not dataset or r["dataset"]==dataset) and (not model or r["family"].removesuffix("-baseline")==model)
    return {"nested":[r for r in data["nested"] if match(r)],
        "fresh":[r for r in data["fresh"] if match(r)],
        "selected":{d:{f:v for f,v in fs.items() if not model or f==model}
                    for d,fs in data["selected"].items() if not dataset or d==dataset},
        "trials":data["trials"]}

@app.get("/optimization/trials",response_model=list[TrialInfo])
def trials(dataset:Dataset,model:Family):
    return a.trial_rows(dataset,model)

@app.get("/optimization/convergence")
def convergence(dataset:Dataset,variant:Literal["original","optimized"]="optimized"):
    info=a.read_json(a.P6/f"evaluation/{dataset}_vqc_{variant}_info.json")
    return {"optimizer":info.get("optimizer"),"note":"Final fit objective history; original historical weights may be reused."}

@app.get("/optimization/alignment")
def alignment(dataset:Dataset):
    return [dict(model=f,variant=v,**{k:a.read_json(a.P6/f"evaluation/{dataset}_{f}_{v}_info.json").get(k)
            for k in ("kta","effective_rank")})
            for f in ("qsvc","pqk") for v in ("original","optimized")]

@app.get("/noise",response_model=list[NoiseRow])
def noise(dataset:Dataset|None=None,model:Family|None=None):
    return [r for r in a.noise_summary() if (not dataset or r["dataset"]==dataset)
            and (not model or r["family"]==model)]

@app.get("/noise/sweeps")
def sweeps():
    rows=a.read_json(a.P7/"optional/results.json")
    out=[{k:r[k] for k in ("level","family","variant","noise","metrics")} for r in rows]
    reference=next(r for r in a.read_json(a.P7/"configuration.json")["noise"] if r["mode"]=="combined")
    out.extend(dict(level="handbook",family=r["family"],variant=r["variant"],noise=reference,metrics=r["metrics"])
               for r in a.noise_rows() if r["dataset"]=="moons" and r["mode"]=="combined" and r["seed"]==reference["seed"])
    return out

@app.get("/noise/settings")
def noise_settings():
    cfg=a.read_json(a.P7/"configuration.json")["noise"]
    return next(r for r in cfg if r["mode"]=="combined")

@app.get("/kernels",response_model=MatrixResponse)
def kernels(dataset:Dataset,variant:Literal["original","optimized"]="optimized",
            kind:Literal["rbf","fidelity","projected","raw","normalized","psd"]="fidelity",
            mode:Literal["shots","gate","readout","combined"]="combined",seed:int=42,
            sorted_view:bool=True):
    if seed not in (42,7,19): raise HTTPException(422,"No saved seed is available")
    return a.matrix_data(dataset,variant,kind,seed,mode,sorted_view)

CircuitKind=Literal["feature","fidelity","ansatz","vqc","projection"]

@app.get("/circuits",response_model=CircuitResponse)
def circuits(dataset:Dataset,variant:Literal["original","optimized"]="original",kind:CircuitKind="feature",
             model:Literal["qsvc","vqc","pqk"]|None=None,basis:Literal["X","Y","Z"]="X"):
    if kind!="feature" and model is not None:
        raise HTTPException(422,"Model selection applies to feature maps")
    info,_=circuit_data(dataset,variant,kind,model,basis)
    return {**info,"image_url":f"/circuits/image?dataset={dataset}&variant={variant}&kind={kind}&basis={basis}"+(f"&model={model}" if model else "")}

@app.get("/circuits/image")
def circuit_image(dataset:Dataset,variant:Literal["original","optimized"]="original",kind:CircuitKind="feature",
                  model:Literal["qsvc","vqc","pqk"]|None=None,download:bool=False,basis:Literal["X","Y","Z"]="X"):
    if kind!="feature" and model is not None:
        raise HTTPException(422,"Model selection applies to feature maps")
    _,png=circuit_data(dataset,variant,kind,model,basis)
    headers={"Cache-Control":"public, max-age=3600"}
    if download: headers["Content-Disposition"]='attachment; filename="quantum-circuit.png"'
    return Response(png,media_type="image/png",headers=headers)

@app.get("/boundaries",response_model=BoundaryInfo)
def boundaries(dataset:Dataset,model:Family,variant:Literal["original","optimized"]="optimized"):
    return a.boundary(dataset,model,variant)

@app.post("/experiments/estimate",response_model=EstimateResponse)
def workload(req:ExperimentRequest):
    return estimate(req)

@app.post("/experiments",response_model=Job,status_code=202)
def submit(req:ExperimentRequest,request:Request):
    if req.noise and req.noise.size=="full" and not req.noise.confirmed:
        raise HTTPException(422,"Full simulation requires explicit workload confirmation")
    try: return request.app.state.jobs.submit(req)
    except RuntimeError as exc: raise HTTPException(409,str(exc))

@app.get("/experiments",response_model=list[Job])
def history(request:Request):
    return request.app.state.jobs.history()

@app.get("/experiments/{ident}",response_model=Job)
def status(ident:str,request:Request):
    try: return request.app.state.jobs.get(ident)
    except KeyError: raise HTTPException(404,"Unknown experiment")

@app.post("/experiments/{ident}/cancel",response_model=Job)
def cancel(ident:str,request:Request):
    try: return request.app.state.jobs.cancel(ident)
    except KeyError: raise HTTPException(404,"Unknown experiment")

@app.get("/experiments/{ident}/download")
def job_download(ident:str,request:Request):
    try: j=request.app.state.jobs.get(ident)
    except KeyError: raise HTTPException(404,"Unknown experiment")
    if j.status!="completed": raise HTTPException(409,"Result is not available")
    path=request.app.state.jobs.root/j.id/"result.json"
    return FileResponse(path,media_type="application/json",filename=f"experiment-{j.id}.json")

@app.get("/artifacts",response_model=list[ArtifactInfo])
def artifacts():
    return [{"id":key,"name":path.name} for key,path in a.download_registry().items()]

@app.get("/artifacts/{key}")
def download(key:str):
    path=a.download_registry().get(key)
    if path is None: raise HTTPException(404,"Unknown artifact")
    return FileResponse(path,filename=path.name)

# CSV bytes are accepted directly, avoiding multipart parsers and user-supplied paths.
from .schemas import CustomSelection, CustomExperimentRequest
from . import custom_data
from .custom_engine import validate_workload

@app.get("/custom/datasets")
def custom_datasets():
    return custom_data.list_datasets()

@app.post("/custom/datasets", status_code=201)
async def upload_custom(request: Request, name: str = Query("dataset.csv", max_length=120)):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "text/csv":
        raise HTTPException(415, "Upload a text/csv file")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > custom_data.MAX_BYTES:
            raise HTTPException(413, "CSV exceeds the 1 MiB limit")
        raw.extend(chunk)
    try:
        return custom_data.store_dataset(bytes(raw), name)
    except ValueError as exc:
        raise HTTPException(422, str(exc))

@app.get("/custom/datasets/{ident}")
def custom_dataset(ident: str):
    try:
        return custom_data.metadata(ident)
    except FileNotFoundError:
        raise HTTPException(404, "Unknown dataset")

@app.post("/custom/validate")
def validate_custom(req: CustomSelection):
    try:
        *_, details = custom_data.prepare(req)
        return details
    except FileNotFoundError:
        raise HTTPException(404, "Unknown dataset")
    except ValueError as exc:
        raise HTTPException(422, str(exc))

@app.post("/custom/experiments", response_model=Job, status_code=202)
def submit_custom(req: CustomExperimentRequest, request: Request):
    try:
        validate_workload(req)
        return request.app.state.jobs.submit(req)
    except FileNotFoundError:
        raise HTTPException(404, "Unknown dataset")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))

@app.get("/experiments/{ident}/visuals")
def custom_visuals(ident: str, request: Request):
    try:
        job = request.app.state.jobs.get(ident)
    except KeyError:
        raise HTTPException(404, "Unknown experiment")
    if job.status != "completed" or not isinstance(job.request, CustomExperimentRequest):
        raise HTTPException(409, "Custom visualization is unavailable")
    path = request.app.state.jobs.root / job.id / "visuals.json"
    if not path.exists():
        raise HTTPException(404, "Visualization is unavailable")
    return json.loads(path.read_text())
