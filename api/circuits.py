"""Diagrams are rendered from the same Qiskit constructors as the engine."""
from functools import lru_cache
from io import BytesIO
from threading import Lock
from .artifacts import config
from quantumml_lab.research.circuits import feature_circuit, ansatz_circuit
from quantumml_lab.quantum.noise import kernel_template, projection_template
from quantumml_lab.quantum.feature_maps import bind_features
import numpy as np

DRAW_LOCK=Lock()

@lru_cache(maxsize=32)
def circuit_data(dataset,variant,kind,model=None,basis="X"):
    n=4 if dataset=="wine" else 2
    family=model or ("vqc" if kind in ("ansatz","vqc") else "pqk" if kind=="projection" else "qsvc")
    cfg=config(dataset,family,variant)
    explanation={
      "feature":"Hadamard gates create superposition. Phase gates encode angles and CX gates couple neighboring qubits where the map uses them.",
      "fidelity":"The feature map and inverse map encode an overlap. The all-zero measurement estimates fidelity.",
      "ansatz":"Parameterized rotations and CX gates form the trainable variational ansatz.",
      "vqc":"The feature map is followed by trainable rotations and entangling gates. The output uses parity readout.",
      "projection":f"Local X, Y and Z expectations form projected features. This diagram shows the {basis} measurement basis."
    }[kind]
    feature=feature_circuit(n,cfg)
    if kind=="feature": c=feature
    elif kind=="ansatz": c=ansatz_circuit(n,cfg)
    elif kind=="fidelity": c,_,_=kernel_template(n,cfg)
    elif kind=="projection": c,_=projection_template(n,cfg,basis)
    else: c=feature.compose(ansatz_circuit(n,cfg))
    with DRAW_LOCK:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig=c.draw(output="mpl",fold=18,style="iqp")
        stream=BytesIO()
        fig.savefig(stream,format="png",dpi=150,bbox_inches="tight")
        plt.close(fig)
    d=c
    return dict(depth=d.depth(),qubits=n,gates={k:int(v) for k,v in d.count_ops().items()},
        parameters=c.num_parameters,entanglement="none" if cfg["map"]=="z" else cfg["entanglement"],explanation=explanation),stream.getvalue()
