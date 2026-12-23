"""Seeded Aer noise simulation and training-only kernel repair."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import sqlite3
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from quantumml_lab.research.circuits import feature_circuit, ansatz_circuit


@dataclass(frozen=True)
class NoiseConfig:
    mode: str = "combined"
    cx: float = .015
    readout: float = .03
    shots: int = 2048
    seed: int = 42
    transpiler_seed: int = 42

    def __post_init__(self):
        if self.mode not in ("shots", "gate", "readout", "combined"):
            raise ValueError("Unknown simulation mode")
        if not 0 <= self.cx <= 1 or not 0 <= self.readout <= 1 or self.shots < 1:
            raise ValueError("Invalid noise parameters")


def noise_model(cfg):
    model = NoiseModel()
    if cfg.mode in ("gate", "combined") and cfg.cx:
        model.add_all_qubit_quantum_error(depolarizing_error(cfg.cx, 2), ["cx"])
    if cfg.mode in ("readout", "combined") and cfg.readout:
        p = cfg.readout
        model.add_all_qubit_readout_error(ReadoutError([[1-p,p],[p,1-p]]))
    return model


BASIS = ["h", "p", "cx", "ry", "rz", "rx", "x", "sdg"]


def compiled(circuit, seed=42):
    c = transpile(circuit, basis_gates=BASIS, optimization_level=0, seed_transpiler=seed)
    return c


def renamed(circuit, prefix):
    p = ParameterVector(prefix, circuit.num_parameters)
    return circuit.assign_parameters(dict(zip(circuit.parameters,p))), tuple(p)


def kernel_template(n, cfg, transpiler_seed=42):
    feature = feature_circuit(n,cfg)
    a, pa = renamed(feature,"a")
    b, pb = renamed(feature,"b")
    c = a.compose(b.inverse())
    c.measure_all()
    return compiled(c,transpiler_seed), pa, pb


def projection_template(n, cfg, basis, transpiler_seed=42):
    feature, params = renamed(feature_circuit(n,cfg),"a")
    c = feature.copy()
    if basis == "X":
        c.h(range(n))
    elif basis == "Y":
        c.sdg(range(n))
        c.h(range(n))
    elif basis != "Z":
        raise ValueError(basis)
    c.measure_all()
    return compiled(c,transpiler_seed), params


def vqc_template(n, cfg, weights, transpiler_seed=42):
    feature, params = renamed(feature_circuit(n,cfg),"a")
    ansatz = ansatz_circuit(n,cfg)
    ansatz = ansatz.assign_parameters(dict(zip(ansatz.parameters,weights)))
    c = feature.compose(ansatz)
    c.measure_all()
    return compiled(c,transpiler_seed), params


def count_probabilities(counts, n):
    a = np.zeros(2**n)
    for bits, count in counts.items():
        a[int(bits.replace(" ",""),2)] += count
    return a/a.sum()


def normalize_kernel(K, left_diag, right_diag, tol=1e-12):
    left_diag, right_diag = np.asarray(left_diag), np.asarray(right_diag)
    if np.any(left_diag <= tol) or np.any(right_diag <= tol):
        raise ValueError("Measured self-overlap too small for diagonal normalization")
    return np.asarray(K)/np.sqrt(left_diag[:,None]*right_diag[None,:])


def psd_repair(train, cross, tol=1e-10):
    """Clip training eigenvalues and project cross rows onto the retained eigenspace."""
    sym = (train+train.T)/2
    vals, vecs = np.linalg.eigh(sym)
    keep = vals > tol
    U = vecs[:,keep]
    repaired = (U * vals[keep]) @ U.T
    return repaired, (cross @ U) @ U.T


def mitigation_variants(raw, cross, test_diag):
    sym = (raw+raw.T)/2
    normalized = normalize_kernel(sym, np.diag(raw), np.diag(raw))
    cross_norm = normalize_kernel(cross, test_diag, np.diag(raw))
    repaired, cross_repaired = psd_repair(normalized, cross_norm)
    return {"raw":(raw,cross), "symmetric":(sym,cross),
            "normalized":(normalized,cross_norm), "psd":(repaired,cross_repaired)}


class AerBatches:
    """Transactional count cache. A batch identity includes every execution input."""
    def __init__(self, cfg, db=None, batch_size=256):
        self.cfg, self.db, self.batch_size = cfg, db, batch_size
        self.backend = AerSimulator(method="density_matrix", noise_model=noise_model(cfg),
                                    max_parallel_threads=1, max_parallel_experiments=1)
        self.executed = self.cached = 0
        self.seconds = 0.
        self.reused_seconds = 0.
        self.gate_metadata = {}
        if db is not None:
            db.execute("CREATE TABLE IF NOT EXISTS batches (key TEXT PRIMARY KEY, counts TEXT, seconds REAL, circuits INTEGER, shots INTEGER)")
            db.commit()

    def run(self, circuit, bindings, values, scope):
        """values has shape (circuits, parameters), in bindings order."""
        values = np.asarray(values,dtype=float)
        if values.ndim != 2 or values.shape[1] != len(bindings):
            raise ValueError("Invalid parameter binding dimensions")
        # Canonical instruction representation avoids random Qiskit parameter UUIDs.
        instructions = [(item.operation.name,
            [circuit.find_bit(q).index for q in item.qubits],
            [circuit.find_bit(c).index for c in item.clbits],
            [str(p) for p in item.operation.params]) for item in circuit.data]
        circuit_hash = sha256(json.dumps(dict(instructions=instructions,
            qubits=circuit.num_qubits, clbits=circuit.num_clbits,
            phase=str(circuit.global_phase)), sort_keys=True).encode()).hexdigest()
        self.gate_metadata[circuit_hash] = dict(depth=circuit.depth(), gates=dict(circuit.count_ops()),
                                                qubits=circuit.num_qubits)
        result = []
        for offset in range(0,len(values),self.batch_size):
            block = np.ascontiguousarray(values[offset:offset+self.batch_size])
            h = sha256()
            h.update(json.dumps(dict(config=asdict(self.cfg),scope=scope,circuit=circuit_hash,
                parameters=[str(p) for p in bindings],offset=offset),sort_keys=True).encode())
            h.update(block.tobytes())
            key = h.hexdigest()
            row = self.db.execute("SELECT counts, seconds FROM batches WHERE key=?",(key,)).fetchone() if self.db else None
            if row:
                counts = json.loads(row[0])
                self.cached += len(block)
                self.reused_seconds += row[1]
            else:
                start = perf_counter()
                binds = {p:block[:,i].tolist() for i,p in enumerate(bindings)}
                job = self.backend.run(circuit,parameter_binds=[binds],shots=self.cfg.shots,
                    seed_simulator=int(key[:8],16), runtime_parameter_bind_enable=True)
                output = job.result()
                if not output.success:
                    raise RuntimeError(str(output.status))
                counts = output.get_counts()
                if isinstance(counts,dict): counts = [counts]
                elapsed = perf_counter()-start
                self.executed += len(block)
                self.seconds += elapsed
                if self.db:
                    with self.db:
                        self.db.execute("INSERT OR REPLACE INTO batches VALUES (?,?,?,?,?)",
                            (key,json.dumps(counts),elapsed,len(block),len(block)*self.cfg.shots))
            result.extend(count_probabilities(c,circuit.num_qubits) for c in counts)
        return np.asarray(result)
