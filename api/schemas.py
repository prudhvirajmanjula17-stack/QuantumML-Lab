from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Dataset = Literal["moons", "circles", "wine"]
Family = Literal["linear", "rbf", "qsvc", "vqc", "pqk"]
Variant = Literal["original", "optimized", "custom"]
Mode = Literal["exact", "shots", "gate", "readout", "combined"]

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class Overrides(StrictModel):
    C: float | None = Field(None, ge=0.01, le=100)
    gamma: float | None = Field(None, ge=0.01, le=100)
    bandwidth: float | None = Field(None, ge=0.1, le=2)
    feature_reps: int | None = Field(None, ge=1, le=3)
    entanglement: Literal["linear", "circular", "full"] | None = None
    map: Literal["zz", "z", "pauli"] | None = None
    ansatz_reps: int | None = Field(None, ge=1, le=3)
    optimizer: Literal["COBYLA", "SLSQP", "L-BFGS-B"] | None = None
    budget: int | None = Field(None, ge=10, le=300)

class NoiseOptions(StrictModel):
    mode: Literal["shots", "gate", "readout", "combined"] = "combined"
    cx: float = Field(.015, ge=0, le=.2)
    readout: float = Field(.03, ge=0, le=.2)
    shots: int = Field(2048, ge=128, le=4096)
    size: Literal["demo", "full"] = "demo"
    confirmed: bool = False

class ExperimentRequest(StrictModel):
    dataset: Dataset
    model: Family
    variant: Variant = "original"
    seed: int = Field(42, ge=0, le=2147483647)
    overrides: Overrides = Field(default_factory=Overrides)
    noise: NoiseOptions | None = None

    @model_validator(mode="after")
    def applicable(self):
        allowed = {
            "linear": {"C"}, "rbf": {"C", "gamma"},
            "qsvc": {"C", "bandwidth", "feature_reps", "entanglement", "map"},
            "pqk": {"C", "gamma", "bandwidth", "feature_reps", "entanglement", "map"},
            "vqc": {"bandwidth", "feature_reps", "entanglement", "map", "ansatz_reps", "optimizer", "budget"},
        }[self.model]
        values = self.overrides.model_dump(exclude_none=True)
        if values and self.variant != "custom":
            raise ValueError("Overrides require the custom configuration")
        if set(values) - allowed:
            raise ValueError("Parameters do not apply to the selected model")
        if self.noise and self.model in ("linear", "rbf"):
            raise ValueError("Noise simulation applies only to quantum models")
        return self

class Overview(StrictModel):
    datasets: int
    models: int
    trials: int
    accounting: dict
    scientific_tests: dict
    historical: list[dict]
    noise: list[dict]
    recent: list["Job"]

class MatrixResponse(StrictModel):
    matrix: list[list[float]]
    labels: list[int]
    eigenvalues: list[float]
    diagnostics: dict
    source: str

class CircuitResponse(StrictModel):
    depth: int
    qubits: int
    gates: dict[str, int]
    parameters: int
    entanglement: str
    explanation: str
    image_url: str

class HistoricalRow(BaseModel):
    model_config=ConfigDict(extra="allow")
    dataset: Dataset
    family: Family
    variant: Literal["original","optimized"]
    config: dict
    historical_holdout_accuracy: float
    train_accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    training_seconds: float
    inference_seconds: float
    inference_seconds_per_sample: float
    complexity: dict | None = None

class NoiseRow(BaseModel):
    dataset: Dataset
    family: Family
    variant: Literal["original","optimized"]
    mode: Literal["shots","gate","readout","combined"]
    seed: int
    accuracy: float
    ideal: float
    balanced_accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    confusion_matrix: list[list[int]] | None
    training_seconds: float | None
    inference_seconds: float | None
    inference_seconds_per_sample: float | None
    diagnostics: dict | None
    probability_mae: float | None
    feature_mae: float | None
    mitigation: dict[str,float]

class EstimateResponse(StrictModel):
    train_samples: int
    test_samples: int
    simulated_circuits: int
    simulated_shots: int
    confirmation_required: bool
    note: str

class ArtifactInfo(StrictModel):
    id: str
    name: str

class DatasetInfo(BaseModel):
    model_config=ConfigDict(extra="allow")
    dataset: Dataset
    seed: int
    raw_shape: list[int]
    train_shape: list[int]
    test_shape: list[int]
    feature_range: list[float]

class ModelInfo(StrictModel):
    id: Family
    description: str
    original: dict

class OptimizationInfo(StrictModel):
    nested: list[dict]
    fresh: list[dict]
    selected: dict
    trials: dict

class TrialInfo(StrictModel):
    context: str
    config: dict
    seed: int
    stage: str
    index: int
    scores: dict
    seconds: float

class BoundaryInfo(BaseModel):
    model_config=ConfigDict(extra="allow")
    X: list[list[float]]
    T: list[list[float]]
    y: list[int]
    yt: list[int]
    predictions: list[int]

class CustomSelection(StrictModel):
    dataset_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    target: str = Field(min_length=1, max_length=120)
    features: list[str] = Field(min_length=2, max_length=32)
    qubits: Literal[2, 4] = 2
    test_fraction: Literal[0.2, 0.25, 0.3] = 0.25
    seed: int = Field(42, ge=0, le=2147483647)

    @model_validator(mode="after")
    def columns(self):
        if len(set(self.features)) != len(self.features) or self.target in self.features:
            raise ValueError("Features must be distinct and exclude the target")
        if len(self.features) < self.qubits:
            raise ValueError("Select at least as many features as qubits")
        return self

class CustomExperimentRequest(CustomSelection):
    kind: Literal["custom_dataset"] = "custom_dataset"
    models: list[Family] = Field(min_length=1, max_length=5)
    confirm_quantum: bool = False

    @model_validator(mode="after")
    def distinct_models(self):
        if len(set(self.models)) != len(self.models):
            raise ValueError("Select each model only once")
        return self

class Job(StrictModel):
    id: str
    status: Literal["queued", "running", "completed", "cancelled", "failed"]
    request: ExperimentRequest | CustomExperimentRequest
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    result: dict | None = None


Overview.model_rebuild()
