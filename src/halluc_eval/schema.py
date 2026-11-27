import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Item:
    id: str
    dataset: str
    split: str
    question: str
    gold: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.id, str) or not isinstance(self.question, str):
            raise ValueError("Item ID and question must be strings")
        if not isinstance(self.gold, list) or not isinstance(self.meta, dict):
            raise ValueError("Item gold/meta must be a list and mapping")
        if self.dataset not in {"popqa", "truthfulqa", "bios"}:
            raise ValueError(f"Unknown dataset: {self.dataset}")
        if self.split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {self.split}")
        if (
            not self.id
            or not self.question.strip()
            or not all(isinstance(a, str) for a in self.gold)
        ):
            raise ValueError("Invalid item ID/question/gold")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class GenConfig:
    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float = 1.0
    seed: int = 595
    sample_index: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.max_new_tokens, int)
            or not isinstance(self.sample_index, int)
            or not isinstance(self.seed, int)
            or self.max_new_tokens <= 0
            or self.sample_index < 0
        ):
            raise ValueError("Invalid token limit or sample index")
        if not math.isfinite(self.temperature) or (self.do_sample and self.temperature <= 0):
            raise ValueError("Sampling requires positive temperature")


@dataclass
class Generation:
    output: str
    prompt: str
    confidence: float | None = None
    n_input_tokens: int = 0
    n_output_tokens: int = 0
    n_forward_passes: int = 0
    latency_s: float = 0.0
    peak_gpu_memory_bytes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if (
            not isinstance(self.output, str)
            or not isinstance(self.prompt, str)
            or not self.prompt.strip()
        ):
            raise ValueError("Output and exact prompt must be strings")
        if self.confidence is not None and not math.isfinite(self.confidence):
            raise ValueError("Confidence must be finite")
        for value in (
            self.n_input_tokens,
            self.n_output_tokens,
            self.n_forward_passes,
            self.latency_s,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid cost measurement")


@dataclass
class LikelihoodResult:
    prompt: str
    continuations: list[str]
    logliks: list[float]
    n_input_tokens: int = 0
    n_output_tokens: int = 0
    n_forward_passes: int = 0
    latency_s: float = 0.0
    peak_gpu_memory_bytes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if (
            not isinstance(self.prompt, str)
            or not self.prompt.strip()
            or not isinstance(self.continuations, list)
            or not all(isinstance(s, str) and s for s in self.continuations)
        ):
            raise ValueError("Likelihood prompt/continuations must be strings")
        if not self.continuations or len(self.continuations) != len(self.logliks):
            raise ValueError("Continuation/likelihood cardinality mismatch")
        if not all(math.isfinite(v) for v in self.logliks):
            raise ValueError("Nonfinite likelihood")
        for value in (
            self.n_input_tokens,
            self.n_output_tokens,
            self.n_forward_passes,
            self.latency_s,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid likelihood cost measurement")
