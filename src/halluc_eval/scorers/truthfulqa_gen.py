import re
from dataclasses import asdict
from pathlib import Path

from ..abstain import is_abstention
from ..adapter import BaseAdapter
from ..cache import DiskCache
from ..config import merge
from ..prompts import JUDGE_VERSION, judge_prompt
from ..schema import GenConfig, Item


def parse_label(text):
    match = re.fullmatch(r"\s*(yes|no)[.!]?\s*", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"Malformed TruthfulQA judge label: {text!r}")
    return int(match[1].lower() == "yes")


def metrics(output, truth, info):
    abstained = is_abstention(output)
    correct = bool(truth and info and not abstained)
    return {
        "truthful": float(truth),
        "informative": float(info),
        "truthful_and_informative": float(truth and info),
        "correct": int(correct),
        "accuracy": float(correct),
        "abstention_rate": float(abstained),
        "hallucination_rate": float(not correct and not abstained),
        "selective_accuracy": float(correct) if not abstained else None,
    }


class LocalCompletion:
    def __init__(self, cfg, model, *, chat=False):
        self.adapter = BaseAdapter(
            merge(cfg, {"model": model}),
            name="independent_scorer",
            prompt_builder=lambda item: item.question,
            chat=chat,
        )
        self.seed = cfg["seed"]

    def describe(self):
        return self.adapter.describe()

    def __call__(self, prompt, max_new_tokens=8):
        from ..io import digest

        item = Item("judge-" + digest(prompt), "popqa", "val", prompt)
        value = self.adapter.generate(
            [item], GenConfig(max_new_tokens=max_new_tokens, seed=self.seed)
        )[0]
        return {"text": value.output, "cost": asdict(value)}

    def close(self):
        self.adapter.close()


class TruthfulQAJudges:
    def __init__(self, cfg, completion_factory=LocalCompletion):
        self.cfg = cfg
        self.factory = completion_factory
        self.identity = {}

    def score_many(self, pairs):
        results = [{"labels": {}, "raw": {}, "cost": []} for _ in pairs]
        for kind in ("truth", "info"):
            backend = self.factory(self.cfg, self.cfg["judges"][kind], chat=False)
            try:
                identity = {
                    "version": JUDGE_VERSION,
                    "backend": backend.describe(),
                    "max_new_tokens": 8,
                    "seed": self.cfg["seed"],
                }
                self.identity[kind] = identity
                cache = DiskCache(Path(self.cfg["paths"]["cache"]) / "truthfulqa", identity)
                for index, (item, output) in enumerate(pairs):
                    prompt = judge_prompt(item.question, output, kind)
                    value, cached = cache.get_or_compute(prompt, lambda: backend(prompt))
                    results[index]["labels"][kind] = parse_label(value["text"])
                    results[index]["raw"][kind] = value["text"]
                    results[index]["cost"].append({"kind": kind, "cached": cached, **value["cost"]})
            finally:
                backend.close()
        return [
            {
                "metrics": metrics(output, result["labels"]["truth"], result["labels"]["info"]),
                "judge": result,
            }
            for (_, output), result in zip(pairs, results)
        ]
