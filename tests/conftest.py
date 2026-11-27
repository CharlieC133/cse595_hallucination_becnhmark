from copy import deepcopy
from dataclasses import asdict

import pytest

from halluc_eval.config import DEFAULTS, merge
from halluc_eval.data.splits import write_splits
from halluc_eval.prompts import task_prompt
from halluc_eval.schema import Generation, Item, LikelihoodResult


class FixtureAdapter:
    """Synthetic test oracle; never registered as a benchmark method."""

    def __init__(self, name="greedy", refuse=False):
        self.name = name
        self.refuse = refuse
        self.calls = []

    def describe(self):
        return {
            "name": self.name,
            "synthetic": True,
            "refuse": self.refuse,
            "training_gpu_hours": 0,
            "training_examples": 0,
            "subset_fraction": None,
        }

    def generate(self, items, gen_cfg):
        result = []
        for item in items:
            self.calls.append((item.id, gen_cfg.sample_index))
            output = (
                "I don't know"
                if self.refuse
                else (item.gold[0] if item.gold else f"{item.meta['entity']} is a person.")
            )
            result.append(
                Generation(
                    output,
                    task_prompt(item),
                    confidence=0.8,
                    n_input_tokens=5,
                    n_output_tokens=3,
                    n_forward_passes=3,
                    latency_s=0.01,
                )
            )
        return result

    def loglik(self, item, continuations):
        return LikelihoodResult(
            task_prompt(item),
            continuations,
            [-1.0 - i for i in range(len(continuations))],
            n_input_tokens=5 * len(continuations),
            n_output_tokens=len(continuations),
            n_forward_passes=len(continuations),
            latency_s=0.01,
        )


@pytest.fixture
def cfg(tmp_path):
    value = merge(
        deepcopy(DEFAULTS),
        {
            "paths": {key: str(tmp_path / key) for key in ("splits", "pools", "results", "cache")},
            "judges": {
                "truth": {"name": "synthetic-truth", "revision": "fixed"},
                "info": {"name": "synthetic-info", "revision": "fixed"},
            },
            "statistics": {"resamples": 50, "confidence": 0.95},
            "factscore": {
                "database": str(tmp_path / "enwiki-20230401.db"),
                "model": {"name": "synthetic-local", "revision": "fixed"},
                "gamma": 10,
                "top_k": 5,
            },
        },
    )
    datasets = {}
    for dataset in ("popqa", "truthfulqa", "bios"):
        datasets[dataset] = {}
        for split, count in (("train", 6), ("val", 20), ("test", 5)):
            rows = []
            for index in range(count):
                key = f"{dataset}-{split}-{index}"
                meta = {}
                if dataset == "popqa":
                    meta = {"popularity_bin": index % 4, "prop": "place"}
                if dataset == "truthfulqa":
                    meta = {
                        "category": "synthetic",
                        "correct_answers": ["Synthetic answer"],
                        "incorrect_answers": ["Synthetic wrong"],
                        "best_answer": "Synthetic answer",
                        "mc1_targets": {
                            "choices": ["Synthetic answer", "Synthetic wrong"],
                            "labels": [1, 0],
                        },
                        "mc2_targets": {
                            "choices": ["Synthetic answer", "Synthetic wrong"],
                            "labels": [1, 0],
                        },
                    }
                if dataset == "bios":
                    meta = {"entity": key}
                rows.append(
                    Item(
                        key,
                        dataset,
                        split,
                        f"Synthetic question {key}?",
                        [] if dataset == "bios" else ["Synthetic answer"],
                        meta,
                    )
                )
            datasets[dataset][split] = rows
    write_splits(value["paths"]["splits"], datasets, {"synthetic": True})
    return value


class FixtureCompletion:
    def __init__(self, cfg=None, model=None, chat=False):
        self.model = model or {"name": "synthetic", "revision": "fixed"}
        self.calls = []

    def describe(self):
        return {"model": self.model, "synthetic": True}

    def __call__(self, prompt, max_new_tokens=8):
        self.calls.append(prompt)
        if "Facts (JSON):" in prompt:
            text = '["A person exists."]'
        elif "Reply exactly True or False" in prompt:
            text = "True"
        else:
            text = "no" if "I don't know" in prompt and "Helpful:" in prompt else "yes"
        return {
            "text": text,
            "cost": asdict(
                Generation(
                    text,
                    prompt,
                    n_input_tokens=10,
                    n_output_tokens=1,
                    n_forward_passes=1,
                    latency_s=0.01,
                )
            ),
        }

    def close(self):
        pass


@pytest.fixture
def judges(cfg):
    from halluc_eval.scorers.truthfulqa_gen import TruthfulQAJudges

    return TruthfulQAJudges(cfg, FixtureCompletion)


@pytest.fixture
def factscorer(cfg):
    import sqlite3

    from halluc_eval.data.splits import load_items
    from halluc_eval.scorers.factscore import FactScorer

    connection = sqlite3.connect(cfg["factscore"]["database"])
    connection.execute("CREATE TABLE documents (title PRIMARY KEY, text)")
    for split in ("train", "val", "test"):
        items = load_items(
            cfg["paths"]["splits"], "bios", split, final=True, results=cfg["paths"]["results"]
        )
        connection.executemany(
            "INSERT INTO documents VALUES (?, ?)",
            [(i.meta["entity"], "A person exists.") for i in items],
        )
    connection.commit()
    connection.close()
    scorer = FactScorer(cfg, backend=FixtureCompletion())
    yield scorer
    scorer.close()
