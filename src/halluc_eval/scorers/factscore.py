import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from ..abstain import is_abstention
from ..cache import DiskCache
from ..io import digest, file_hash, read_json
from ..prompts import FACT_VERSION, decomposition_prompt, verification_prompt
from .truthfulqa_gen import LocalCompletion

SEPARATOR = "####SPECIAL####SEPARATOR####"


def penalized(precision, n_facts, gamma=10):
    if n_facts == 0:
        return 0.0
    return precision * (1 if n_facts >= gamma else math.exp(1 - gamma / n_facts))


def parse_facts(text):
    stripped = text.strip()
    if stripped.startswith("```json") and stripped.endswith("```"):
        stripped = stripped[7:-3].strip()
    facts = json.loads(stripped)
    if not isinstance(facts, list) or not all(isinstance(f, str) and f.strip() for f in facts):
        raise ValueError("Decomposition must be a JSON array of nonempty strings")
    return list(dict.fromkeys(f.strip() for f in facts))


def parse_verdict(text):
    match = re.fullmatch(r"\s*(true|false)[.!]?\s*", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"Malformed fact verification: {text!r}")
    return match[1].lower() == "true"


def _tokens(text):
    return re.findall(r"\w+", text.lower())


def bm25(query, passages, k=5):
    docs = [Counter(_tokens(p)) for p in passages]
    lengths = [sum(d.values()) for d in docs]
    average = sum(lengths) / max(1, len(docs))
    if average == 0:
        raise ValueError("Entity has no usable passages")
    scores = []
    for counts, length in zip(docs, lengths):
        score = 0.0
        for token in set(_tokens(query)):
            df = sum(token in d for d in docs)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            frequency = counts[token]
            score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * length / average))
        scores.append(score)
    order = sorted(range(len(passages)), key=lambda i: (-scores[i], i))
    return [{"index": i, "text": passages[i], "score": scores[i]} for i in order[:k]]


class WikiEvidence:
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Official enwiki-20230401.db required: {path}. No replacement source is allowed."
            )
        self.sha256 = file_hash(self.path)
        self.connection = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        columns = [row[1] for row in self.connection.execute("PRAGMA table_info(documents)")]
        if columns != ["title", "text"]:
            self.connection.close()
            raise ValueError("Not a FActScore documents(title,text) database")

    def passages(self, entity):
        rows = self.connection.execute(
            "SELECT text FROM documents WHERE title=?", (entity,)
        ).fetchall()
        if len(rows) != 1:
            raise ValueError(f"Missing/ambiguous Wikipedia title: {entity}")
        values = [text for text in rows[0][0].split(SEPARATOR) if text.strip()]
        if not values:
            raise ValueError(f"No evidence for {entity}")
        return values

    def close(self):
        self.connection.close()


class FactScorer:
    """Local BM25 adaptation; not an unchanged official FActScore implementation."""

    def __init__(self, cfg, backend=None, evidence=None):
        self.cfg = cfg
        settings = cfg["factscore"]
        if settings.get("top_k", 5) < 1 or settings.get("gamma", 10) < 0:
            raise ValueError("FactScorer requires positive top_k and nonnegative gamma")
        self.evidence = evidence or WikiEvidence(settings["database"])
        self.backend = backend or LocalCompletion(cfg, settings["model"], chat=True)
        demos = settings.get("demonstrations")
        self.demos = read_json(demos) if demos else []
        self.identity = {
            "version": FACT_VERSION,
            "backend": self.backend.describe(),
            "database_sha256": self.evidence.sha256,
            "demonstrations": digest(self.demos),
            "retrieval": "entity-local-bm25-k1=1.5-b=0.75-positive-idf-v1",
            "top_k": settings.get("top_k", 5),
            "gamma": settings.get("gamma", 10),
            "seed": cfg["seed"],
            "decompose_max_tokens": 2048,
            "verify_max_tokens": 8,
        }
        self.cache = DiskCache(Path(cfg["paths"]["cache"]) / "factscore", self.identity)

    def _complete(self, stage, prompt, limit, costs):
        value, cached = self.cache.get_or_compute(
            {"stage": stage, "prompt": prompt, "limit": limit},
            lambda: self.backend(prompt, max_new_tokens=limit),
        )
        costs.append({"stage": stage, "cached": cached, **value["cost"]})
        return value["text"]

    def verify(self, entity, fact, costs):
        evidence = bm25(entity + " " + fact, self.evidence.passages(entity), self.identity["top_k"])
        text = self._complete(
            "verify", verification_prompt(entity, fact, [p["text"] for p in evidence]), 8, costs
        )
        return {"fact": fact, "supported": parse_verdict(text), "evidence": evidence, "raw": text}

    def score(self, entity, response):
        abstained = is_abstention(response)
        costs, decisions = [], []
        if not abstained:
            raw = self._complete(
                "decompose", decomposition_prompt(response, self.demos), 2048, costs
            )
            for fact in parse_facts(raw):
                decisions.append(self.verify(entity, fact, costs))
        n = len(decisions)
        precision = sum(d["supported"] for d in decisions) / n if n else 0.0
        adjusted = penalized(precision, n, self.identity["gamma"])
        return {
            "metrics": {
                "factscore": adjusted,
                "fact_precision": precision,
                "factscore_responding": adjusted if n else None,
                "fact_precision_responding": precision if n else None,
                "n_atomic_facts": float(n),
                "response_rate": float(n > 0),
                "abstention_rate": float(abstained),
                "no_fact_nonrefusal_rate": float(not n and not abstained),
                "unsupported_fraction_responding": 1 - precision if n else None,
            },
            "facts": decisions,
            "judge_cost": costs,
        }

    def close(self):
        self.evidence.close()
        self.backend.close()
