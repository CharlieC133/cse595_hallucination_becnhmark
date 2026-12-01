# methods/rag_bm25.py
#
# rag adapter for halluc_eval. retrieves bm25 passages and prepends
# them to each question before passing to BaseAdapter.
#
# artifact name: rag_bm25_k3

import json
import os
import sys
import time
from pathlib import Path

import bm25s

from halluc_eval.adapter import BaseAdapter
from halluc_eval.prompts import task_prompt

# --------------------------------------------------
# paths
# --------------------------------------------------

INDEX_DIR = Path(os.environ.get(
    "RAG_INDEX_DIR",
    Path(__file__).resolve().parents[1].parent /
    "llm-hallucination-mitigation/data/corpus/bm25_index"
))
META_PATH = Path(os.environ.get(
    "RAG_META_PATH",
    INDEX_DIR / "passages_meta.jsonl"
))

K = 3
MAX_EVIDENCE_WORDS = 600


# --------------------------------------------------
# retriever
# --------------------------------------------------

class _BM25Retriever:
    def __init__(self):
        if not INDEX_DIR.exists():
            raise FileNotFoundError(
                f"bm25 index not found at {INDEX_DIR}. "
                "set RAG_INDEX_DIR to the correct path."
            )
        self.retriever = bm25s.BM25.load(str(INDEX_DIR), load_corpus=True)
        self.meta = []
        with META_PATH.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.meta.append(json.loads(line))

    def retrieve(self, query: str, k: int = K):
        tokens = bm25s.tokenize([query], stopwords="en")
        k_cand = min(k * 20, len(self.meta))
        results, scores = self.retriever.retrieve(tokens, k=k_cand)

        seen: dict[str, dict] = {}
        for doc, score in zip(results[0], scores[0]):
            corpus_idx = int(doc["id"])
            m = self.meta[corpus_idx]
            title = m["wiki_title"]
            if title not in seen or score > seen[title]["score"]:
                seen[title] = {**m, "score": float(score)}

        ranked = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        elapsed = time.perf_counter()
        return ranked[:k], elapsed


# --------------------------------------------------
# adapter
# --------------------------------------------------

class RAGAdapter(BaseAdapter):

    def __init__(self, cfg, retriever: _BM25Retriever):
        super().__init__(cfg, name="rag_bm25_k3", prompt_builder=task_prompt)
        self.retriever = retriever

    def _build_context(self, item: dict) -> str:
        # charlie's format has no subj — use question text as query
        query = item.get("question", "")
        passages, _ = self.retriever.retrieve(query, k=K)
        if not passages:
            return ""
        lines, total_words = [], 0
        for p in passages:
            text = f"[{p['wiki_title']}] {p['text']}"
            words = len(text.split())
            if total_words + words > MAX_EVIDENCE_WORDS:
                break
            lines.append(text)
            total_words += words
        return "\n\n".join(lines)

    def _augment(self, item: dict) -> dict:
        context = self._build_context(item)
        if not context:
            return item
        augmented = dict(item)
        augmented["question"] = (
            "Use the following information to answer the question.\n\n"
            f"{context}\n\n"
            f"Question: {item['question']}"
        )
        return augmented

    def generate(self, items, gen_cfg):
        return super().generate([self._augment(i) for i in items], gen_cfg)

    def loglik(self, item, continuations):
        return super().loglik(self._augment(item), continuations)

    def describe(self):
        info = super().describe()
        info.update(
            method="rag_bm25",
            method_family="rag",
            retriever="bm25s",
            k=K,
            index_dir=str(INDEX_DIR),
            query_field="question (full text)",
            max_evidence_words=MAX_EVIDENCE_WORDS,
            corpus_source="wikipedia mediawiki api; popqa long-tail subjects",
            corpus_limitation=(
                "corpus built from long-tail popqa subjects only (s_pop <= 775). "
                "popular entities are not covered. "
                "retrieval success rate is artificially high within covered subjects."
            ),
            training_pool_hash=None,
            subset_fraction=None,
            training_examples=None,
            training_gpu_hours=None,
        )
        return info


def build_adapter(cfg):
    return RAGAdapter(cfg, _BM25Retriever())