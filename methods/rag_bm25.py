# methods/rag_bm25.py
#
# rag method adapter for halluc_eval.
#
# retrieves bm25 passages from the popqa wikipedia corpus and prepends
# them to each question before generation and likelihood calculation.
# for popqa, queries using the subject entity (subj field).
# for truthfulqa, queries using the full question text.
#
# artifact name: rag_bm25_k3
#
# usage (smoke, 20-item limit):
#   python -m halluc_eval --config configs/great_lakes_smoke.yaml evaluate \
#       --adapter methods/rag_bm25.py --dataset popqa --split val --limit 20
#
# usage (full validation):
#   python -m halluc_eval --config configs/great_lakes.yaml evaluate \
#       --adapter methods/rag_bm25.py --dataset popqa --split val
#
# required environment variable (set before running):
#   RAG_INDEX_DIR  path to the bm25_index directory
#   RAG_META_PATH  path to passages_meta.jsonl (optional, defaults to index_dir/passages_meta.jsonl)
#
# the corpus was built from wikipedia articles for popqa train+val subjects.
# it uses gold s_wiki_title metadata, so retrieval success is artificially
# high. this limitation is declared in describe().

import json
import os
import time
from pathlib import Path

import bm25s

from halluc_eval.adapter import BaseAdapter
from halluc_eval.prompts import task_prompt

# --------------------------------------------------
# configuration
# --------------------------------------------------

# set RAG_INDEX_DIR in your slurm job script or shell before running
_DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[1] / \
    "llm-hallucination-mitigation/data/corpus/bm25_index"

INDEX_DIR = Path(os.environ.get("RAG_INDEX_DIR", _DEFAULT_INDEX_DIR))
META_PATH = Path(os.environ.get("RAG_META_PATH", INDEX_DIR / "passages_meta.jsonl"))

K = 3                   # passages to retrieve
MAX_EVIDENCE_WORDS = 600  # ~800 tokens; conservative budget for context window


# --------------------------------------------------
# bm25 retriever
# --------------------------------------------------

class _BM25Retriever:
    """
    loads the bm25 index and passage metadata.
    retrieve() returns up to k passages, max-pooled by wiki_title.
    """

    def __init__(self):
        if not INDEX_DIR.exists():
            raise FileNotFoundError(
                f"bm25 index not found at {INDEX_DIR}. "
                "set RAG_INDEX_DIR to the correct path."
            )
        self.retriever = bm25s.BM25.load(str(INDEX_DIR), load_corpus=True)
        self.meta: list[dict] = []
        with META_PATH.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.meta.append(json.loads(line))
        self.corpus_size = len(self.meta)

    def retrieve(self, query: str, k: int = K) -> tuple[list[dict], float]:
        """
        returns (passages, retrieval_seconds).
        passages are sorted by score descending, max one per wiki_title.
        """
        t0 = time.perf_counter()
        tokens = bm25s.tokenize([query], stopwords="en")
        k_cand = min(k * 20, self.corpus_size)
        results, scores = self.retriever.retrieve(tokens, k=k_cand)

        # max-pool: keep highest-scoring passage per wiki_title
        seen: dict[str, dict] = {}
        for doc, score in zip(results[0], scores[0]):
            corpus_idx = int(doc["id"])
            m = self.meta[corpus_idx]
            title = m["wiki_title"]
            if title not in seen or score > seen[title]["score"]:
                seen[title] = {**m, "score": float(score)}

        ranked = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        elapsed = time.perf_counter() - t0
        return ranked[:k], elapsed


# --------------------------------------------------
# adapter
# --------------------------------------------------

class RAGAdapter(BaseAdapter):
    """
    rag adapter: retrieves bm25 evidence and injects it into the prompt.
    generation and likelihood scoring are delegated to BaseAdapter.
    retrieval cost is recorded in result.extra["retrieval_cost"].
    """

    def __init__(self, cfg, retriever: _BM25Retriever):
        super().__init__(cfg, name="rag_bm25_k3", prompt_builder=task_prompt)
        self.retriever = retriever

    # ---- context helpers ------------------------------------------------

    def _build_context(self, item: dict) -> tuple[str, float]:
        """
        retrieve passages for one item.
        uses subj for popqa (entity name), question text for truthfulqa.
        returns (context_string, retrieval_seconds).
        """
        query = item.get("subj") or item.get("question", "")
        passages, elapsed = self.retriever.retrieve(query, k=K)
        if not passages:
            return "", elapsed

        lines, total_words = [], 0
        for p in passages:
            text = f"[{p['wiki_title']}] {p['text']}"
            words = len(text.split())
            if total_words + words > MAX_EVIDENCE_WORDS:
                break
            lines.append(text)
            total_words += words

        return "\n\n".join(lines), elapsed

    def _augment(self, item: dict) -> tuple[dict, float]:
        """
        return (augmented_item, retrieval_seconds).
        augmented_item has evidence prepended to the question.
        """
        context, elapsed = self._build_context(item)
        if not context:
            return item, elapsed
        augmented = dict(item)
        augmented["question"] = (
            "Use the following information to answer the question.\n\n"
            f"{context}\n\n"
            f"Question: {item['question']}"
        )
        return augmented, elapsed

    # ---- required interface ---------------------------------------------

    def generate(self, items, gen_cfg):
        augmented_items = []
        total_retrieval_s = 0.0
        for item in items:
            aug, elapsed = self._augment(item)
            augmented_items.append(aug)
            total_retrieval_s += elapsed

        results = super().generate(augmented_items, gen_cfg)

        # attach per-item retrieval cost (approximate: total / n items)
        per_item_s = total_retrieval_s / max(len(items), 1)
        for r in results:
            if not hasattr(r, "extra") or r.extra is None:
                r.extra = {}
            r.extra["retrieval_cost"] = {
                "retrieval_seconds": round(per_item_s, 4),
                "k": K,
            }
        return results

    def loglik(self, item, continuations):
        augmented, _ = self._augment(item)
        return super().loglik(augmented, continuations)

    def describe(self) -> dict:
        info = super().describe()
        info.update(
            method="rag_bm25",
            method_family="rag",
            retriever="bm25s",
            k=K,
            index_dir=str(INDEX_DIR),
            query_field="subj (popqa) or question (truthfulqa)",
            max_evidence_words=MAX_EVIDENCE_WORDS,
            corpus_source="wikipedia mediawiki api; popqa train+val subjects",
            corpus_limitation=(
                "corpus indexed using gold s_wiki_title metadata; "
                "retrieval success rate is artificially high. "
                "declared limitation, not a bug."
            ),
            # no training
            training_pool_hash=None,
            subset_fraction=None,
            training_examples=None,
            training_gpu_hours=None,
        )
        return info


# --------------------------------------------------
# entry point
# --------------------------------------------------

def build_adapter(cfg):
    retriever = _BM25Retriever()
    return RAGAdapter(cfg, retriever)
