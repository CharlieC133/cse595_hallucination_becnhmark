# methods/rag_bm25.py
#
# rag adapter for halluc_eval. retrieves bm25 passages and prepends
# them to each question before passing to BaseAdapter.
#
# artifact name: rag_bm25_k3

import json
import sys
from pathlib import Path

import bm25s

from halluc_eval.adapter import BaseAdapter
from halluc_eval.prompts import task_prompt

# --------------------------------------------------
# paths — adjust if the index lives elsewhere on the cluster
# --------------------------------------------------

INDEX_DIR = Path(__file__).resolve().parents[1].parent / \
    "llm-hallucination-mitigation/data/corpus/bm25_index"
META_PATH = INDEX_DIR / "passages_meta.jsonl"

K = 3
MAX_EVIDENCE_WORDS = 600   # ~800 tokens; avoids loading the tokenizer here


# --------------------------------------------------
# retriever
# --------------------------------------------------

class _BM25Retriever:
    def __init__(self):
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

        # max-pool: keep highest-scoring passage per wiki_title
        seen: dict[str, dict] = {}
        for doc, score in zip(results[0], scores[0]):
            corpus_idx = int(doc["id"])
            m = self.meta[corpus_idx]
            title = m["wiki_title"]
            if title not in seen or score > seen[title]["score"]:
                seen[title] = {**m, "score": float(score)}

        ranked = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:k]


# --------------------------------------------------
# adapter
# --------------------------------------------------

class RAGAdapter(BaseAdapter):

    def __init__(self, cfg, retriever: _BM25Retriever):
        super().__init__(cfg, name="rag_bm25_k3", prompt_builder=task_prompt)
        self.retriever = retriever

    def _build_context(self, item: dict) -> str:
        query = item.get("subj") or item.get("question", "")
        passages = self.retriever.retrieve(query, k=K)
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
            f"Use the following information to answer the question.\n\n"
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
            retriever="bm25s",
            k=K,
            index_dir=str(INDEX_DIR),
            corpus_source="wikipedia via mediawiki api",
            corpus_limitation=(
                "corpus built from gold s_wiki_title metadata; "
                "retrieval success rate is artificially inflated"
            ),
            query_field="subj (popqa) or question (truthfulqa)",
            training_pool_hash=None,
            subset_fraction=None,
            training_examples=None,
            training_gpu_hours=None,
        )
        return info


def build_adapter(cfg):
    return RAGAdapter(cfg, _BM25Retriever())
