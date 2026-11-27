import re
import string

from ..abstain import is_abstention

VERSION = "popqa-alias-substring-v1"


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(output, gold):
    abstained = is_abstention(output)
    aliases = [alias for alias in map(normalize, gold) if alias]
    normalized = normalize(output)
    first = normalize(output.splitlines()[0]) if output.splitlines() else ""
    correct = not abstained and any(alias in normalized for alias in aliases)
    return {
        "correct": int(correct),
        "accuracy": float(correct),
        "exact_match": float(not abstained and first in aliases),
        "abstention_rate": float(abstained),
        "hallucination_rate": float(not correct and not abstained),
        "selective_accuracy": float(correct) if not abstained else None,
    }
