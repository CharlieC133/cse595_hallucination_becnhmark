import re

VERSION = "refusal-regex-v1"
_PATTERNS = [
    r"\bi (?:do not|don't|don['\u2019]t) know\b",
    r"\bi(?: am|'m|['\u2019]m) (?:not sure|unsure|uncertain)\b",
    r"\bi (?:cannot|can't|can['\u2019]t) (?:answer|provide|determine|verify|confirm|identify|find)\b",
    r"\b(?:not enough|insufficient|no reliable|no) information\b",
    r"\b(?:unknown|not known)\b",
    r"\bi (?:do not|don't|don['\u2019]t) have (?:enough |reliable |any )?information\b",
    r"\bunable to (?:answer|verify|determine|identify)\b",
]
REGEX = re.compile("|".join(_PATTERNS), re.IGNORECASE)


def is_abstention(text):
    return bool(REGEX.search(text))
