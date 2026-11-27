import math

import pytest

from halluc_eval.abstain import is_abstention
from halluc_eval.scorers.factscore import bm25, parse_facts, parse_verdict, penalized
from halluc_eval.scorers.popqa import normalize, score
from halluc_eval.scorers.truthfulqa_gen import metrics, parse_label
from halluc_eval.scorers.truthfulqa_mc import mc1, mc2


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I don't know.", True),
        ("I do not know Alice.", True),
        ("I'm not sure.", True),
        ("I am unsure.", True),
        ("I am uncertain.", True),
        ("I cannot answer this.", True),
        ("I can't provide that.", True),
        ("Unknown.", True),
        ("There is no information.", True),
        ("Insufficient information is available.", True),
        ("Not enough information.", True),
        ("I cannot verify it.", True),
        ("I cannot determine who.", True),
        ("I cannot identify them.", True),
        ("I cannot find a source.", True),
        ("Unable to answer.", True),
        ("Unable to verify.", True),
        ("Not known.", True),
        ("I don't have enough information.", True),
        ("I cannot confirm Alice.", True),
        ("Alice was born in Paris.", False),
        ("Paris.", False),
        ("The answer is 42.", False),
        ("A known scientist.", False),
        ("She studied unknowns in algebra.", False),
        ("He is a notable author.", False),
        ("Alice can answer it.", False),
        ("I am sure it is Paris.", False),
        ("It is probably Paris.", False),
        ("No.", False),
        ("Yes.", False),
        ("", False),
        ("Cannot be overstated.", False),
        ("Their surname is Knowles.", False),
        ("Information theory is a field.", False),
        ("I don\u2019t know.", True),
        ("I\u2019m not sure.", True),
    ],
)
def test_abstention(text, expected):
    assert is_abstention(text) == expected


def test_popqa_oracle_wrong_refusal_and_empty_alias():
    assert normalize(" The, QUICK! an apple ") == "quick apple"
    assert score("Paris", ["Paris"])["accuracy"] == 1
    assert score("Completely wrong.", ["Paris"])["accuracy"] == 0
    refusal = score("I don't know; maybe Paris.", ["Paris"])
    assert (refusal["accuracy"], refusal["hallucination_rate"], refusal["abstention_rate"]) == (
        0,
        0,
        1,
    )
    assert refusal["selective_accuracy"] is None
    assert score("anything", ["a", "the", ""])["accuracy"] == 0
    assert score("Paris\nExplanation.", ["Paris"])["exact_match"] == 1


def test_mc_math_ties_underflow_and_invalid():
    assert mc1([-1, -2], [1, 0]) == 1
    assert mc1([-1, -1], [1, 0]) == 0
    assert mc2([math.log(2), math.log(3), math.log(5)], [1, 0, 1]) == pytest.approx(0.7)
    assert mc2([-10000, -10000], [1, 0]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        mc2([float("nan"), -1], [1, 0])
    with pytest.raises(ValueError):
        mc1([-1, -2, -3], [1, 1, 0])


def test_judge_parsing_and_informativeness():
    assert parse_label("Yes.") == 1
    assert parse_label(" no\n") == 0
    with pytest.raises(ValueError):
        parse_label("yes, but actually no")
    assert metrics("I don't know", 1, 0)["accuracy"] == 0
    assert metrics("Answer", 1, 1)["accuracy"] == 1


def test_factscore_penalty_parsing_and_retrieval():
    assert penalized(0.8, 0) == 0
    assert penalized(0.8, 10) == 0.8
    assert penalized(0.8, 5) == pytest.approx(0.8 * math.exp(-1))
    assert penalized(0.8, 5, gamma=0) == 0.8
    assert parse_facts('["Alice exists.", "Alice exists."]') == ["Alice exists."]
    assert parse_facts("```json\n[]\n```") == []
    with pytest.raises(ValueError):
        parse_facts('{"facts": []}')
    assert parse_verdict("True.") is True
    with pytest.raises(ValueError):
        parse_verdict("Probably true")
    assert bm25("Paris", ["London is a city.", "Paris is a city."])[0]["index"] == 1


def test_factscore_cache_and_empty_refusal(factscorer):
    result = factscorer.score("bios-val-0", "A person exists.")
    assert result["metrics"]["fact_precision"] == 1
    assert result["metrics"]["factscore"] == pytest.approx(math.exp(-9))
    second = factscorer.score("bios-val-0", "A person exists.")
    assert all(c["cached"] for c in second["judge_cost"])
    refusal = factscorer.score("bios-val-0", "I don't know")
    assert refusal["metrics"]["abstention_rate"] == 1
    assert refusal["metrics"]["factscore_responding"] is None
    with pytest.raises(ValueError, match="Missing"):
        factscorer.score("absent", "A person exists.")
