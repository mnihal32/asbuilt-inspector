from asbuilt.evaluation import evaluate


def _r(expected, outcome, tier="primary", part="p", photo="a.png"):
    return {"scored_in": tier, "expected_outcome": expected, "outcome": outcome, "part": part, "photo": photo, "case": "C"}


def test_counts_by_tier_and_error_type():
    rows = [
        _r("Present", "Present"), _r("Present", "Needs Review"), _r("Present", "Missing"),
        _r("Missing", "Missing"), _r("Missing", "Present"), _r("Missing", "Needs Review"),
        _r("Needs Review", "Needs Review", tier="secondary"),
        _r(None, "Present", tier="none"), _r("Not Inspectable", "Not Inspectable", tier="none"),
    ]
    e = evaluate(rows)
    p = e["primary"]
    assert p["n"] == 6 and p["correct"] == 2
    assert p["missing_expected"] == 3 and p["missing_found"] == 1
    assert p["missed_as_present"] == 1          # a real defect called Present: the worst error
    assert p["false_missing"] == 1              # a present part called Missing
    assert p["needs_review"] == 2
    assert p["confusion"]["Present"]["Needs Review"] == 1
    assert e["secondary"]["n"] == 1 and e["secondary"]["correct"] == 1
    assert e["excluded"] == 2
