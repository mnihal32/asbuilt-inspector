"""Report layout: the same flag repeated across photos is one table row listing the photos (keeps page 2 on one page)."""
from asbuilt.report import group_flagged


def _row(short, status, brief, cert, dist):
    return {"short": short, "status": status, "brief": brief, "cert": cert, "dist": dist,
            "ev_cad": f"cad-{short}", "ev_real": f"real-{short}"}


def test_a_part_flagged_the_same_way_in_several_photos_is_one_row():
    blocks = [
        {"label": "Original photo", "flagged": [_row(".003", "review", "edge-on", "clear", 2.3)]},
        {"label": "TestImage", "flagged": [_row(".021", "missing", "no outline", "clear", 24.8),
                                           _row(".003", "review", "edge-on", "clear", 3.6)]},
        {"label": "TestImage3", "flagged": [_row(".003", "review", "edge-on", "borderline", 1.2)]},
    ]
    groups = group_flagged(blocks)
    assert [(g["short"], g["status"]) for g in groups] == [(".021", "missing"), (".003", "review")]
    g = groups[1]
    assert [p["label"] for p in g["photos"]] == ["Original photo", "TestImage", "TestImage3"]
    assert [p["cert"] for p in g["photos"]] == ["clear", "clear", "borderline"]
    assert g["ev_cad"] == "cad-.003"


def test_same_part_with_a_different_result_stays_a_separate_row():
    blocks = [{"label": "A", "flagged": [_row(".017", "review", "edge-on", "clear", 3.0)]},
              {"label": "B", "flagged": [_row(".017", "review", "within noise", "review", 0.3)]}]
    assert len(group_flagged(blocks)) == 2


def test_photo_summary_is_one_line():
    same = [{"label": "Original photo", "flagged": [_row(".028", "review", "edge-on", "borderline", 1.9)]},
            {"label": "TestImage2", "flagged": [_row(".028", "review", "edge-on", "borderline", 1.16)]}]
    assert group_flagged(same)[0]["summary"] == "borderline in 2 photos (1.16–1.9σ)"
    one = [{"label": "TestImage3", "flagged": [_row(".017", "review", "noise", "review", 0.3)]}]
    assert group_flagged(one)[0]["summary"] == "TestImage3: review (0.3σ)"
    mixed = [{"label": "A", "flagged": [_row(".003", "review", "edge-on", "clear", 2.3)]},
             {"label": "B", "flagged": [_row(".003", "review", "edge-on", "borderline", 1.2)]}]
    assert group_flagged(mixed)[0]["summary"] == "A: clear (2.3σ); B: borderline (1.2σ)"


def test_a_part_missing_in_two_photos_with_different_scores_is_still_one_row():
    a = _row(".021", "missing", "No matching outline (edge match 0.10, coverage 15%)", "clear", 24.8)
    b = _row(".021", "missing", "No matching outline (edge match 0.12, coverage 18%)", "clear", 22.1)
    a["cause"] = b["cause"] = "missing"
    groups = group_flagged([{"label": "A", "flagged": [a]}, {"label": "B", "flagged": [b]}])
    assert len(groups) == 1
    assert "0.10" not in groups[0]["brief"]                # no single photo's numbers on a shared row
    assert groups[0]["summary"] == "clear in 2 photos (22.1–24.8σ)"


def test_review_rows_without_a_certainty_word_summarise_by_photo_only():
    rows = [{"label": n, "flagged": [_row(".003", "review", "edge-on", None, None)]} for n in ("A", "B")]
    assert group_flagged(rows)[0]["summary"] == "in 2 photos"
    assert group_flagged(rows[:1])[0]["summary"] == "A"


def test_certainty_is_not_shown_for_a_review_call_it_does_not_describe():
    from types import SimpleNamespace as P
    from asbuilt.report import shown_certainty
    edge_on = P(outcome="Needs Review", status="unconfirmed", certainty="clear", distance_sigma=4.05)
    noisy = P(outcome="Needs Review", status="missing", certainty="review", distance_sigma=0.3)
    found = P(outcome="Present", status="present", certainty="clear", distance_sigma=5.2)
    assert shown_certainty(edge_on) == (None, None)
    assert shown_certainty(noisy) == ("review", 0.3)
    assert shown_certainty(found) == ("clear", 5.2)
