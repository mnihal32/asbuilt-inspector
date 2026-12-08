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
