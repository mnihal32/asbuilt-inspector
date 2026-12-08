"""CLI input checks (step 7): mask validation runs before inspection, and a missing Chrome keeps the HTML (X2)."""
import json

import cv2
import numpy as np

from asbuilt import report
from asbuilt.cli import screen_cases
from asbuilt.dataset import discover_cases


def _case(folder, mask_value):
    folder.mkdir()
    img = np.full((40, 60, 3), 128, np.uint8)
    mask = np.zeros((40, 60, 3), np.uint8)
    mask[5:20, 5:20, 2] = mask_value
    cv2.imwrite(str(folder / "A_Real.jpeg"), img)
    cv2.imwrite(str(folder / "A_CAD.png"), img)
    cv2.imwrite(str(folder / "A_Mask.png"), mask)
    (folder / "A_PartNamesToPixelMap.json").write_text(json.dumps({"A_Mask.png": [{"Name": "bolt", "StencilValue": 1}]}))
    (case,) = discover_cases(folder)
    return case


def test_a_case_whose_mask_has_an_unlisted_part_value_is_skipped_and_recorded(tmp_path, capsys):
    good, bad = _case(tmp_path / "good", 1), _case(tmp_path / "bad", 9)
    kept, checks = screen_cases([good, bad])
    assert kept == [good]
    assert checks[good.name] == []
    assert any(i["level"] == "error" and i["code"] == "unknown_mask_value" for i in checks[bad.name])
    assert "skipped" in capsys.readouterr().out


def test_missing_chrome_keeps_the_html_and_says_how_to_print(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "CHROME", str(tmp_path / "no-chrome"))
    monkeypatch.setattr(report.shutil, "which", lambda name: None)
    html = tmp_path / "report.html"
    html.write_text("<p>x</p>")
    assert report.try_print_pdf(html, tmp_path / "report.pdf") is None
    out = capsys.readouterr().out
    assert "Chrome" in out and "report.html" in out


def test_pdf_print_failure_is_reported_not_raised(tmp_path, monkeypatch, capsys):
    def boom(html, pdf):
        raise report.subprocess.TimeoutExpired("chrome", 180)
    monkeypatch.setattr(report, "print_pdf", boom)
    html = tmp_path / "report.html"
    html.write_text("<p>x</p>")
    assert report.try_print_pdf(html, tmp_path / "report.pdf") is None
    assert "report.html" in capsys.readouterr().out


def test_failed_print_removes_an_old_pdf_so_it_cannot_be_submitted_by_mistake(tmp_path, monkeypatch):
    def boom(html, pdf):
        raise RuntimeError("no chrome")
    monkeypatch.setattr(report, "print_pdf", boom)
    html, pdf = tmp_path / "report.html", tmp_path / "report.pdf"
    html.write_text("<p>x</p>")
    pdf.write_bytes(b"%PDF old build")
    assert report.try_print_pdf(html, pdf) is None
    assert not pdf.exists()


def test_an_unreadable_image_skips_that_case_instead_of_crashing(tmp_path, capsys):
    good, broken = _case(tmp_path / "good", 1), _case(tmp_path / "broken", 1)
    broken.real_paths[0].write_bytes(b"not an image")
    kept, checks = screen_cases([good, broken])
    assert kept == [good]
    assert [i["code"] for i in checks[broken.name]] == ["unreadable_input"]
    assert "skipped" in capsys.readouterr().out
