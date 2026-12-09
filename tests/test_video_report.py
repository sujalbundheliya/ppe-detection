import json

from ppe_detection.config import Config
from ppe_detection.video import process_video

from .conftest import make_video


def test_video_produces_report_with_evidence(tmp_path, fake_detector):
    video = make_video(tmp_path / "clip.mp4", seconds=5)
    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    r = process_video(video, cfg, tmp_path / "out" / "job", detector=fake_detector)

    assert len(r.events) == 1
    ev = r.events[0]
    assert ev.items == ["helmet"]  # vest was worn
    assert r.summary["people_tracked"] == 1 and r.summary["compliance_rate"] == 0.0
    for p in (r.report_html, r.report_pdf, r.report_json, r.annotated_video):
        assert p.exists() and p.stat().st_size > 0
    data = json.loads(r.report_json.read_text())
    v = data["violations"][0]
    assert (r.out_dir / v["evidence_full"]).exists() and (r.out_dir / v["evidence_crop"]).exists()
    html = r.report_html.read_text()
    assert "V-0001" in html and "No helmet" in html and "annotated.mp4" in html
    assert r.report_pdf.read_bytes().startswith(b"%PDF")
    assert "VZON<span>.AI</span>" in html and 'src="data:image/png;base64,' in html  # logo inside the file


def test_compliant_video_has_no_violations(tmp_path):
    from .conftest import FakeDetector

    det = FakeDetector(lambda f: [([100, 50, 200, 350], .9, 5), ([125, 50, 175, 90], .8, 0),
                                  ([120, 130, 180, 250], .8, 7)])
    video = make_video(tmp_path / "ok.mp4", seconds=4)
    cfg = Config()
    cfg.video.save_annotated_video = False
    r = process_video(video, cfg, tmp_path / "out", detector=det)
    assert r.events == [] and r.summary["compliance_rate"] == 1.0
    assert "No violations found" in r.report_html.read_text()
