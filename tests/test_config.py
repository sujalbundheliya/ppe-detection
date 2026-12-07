import pytest

from ppe_detection.config import load_config


def test_defaults_yaml_and_env(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("ppe:\n  required: [Helmet, gloves]\n  thresholds: {negative: 0.6}\nlive:\n  source: 2\n")
    cfg = load_config(p, env={"PPE_LIVE_SOURCE": "rtsp://u:p@cam/1", "PPE_WEIGHTS": "x.pt"})
    assert cfg.ppe.required == ["helmet", "gloves"]
    assert cfg.ppe.thresholds.negative == 0.6 and cfg.ppe.thresholds.person == 0.35
    assert cfg.live.source == "rtsp://u:p@cam/1"
    assert cfg.model.weights == "x.pt"


def test_unknown_keys_are_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("ppe:\n  requird: [helmet]\n")
    with pytest.raises(ValueError, match="ppe.requird"):
        load_config(p, env={})


def test_shipped_config_loads():
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml", env={})
    assert cfg.ppe.required == ["helmet", "vest", "gloves", "goggles"]
    assert cfg.ppe.require_visible == ["gloves", "goggles"]
    assert cfg.ppe.eyewear_check.enabled


def test_stream_passwords_are_masked():
    from ppe_detection.live import mask_source

    assert mask_source("rtsp://admin:secret@10.0.0.5:554/s1") == "rtsp://***@10.0.0.5:554/s1"
    assert mask_source("0") == "0"
