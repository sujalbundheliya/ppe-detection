"""Runs only when real weights are downloaded (python -m ppe_detection weights download)."""

from pathlib import Path

import numpy as np
import pytest

from ppe_detection.weights import AUTO_ORDER, KNOWN, models_dir

HAVE = [a for a in AUTO_ORDER if (models_dir() / KNOWN[a].filename).exists()]


@pytest.mark.skipif(not HAVE, reason="no weights downloaded")
def test_real_model_loads_and_runs():
    from ppe_detection.config import ModelConfig
    from ppe_detection.detector import Detector

    det = Detector(ModelConfig(weights=HAVE[0], device="cpu"), allow_download=False)
    assert det.class_map.has_person and {"helmet", "vest"} <= det.class_map.detectable_items()
    out = det.detect(np.zeros((360, 640, 3), np.uint8))
    assert out.xyxy.shape[1] == 4
