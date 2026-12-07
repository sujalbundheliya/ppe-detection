"""Rebuild ppe_detection/data/eyewear_text.npz after changing the prompts in eyewear.py.

    pip install open_clip_torch      # only needed for this script, for its CLIP tokenizer
    python scripts/make_eyewear_prompts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    import open_clip
    import torch

    from ppe_detection.eyewear import ORDINARY_PROMPTS, PROMPTS_FILE, SAFETY_PROMPTS
    from ppe_detection.weights import CLIP, download, models_dir

    path = models_dir() / CLIP.filename
    if not path.exists():
        path = download(CLIP.alias)
    model = torch.jit._serialization.load(str(path), map_location="cpu").float().eval()
    prompts = SAFETY_PROMPTS + ORDINARY_PROMPTS
    with torch.no_grad():
        text = model(open_clip.tokenize(prompts)).float().numpy()
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    PROMPTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROMPTS_FILE, text=text.astype(np.float16), n_safety=len(SAFETY_PROMPTS),
                        prompts=np.array(prompts))
    print(f"wrote {PROMPTS_FILE} ({len(prompts)} prompts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
