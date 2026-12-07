# Third-party licences

This project's own code has no licence chosen yet; pick one before sharing it outside Navisafe.

| Component | Licence | What it means here |
| --- | --- | --- |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (the `ultralytics` package) | AGPL-3.0 | Fine for internal use and demos. Shipping it in a closed-source product, or running it as a network service for customers, needs either releasing the whole service's source under AGPL-3.0 or buying an [Ultralytics Enterprise licence](https://www.ultralytics.com/license). |
| PPE weights `voxdroid-yolov8s`, `voxdroid-yolo26s` ([VoxDroid/ppe-guard](https://github.com/VoxDroid/ppe-guard), release v2.0.0) | Code MIT; weights trained with Ultralytics, so treated as AGPL-3.0 | Same as above. Downloaded at setup, not stored in this repo. |
| Default PPE weights `sh17-yolov8s`, `sh17-yolov8n`, `sh17-yolov8m` ([SH17 dataset](https://github.com/ahmadmughees/SH17dataset), release v1) | Weights trained with Ultralytics, so AGPL-3.0; the SH17 training images and labels are **CC BY-NC-SA 4.0** (non-commercial, share-alike) | Fine for internal use, testing and demos. Before any commercial use, get legal advice on whether weights trained on non-commercial data can be used, or replace them with weights trained on data you may use commercially. Downloaded at setup, not stored in this repo. |
| Eyewear check `clip-b32` (`clip_b32_datacomp.ts` from the [Ultralytics assets](https://github.com/ultralytics/assets) release v8.4.0) | A TorchScript export of the OpenCLIP ViT-B/32 DataComp model, which OpenCLIP publishes under MIT; the Ultralytics assets repository is AGPL-3.0 | Treat as AGPL-3.0 like the rest of Ultralytics. Downloaded at setup. The text descriptions in `ppe_detection/data/eyewear_text.npz` were computed from it with `scripts/make_eyewear_prompts.py`. |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | Apache-2.0 | No restriction. |
| [open_clip_torch](https://github.com/mlfoundations/open_clip) (only for `scripts/make_eyewear_prompts.py`, not needed to run) | MIT | No restriction. |
| Weights `safetyvision-v2` (Hugging Face `ayushgupta7777/safetyvision-yolov8`) | AGPL-3.0 (Ultralytics-trained) | Optional alternative. |
| Ultralytics Construction-PPE dataset (used only to measure accuracy; not stored in this repo) | CC BY 4.0 | Credit "Ultralytics Construction-PPE Dataset, Ultralytics team, CC BY 4.0" if you publish the numbers. |
| Open Images V7 annotations and photos (used only by `scripts/eval_eyewear.py` to measure accuracy; not stored in this repo) | Annotations CC BY 4.0 (Google); photos CC BY 2.0 (their authors) | Credit Open Images if you publish the numbers. |
| Intel IoT DevKit sample videos (used only for testing; not stored in this repo) | CC BY 4.0 | Credit Intel if you publish results on them. |
| [trackers](https://github.com/roboflow/trackers) (ByteTrack) | Apache-2.0 | No restriction. |
| [supervision](https://github.com/roboflow/supervision) | MIT | No restriction. |
| FastAPI, Uvicorn, Jinja2, PyYAML, NumPy, OpenCV | MIT / BSD / Apache-2.0 | No restriction. |
| ReportLab (open-source edition) | BSD | No restriction. |
| PyAV / FFmpeg | BSD / LGPL | Fine as a dynamically linked library. |

There are two commercial questions to settle before a paid product: the Ultralytics licence, and the non-commercial SH17 training data behind the default weights. A licence-clean
alternative would be an Apache-2.0 detector (for example RT-DETR from the original authors or
YOLOX) with PPE weights you own, which needs training, so it is out of scope for this demo.
