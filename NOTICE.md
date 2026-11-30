# Third-party licences

This project's own code has no licence chosen yet; pick one before sharing it outside Navisafe.

| Component | Licence | What it means here |
| --- | --- | --- |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (the `ultralytics` package) | AGPL-3.0 | Fine for internal use and demos. Shipping it in a closed-source product, or running it as a network service for customers, needs either releasing the whole service's source under AGPL-3.0 or buying an [Ultralytics Enterprise licence](https://www.ultralytics.com/license). |
| PPE weights `voxdroid-yolov8s`, `voxdroid-yolo26s` ([VoxDroid/ppe-guard](https://github.com/VoxDroid/ppe-guard), release v2.0.0) | Code MIT; weights trained with Ultralytics, so treated as AGPL-3.0 | Same as above. Downloaded at setup, not stored in this repo. |
| Weights `safetyvision-v2` (Hugging Face `ayushgupta7777/safetyvision-yolov8`) | AGPL-3.0 (Ultralytics-trained) | Optional alternative. |
| Ultralytics Construction-PPE dataset (used only to measure accuracy; not stored in this repo) | CC BY 4.0 | Credit "Ultralytics Construction-PPE Dataset, Ultralytics team, CC BY 4.0" if you publish the numbers. |
| [trackers](https://github.com/roboflow/trackers) (ByteTrack) | Apache-2.0 | No restriction. |
| [supervision](https://github.com/roboflow/supervision) | MIT | No restriction. |
| FastAPI, Uvicorn, Jinja2, PyYAML, NumPy, OpenCV | MIT / BSD / Apache-2.0 | No restriction. |
| ReportLab (open-source edition) | BSD | No restriction. |
| PyAV / FFmpeg | BSD / LGPL | Fine as a dynamically linked library. |

The commercial question to settle before a paid product is the Ultralytics one. A licence-clean
alternative would be an Apache-2.0 detector (for example RT-DETR from the original authors or
YOLOX) with PPE weights you own, which needs training, so it is out of scope for this demo.
