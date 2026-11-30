# PPE detection

Checks workers for a hard hat and a high-visibility vest. It uses free, pretrained YOLO models, so nothing needs training.

It works in two ways:

- **Recorded video:** upload a clip and get back an annotated video plus a violation report (HTML, PDF and JSON). Each violation comes with a photo of the whole frame and a close-up of the worker.
- **Live:** a webcam in the browser, or a camera stream (webcam index, RTSP or HTTP), with violations listed as they happen.

A violation is raised once per worker, not once per frame. Each worker is tracked, and an item has to be missing for 2 seconds before it counts.

## Quick start

You need Python 3.10 to 3.13. One command installs everything, downloads the default model (about 20 MB, checksum verified) and starts the web app:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python -m ppe_detection weights download && python -m ppe_detection serve
```

Then open http://127.0.0.1:8000.

On a machine without a GPU, install the CPU build of PyTorch first. It saves about 2 GB of downloads:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

On Windows, activate the environment with `.venv\Scripts\activate` instead of `. .venv/bin/activate`.

### Docker

```bash
docker build -t ppe-detection .
docker run --rm -p 8000:8000 -v "$PWD/outputs:/app/outputs" ppe-detection
```

Inside Docker the browser webcam page still works. Server-side webcam index `0` doesn't, but an RTSP camera does.

## Using it

### Web app

| Page | What it does |
| --- | --- |
| `/` Recorded video | Upload a video (mp4, avi, mov, mkv and more). You can add the recording's start time, so the report shows clock times. When it's done you get links to the report, PDF, annotated video and JSON. |
| `/webcam` Webcam | Uses your laptop camera through the browser. Boxes are drawn live, and violations appear on the right with a snapshot. The browser only allows the camera on `localhost` or HTTPS. |
| `/live` Camera stream | Watches a webcam or IP camera on the server, set with `PPE_LIVE_SOURCE`. Shows the annotated stream and an alert list. Alerts are also written to `outputs/live/<time>/events.jsonl`, and can be POSTed to a webhook. |

Box colours: green means wearing everything, orange means something is missing but not yet for long enough, red means a confirmed violation, and grey means too far away to judge.

### Command line

```bash
# Recorded video: report, PDF, JSON, evidence photos and annotated.mp4 in outputs/videos/<name>-<time>/
python -m ppe_detection video site.mp4 --start-time 2026-11-30T09:00:00

# Live window on a webcam or camera (press q to quit), or headless with alerts in the log
python -m ppe_detection live --source 0
python -m ppe_detection live --source "rtsp://user:pass@192.168.1.50:554/stream1" --headless

# Web app on your network, with a camera for the Camera stream page
python -m ppe_detection serve --host 0.0.0.0 --live-source "rtsp://..."

# Models
python -m ppe_detection weights list
python -m ppe_detection weights download --all
```

Keep camera passwords out of the config file. Put them in a `.env` or the `PPE_LIVE_SOURCE` environment variable (see `.env.example`). Passwords are masked in logs and on the status page.

### Settings

Everything is in `configs/default.yaml`. Pass your own file with `--config my.yaml` or `PPE_CONFIG=my.yaml`. The ones you're most likely to change:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ppe.required` | `[helmet, vest]` | Items to check. The model can also see masks. Items the model can't detect are skipped, and the report says so. |
| `ppe.absent_counts_as_missing` | `true` | Count an item as missing when the model sees neither the item nor a "no item" box. Turn this off for close-up shots where the body is cut off. |
| `ppe.min_person_height` | `60` | People smaller than this are too far away to judge. |
| `violations.min_duration_s` | `2.0` | How long an item must be missing before it counts. |
| `violations.cooldown_s` | `30` | How long before the same worker can raise the same violation again. |
| `video.sample_fps` / `live.sample_fps` | `5` | Frames analysed per second. The annotated video still keeps every frame. |
| `model.weights` | `auto` | `voxdroid-yolo26s` (default), `voxdroid-yolov8s`, `safetyvision-v2`, or a path to any YOLO `.pt` or `.onnx` file. |
| `model.device` | `auto` | `cpu`, `cuda:0` or `mps`. |

## Models

| Alias | Detects | Notes |
| --- | --- | --- |
| `voxdroid-yolo26s` (default) | hard hat / no hard hat, vest / no vest, mask / no mask, person | From [VoxDroid/ppe-guard](https://github.com/VoxDroid/ppe-guard) v2.0.0. Best results in our test and the fastest on CPU. |
| `voxdroid-yolov8s` | same | Same project, older architecture. |
| `safetyvision-v2` | adds gloves, goggles, harness, boots | From Hugging Face. **Not tested yet**, because Hugging Face was blocked where this was built. |

The code maps each model's class names (`NO-Hardhat`, `no_helmet`, `without_mask`…) onto the same items. So another YOLO PPE model can be dropped in with `--weights path/to/best.pt`.

## How well it works

These numbers come from a quick check, not a formal benchmark.

**Accuracy.** We used the 200 validation images of the free [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) dataset (CC BY 4.0). None of the models were trained on it, so this is a fair "new site" test. Run it yourself with `python -m ppe_detection evaluate --data <dataset folder> --weights voxdroid-yolo26s`.

| Model | Image size | Helmet violations: precision / recall | Vest violations: precision / recall | mAP50 |
| --- | --- | --- | --- | --- |
| **voxdroid-yolo26s** | **640** | **0.57 / 0.60** | **0.50 / 0.70** | **0.54** |
| voxdroid-yolov8s | 640 | 0.56 / 0.56 | 0.47 / 0.63 | 0.51 |
| voxdroid-yolov8s | 960 | 0.48 / 0.61 | 0.39 / 0.58 | 0.54 |
| voxdroid-yolo26s | 960 | 0.51 / 0.55 | 0.47 / 0.58 | 0.53 |

Here is what that means in practice. On still images from an unfamiliar site, about half of the flagged violations are real, and the system catches 60 to 70% of real ones. Video helps, because a violation has to last 2 seconds and is reported once per worker, so one-frame mistakes drop out. But expect to review each violation. Raising the image size to 960 didn't help and costs 2 to 5 times more CPU.

On the three public demo clips (in "Test videos" below), it flagged the workers without hard hats and the man without a vest. Wide shots of a busy site work best. Close-ups where the vest is out of frame get flagged as "no vest" unless `absent_counts_as_missing` is turned off.

**Hardware.** Measured on 4 CPU cores (no GPU), with 720p video and the default model at 640 px:

| | voxdroid-yolo26s | voxdroid-yolov8s |
| --- | --- | --- |
| Time per analysed frame | 57 to 63 ms | 60 to 64 ms |
| Max frames per second | about 16 | about 16 |
| Memory | about 1.5 GB | about 1.5 GB |

So one camera at 5 analysed frames a second uses about a third of a 4-core machine. A 4 to 8 core mini PC with 8 GB RAM is enough for one or two cameras. For more cameras, add a small NVIDIA GPU. Most of the memory is PyTorch, and it is the same for one camera or several. Re-measure on your machine with `python scripts/benchmark.py --video clip.mp4 --weights voxdroid-yolo26s`.

## Known limits

- Only hard hats and vests are checked by default. The default model has no gloves, goggles, boots or harness.
- "No hard hat" is mostly inferred from not seeing a hard hat. The model's own "no hard hat" class is weak on new sites (AP50 about 0.06).
- Workers are identified by a track number (T-1, T-2 …), not by name. If someone leaves the frame and comes back, they get a new number.
- The webcam page sends frames to the server, so it needs `localhost` or HTTPS.
- Not tested yet: a GPU, a real RTSP camera, our own site footage, the `safetyvision-v2` model and the Docker build.

## Test videos

These public clips were used to check the demo. They aren't stored in this repo.

- `hardhat.mp4` from [snehilsanyal/Construction-Site-Safety-PPE-Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)
- `ppe-1.mp4` and `ppe-2.mp4` from [Vinayakmane47/PPE_detection_YOLO](https://github.com/Vinayakmane47/PPE_detection_YOLO)

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a fake detector, so they don't need the model. The one model test runs only after `weights download`.

| Path | What's there |
| --- | --- |
| `ppe_detection/detector.py` | Loads the YOLO model |
| `ppe_detection/classes.py` | Maps model class names to items |
| `ppe_detection/association.py` | Matches each hard hat or vest box to a person |
| `ppe_detection/pipeline.py` | Per frame: detect, match, track people (ByteTrack), raise violations |
| `ppe_detection/violations.py` | Violation timing: minimum duration, gaps, cooldown |
| `ppe_detection/video.py`, `report/` | Recorded-video mode and the HTML/PDF/JSON report |
| `ppe_detection/live.py` | Camera mode with reconnects and webhook |
| `ppe_detection/server/` | Web app |

## Licence

The Ultralytics YOLO library and these model weights are **AGPL-3.0**. That's fine for internal use and demos. A product sold to customers needs an Ultralytics Enterprise licence, or the whole service released as open source. See [NOTICE.md](NOTICE.md) for every dependency.
