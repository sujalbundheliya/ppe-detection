.\.venv\Scripts\Activate.ps1
python -m ppe_detection serve

# VZON.AI PPE Safety Monitor

*Powered by Navisafe.*

Checks workers for a hard hat, a high-visibility vest, gloves and safety goggles. It uses free, pretrained models, so nothing needs training. Ordinary glasses and sunglasses don't count as safety goggles: every pair of eyewear gets a second look from a pretrained image model before it counts.

It works in two ways:

- **Recorded video:** upload a clip and get back an annotated video plus a violation report (HTML, PDF and JSON). Each violation comes with a photo of the whole frame and a close-up of the worker.
- **Live:** a webcam in the browser, or a camera stream (webcam index, RTSP or HTTP), with violations listed as they happen.

A violation is raised once per worker, not once per frame. Each worker is tracked, and an item has to be missing for 2 seconds before it counts.

## Quick start

You need Python 3.10 to 3.13. One command installs everything, downloads the default models (about 330 MB, checksums verified) and starts the web app:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python -m ppe_detection weights download && python -m ppe_detection weights export && python -m ppe_detection serve
```

Then open http://127.0.0.1:8000. `weights export` makes an OpenVINO copy of the detector, which runs 2 to 3 times faster on Intel CPUs and is picked up automatically.

On a machine without an NVIDIA GPU, install the CPU build of PyTorch first. It saves about 2 GB of downloads:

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

## Live demo on a laptop

This is the setup for showing it live with one USB or built-in camera, tested against a laptop like an HP with an Intel Core i7-10510U, 16 GB RAM, Ubuntu 24.04 and conda.

```bash
conda create -n ppe python=3.12 -y
conda activate ppe
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m ppe_detection weights download   # detector + eyewear check, about 330 MB
python -m ppe_detection weights export     # OpenVINO copy, about a minute, once

# Full-screen window straight from the camera (press q to quit)
python -m ppe_detection live --source 0

# Or the web page, with the alert list and snapshots beside the picture
python -m ppe_detection serve --live-source 0      # then open http://127.0.0.1:8000/live
```

Use the `/live` page rather than `/webcam` for a demo. `/live` reads the camera directly; `/webcam` sends every frame through the browser, which adds delay.

How it stays smooth: the camera is read at 1280x720. The picture is redrawn at camera speed (up to 20 times a second) with the latest boxes, while the model checks 10 frames a second in the background (`live.display_fps` and `live.sample_fps`). If the model can't keep up, the picture stays smooth and only the boxes update less often.

What to expect on that laptop (an estimate from the measurements below, so run the benchmark on the laptop itself):

| Setup | Checks per second | Picture |
| --- | --- | --- |
| `sh17-yolov8s`, OpenVINO, eyewear check (default) | about 10 to 15 | smooth, about 20 fps |
| `sh17-yolov8n`, OpenVINO, eyewear check | 20 or more | smooth, about 20 fps |
| `sh17-yolov8s`, plain PyTorch (no export) | about 5 to 8 | smooth, boxes lag |

```bash
python scripts/benchmark.py --video any_720p_clip.mp4 --weights sh17-yolov8s sh17-yolov8n
```

If the default model gives fewer than about 8 checks a second, switch to the small one: run `python -m ppe_detection weights export sh17-yolov8n` once, then add `--weights sh17-yolov8n` (goggles are the item that suffers most, see "How well it works"). It needs about 2 GB of free RAM, so close the browser tabs you don't need.

**Graphics cards.** The Intel UHD 620 can run the model through OpenVINO with `live --device intel:gpu` (or `model.device: intel:gpu` in the config) (install `intel-opencl-icd` first). That leaves the CPU free for the eyewear check, but it has not been tested yet. The NVIDIA MX250 is not worth setting up for the demo. It would need the proprietary NVIDIA driver in place of nouveau and an older PyTorch build (current PyTorch CUDA builds have dropped this generation of card), and with 2 GB it would likely be no faster than OpenVINO on the CPU. Changing the display driver the week of a conference is a risk for little gain.

**Minimum for a smooth one-camera demo:** a 4-core Intel CPU from 2019 or later (8th-generation Core i5 and up), 8 GB RAM with 3 GB free, and the OpenVINO export. A 6 to 8 core H-series CPU or any NVIDIA RTX GPU gives headroom for two cameras or the more accurate `sh17-yolov8m`.

Tips for the stand: light the area evenly, keep people 1 to 4 metres from the camera so the face and hands are visible, and put real safety goggles and gloves on the table so visitors can try them. Glasses pushed up on the forehead or on the hat count as worn.

## Voice alerts (talking checkpoint)

The live monitor can speak to the person in front of the camera: "Please wear your helmet", in Gujarati, Hindi or English. The same sentence appears as a big banner over the live picture, so the audience at a stand can read it on the TV. When the person puts the missing item on, it says "Thank you, you are safe."

**1. Make the voice clips, once.** The 18 clips (6 sentences in 3 languages) go in `voice_clips/<language>/<clip>.wav`. Either let Microsoft's free neural voices read them (needs internet for this step only):

```bash
pip install edge-tts
python scripts/make_voice_clips.py          # writes voice_clips/gu, voice_clips/hi, voice_clips/en
python scripts/make_voice_clips.py --list   # the sentence each clip says
```

Or record a person reading the sentences (a phone is fine), name the files `helmet`, `vest`, `gloves`, `goggles`, `glasses` and `clear` in a folder per language, and convert them with `python scripts/make_voice_clips.py --from-recordings my_recordings`. Have a native speaker listen to the Gujarati and Hindi clips before an event.

**2. Run it.**

```bash
python -m ppe_detection serve --config configs/booth.yaml --live-source 0   # open http://127.0.0.1:8000/live
python -m ppe_detection live --source 0 --voice --voice-lang gu            # or the desktop window
```

`configs/booth.yaml` turns voice on and makes violations react faster than on a site (1 s instead of 2 s, and an 8 s cooldown so a visitor can try again). On the live page, the **Voice alerts** row has the on/off switch, **Mute** (the banner keeps showing) and the language: take turns, ગુજરાતી, हिन्दी or English. **Full screen** on the picture fills the TV.

Sound plays on the computer's default output, so set the TV (HDMI) or a USB speaker as the default playback device. On Windows nothing else is needed. On Linux it uses `paplay`, `aplay` or `ffplay`.

**Who it speaks to, and how often.** Only the largest person in view (nearest the camera) is spoken to, so a crowd behind the visitor doesn't set it off. A warning names at most two items, helmet first, then vest, goggles and gloves; any others still missing follow in a second sentence 6 s later, and "Thank you, you are safe" comes only once nothing is missing. Ordinary glasses get "Ordinary glasses are not safety goggles" first. Each person is warned once and thanked at most once, however long they stay in view, and the next person who walks up gets their own warning. If the tracker loses someone and gives them a new number (they turned round, someone walked past), a new track that looks like them (clothes colours, size) within 6 s is taken to be the same person, so the warning isn't repeated. Someone gone for more than 6 s is new when they come back (`voice.remember_s`; `voice.same_person_similarity` sets how alike counts as the same person; `voice.repeat_after_s` turns on reminders). A new sentence replaces one that is still waiting, so the voice never falls behind the picture. All of this is under `voice:` in `configs/default.yaml`.

**Camera speaker (optional, untested).** The Trueview T18161S has a speaker for two-way talk, but its makers document no way for other software to play sound on it. If the camera accepts audio over RTSP (an ONVIF "backchannel"), [go2rtc](https://github.com/AlexxIT/go2rtc) can pass the clips to it: see `configs/go2rtc.example.yaml`, then set `voice.camera_speaker: true` and `voice.go2rtc_url: http://127.0.0.1:1984`. The PC speaker still plays as well. If go2rtc's page shows no "send" audio track for the camera, it can't be done this way, and the TV speaker is the way to go.

### On the TV (VZON.AI live monitor)

Open `http://127.0.0.1:8000/live` on the PC connected to the TV, set things up, then press **TV mode** (or the F key). The page goes full screen with just the camera, a big **All clear / PPE missing** verdict, an item-by-item checklist for the person nearest the camera, the visit counts and the latest violations. Move the mouse to get the **Exit TV mode** button back, or press Esc. `http://127.0.0.1:8000/live?tv=1` opens straight in the TV layout (press F for full screen).

Every control is an ON/OFF switch that shows its state in words: camera monitoring, each PPE check, spoken warnings and sound. The language buttons put a tick on the one in use. **Test voice** plays "Please wear your helmet" even when sound is off, to check the speakers before visitors arrive.

Each run's log is `outputs/live/<date-time>/events.jsonl`: one line per violation `open`, `update` (another item found missing) and `close`, plus a `voice` line for every sentence spoken (with `played: false` when sound was off).

To stop reflections (glass, mirrors, a TV showing the feed) from being judged as people, list those parts of the picture under `ppe.ignore_zones`, e.g. `[[0.72, 0.35, 0.9, 1.0]]` (shares of width and height).

## Using it

### Web app

| Page | What it does |
| --- | --- |
| `/` Recorded video | Upload a video (mp4, avi, mov, mkv and more). You can add the recording's start time, so the report shows clock times. When it's done you get links to the report, PDF, annotated video and JSON. |
| `/webcam` Webcam | Uses your laptop camera through the browser. Boxes are drawn live, and violations appear on the right with a snapshot. The browser only allows the camera on `localhost` or HTTPS. |
| `/live` Camera stream | Watches a webcam or IP camera on the server, set with `PPE_LIVE_SOURCE` or `--live-source`. Shows the annotated stream and an alert list. Alerts are also written to `outputs/live/<time>/events.jsonl`, and can be POSTed to a webhook. |

Box colours: green means wearing everything, orange means something is missing but not yet for long enough, red means a confirmed violation, and grey means too far away to judge. Eyewear judged to be ordinary glasses is boxed in red, and the report says "No goggles (ordinary glasses)".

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
python -m ppe_detection weights export               # OpenVINO copy of the default detector
python -m ppe_detection weights export sh17-yolov8n  # or another one
```

Keep camera passwords out of the config file. Put them in a `.env` or the `PPE_LIVE_SOURCE` environment variable (see `.env.example`). Passwords are masked in logs and on the status page.

### Settings

Everything is in `configs/default.yaml`. Pass your own file with `--config my.yaml` or `PPE_CONFIG=my.yaml`. The ones you're most likely to change:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ppe.required` | `[helmet, vest, gloves, goggles]` | Items to check. Items the model can't detect are skipped, and the report says so. |
| `ppe.require_visible` | `[gloves, goggles]` | Only judge these when the hands or face can be seen. A worker seen from behind isn't flagged for goggles. Remove an item to flag it whenever it isn't seen. |
| `ppe.eyewear_check.enabled` | `true` | Second look at every pair of eyewear, so ordinary glasses and sunglasses don't count as goggles. |
| `ppe.eyewear_check.threshold` | `0.6` | Higher rejects more ordinary glasses but also some real goggles (see "How well it works"). |
| `ppe.absent_counts_as_missing` | `true` | Count an item as missing when the model sees neither the item nor a "no item" box. Turn this off for close-up shots where the body is cut off. |
| `ppe.min_person_height` | `100` | People smaller than this are too far away to judge. |
| `ppe.require_head` | `false` (`true` in `booth.yaml`) | Only judge people whose head, face, helmet or eyewear is in view. Stops arms and hands near the lens, and heads cut off by the top of the picture, being logged. Turn on for close cameras. |
| `ppe.gloved_hand_overlap` | `0.3` | A bare-hand box lying this much inside a gloves box counts as a gloved hand (SH17 often marks both). `0` turns it off. |
| `ppe.worn_memory_s` | `3.0` | An item seen worn on a person still counts as worn for this long when the model loses it for a moment. Stops "no vest" alerts on people wearing a vest. `0` turns it off. |
| `ppe.zoom_nearest` | `false` (`true` in `booth.yaml`) | Look a second time, closer, at the person nearest the camera. Finds gloves, white helmets and mesh vests far more often; doubles the model time (about 8 checks a second on the iGPU). |
| `ppe.colour_check` | off (on in `booth.yaml`) | Recognise the event's own kit by colour: a "bare hand" in glove orange is gloved, fluorescent lime across the chest is the vest. Colour ranges are in `configs/default.yaml`; change them if the kit changes. |
| `tracking.same_person_s` | `0` (`6` in `booth.yaml`) | A person who turns round or is hidden for a moment gets a new tracker number; one who looks the same (size, clothes colours) within this long keeps their old number, so they get one violation and one voice warning, not one per number. |
| `model.helper_weights` | `auto` | Second model for helmet and vest (`voxdroid-yolo26s` when downloaded). `none` turns it off. |
| `violations.min_duration_s` | `2.0` | How long an item must be missing before it counts. |
| `violations.cooldown_s` | `30` | How long before the same worker can raise the same violation again. |
| `video.sample_fps` | `5` | Frames analysed per second in recorded videos. The annotated video still keeps every frame. |
| `live.sample_fps` / `live.display_fps` | `10` / `20` | Live: model checks per second, and picture redraws per second. |
| `model.weights` | `sh17-yolov8s` | `sh17-yolov8n`, `sh17-yolov8m`, `voxdroid-yolo26s`, or a path to any YOLO `.pt` or `.onnx` file. |
| `model.format` | `auto` | `auto` uses the OpenVINO copy when it exists and the device is a CPU; `openvino` makes it if missing; `pt` always uses PyTorch. |
| `model.device` | `auto` | `cpu`, `cuda:0`, `mps` or `intel:gpu` (OpenVINO only). |
| `voice.enabled` | `false` | Speak warnings in live mode (also `--voice`, or the switch on the live page). See "Voice alerts". |
| `voice.language` | `rotate` | `gu`, `hi`, `en`, or `rotate` to take turns. |

## Models

| Alias | Detects | Notes |
| --- | --- | --- |
| `sh17-yolov8s` (default) | person, helmet, safety vest, gloves, bare hands, glasses, face, head and more (17 classes) | From the [SH17 dataset](https://github.com/ahmadmughees/SH17dataset) release v1. The only free model we found that sees gloves and eyewear well. |
| `sh17-yolov8n` | same | About twice as fast, weaker on goggles. |
| `sh17-yolov8m` | same | About twice as slow, slightly better on goggles. |
| `voxdroid-yolo26s` | hard hat / no hard hat, vest / no vest, mask / no mask, person | From [VoxDroid/ppe-guard](https://github.com/VoxDroid/ppe-guard) v2.0.0. The previous default; better helmet precision, but no gloves or goggles. |
| `voxdroid-yolov8s` | same | Same project, older architecture. |
| `safetyvision-v2` | adds gloves, goggles, harness, boots | From Hugging Face. **Not tested**, because Hugging Face was blocked where this was built. |
| `clip-b32` | (not a detector) | CLIP ViT-B/32, used only for the eyewear check. |

The code maps each model's class names (`NO-Hardhat`, `no_helmet`, `hands`, `glasses`…) onto the same items. So another YOLO PPE model can be dropped in with `--weights path/to/best.pt`.

Weights are loaded with a restricted loader (`ppe_detection/safe_load.py`) that refuses any file that would run code other than the model's own classes when opened.

### How ordinary glasses are told apart from safety goggles

The detectors can't do it: SH17 boxes 71% of ordinary glasses and sunglasses as eyewear, so on its own it would pass anyone wearing glasses. So every eyewear box is cropped and compared by [CLIP](https://github.com/mlfoundations/open_clip), a pretrained image and text model, with short descriptions of safety goggles and of ordinary glasses. No training is involved. If the crop looks more like ordinary eyewear, the worker counts as not wearing goggles. The crop starts at the brow and runs down over the face, so a hard hat is never in it: with the hat in view, CLIP took it as a sign of protective gear and let ordinary glasses pass as goggles 29% of the time (3% now, with real goggles still accepted). The answer for each worker is reused for a second, so the check costs about 10 ms per frame on average.

## How well it works

These numbers come from a quick check, not a formal benchmark.

**Accuracy.** We used 1,000 images from the free [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) dataset (CC BY 4.0), labelled with workers with and without each item. None of the models were trained on it. A "violation" is a worker the system says is missing an item; precision is how many of those were right, and recall is how many real misses it caught.

| Model | Gloves | Goggles | Helmet | Vest | ms per image (4 CPU cores) |
| --- | --- | --- | --- | --- | --- |
| **sh17-yolov8s + voxdroid helper** (default: OpenVINO, eyewear check, people ≥ 100 px) | 0.81 / 0.62 | 0.81 / 0.85 | **0.67 / 0.60** | **0.58 / 0.70** | 73 (Iris Xe iGPU) |
| sh17-yolov8s alone (OpenVINO, eyewear check) | **0.82 / 0.63** | **0.81 / 0.85** | 0.47 / 0.76 | 0.38 / 0.78 | 51 |
| sh17-yolov8n (OpenVINO, eyewear check) | 0.78 / 0.58 | 0.57 / 0.83 | 0.46 / 0.73 | 0.35 / 0.76 | 30 |
| voxdroid-yolo26s (previous default) | no | no | 0.51 / 0.58 | 0.43 / 0.69 | 118 (PyTorch) |

Each cell is precision / recall. Run it yourself with `python -m ppe_detection evaluate --data <dataset folder> --weights sh17-yolov8s`.

**Helmet and vest helper.** SH17 has no "no helmet" or "no vest" class, so every helmet or vest it misses becomes a false alert. The default setup also runs `voxdroid-yolo26s` and adds its helmet and vest boxes (`model.helper_weights`). Its explicit "NO-Hardhat" boxes are right about 94% of the time. Together with not judging people under 100 px tall, correct helmet alerts went from 46% to 67% and vest from 38% to 58% on all 1,000 images. The cost is catching fewer real violations: helmet 75% to 60%, vest 78% to 70%. Set `model.helper_weights: none` and `ppe.min_person_height: 60` for the old behaviour.

In practice, gloves and goggles are the strongest items: about 4 out of 5 flags are right. Helmet and vest flags are right about 40 to 50% of the time, because SH17 often misses a helmet or vest that is there, and the system then reports it missing. Video helps, because a violation has to last 2 seconds and is reported once per worker, so one-frame mistakes drop out. But expect to review each violation.

**Ordinary glasses vs safety goggles.** Ordinary eyewear: 309 pairs of glasses and sunglasses in 250 random [Open Images](https://storage.googleapis.com/openimages/web/index.html) photos (annotations CC BY 4.0, photos CC BY 2.0). Safety goggles: all 751 in the Construction-PPE images. Run it with `python scripts/eval_eyewear.py --cppe <dataset folder>`.

| | Ordinary glasses passed as goggles | Real goggles accepted |
| --- | --- | --- |
| Detector alone | 71% | 88% |
| **With the eyewear check (threshold 0.6)** | **10%** | **88%** |

So the check stops about 6 out of 7 cases where glasses would have passed, and loses almost no real goggles (4 of 664). The remaining 10% are mostly clear, thick-framed glasses that look like safety glasses even to people. Caveat: the two sets come from different kinds of photos (everyday photos vs building sites), so real site footage may be harder.

**Video clips.** On the public clips listed under "Test videos": in `classroom.mp4` every pair of ordinary glasses was judged ordinary (31 of 31 checks), and the man wearing them was flagged "No goggles (ordinary glasses)". In a close-up head-and-shoulders clip (like a person standing in front of a demo camera) goggles were flagged and gloves were left alone because the hands weren't in view. In `worker-zone-detection.mp4` and the `ppe-*.mp4` clips, hard hats and vests were recognised and bare hands were flagged as no gloves. We found no public video of workers in safety goggles that we could download here, so goggles in video are only tested through the still images above.

**Speed.** Measured on 4 CPU cores (Intel Xeon at 2.1 GHz, no GPU) with 720p video, full pipeline (detection, eyewear check, tracking):

| | ms per frame | Max checks per second | Memory |
| --- | --- | --- | --- |
| sh17-yolov8s, OpenVINO, eyewear check | 31 to 44 | 23 to 32 | about 1.9 GB |
| sh17-yolov8s, OpenVINO, no eyewear check | 32 to 33 | about 30 | about 1.3 GB |
| sh17-yolov8n, OpenVINO, eyewear check | 17 to 21 | 48 to 58 | about 1.9 GB |
| sh17-yolov8s, PyTorch, eyewear check | 80 to 94 | 11 to 13 | about 1.9 GB |

In a live run on the same machine both models held the configured 10 checks a second, and the picture updated about 19 times a second. The eyewear check only costs time when someone wears eyewear; it adds about 600 MB of memory. Re-measure on your machine with `scripts/benchmark.py` (add `--format pt` for PyTorch, `--no-eyewear` to skip the check).

## Known limits

- Helmet and vest flags are less precise than with the previous default model (see the table), because SH17 has no "no helmet" or "no vest" class: a missing hard hat is inferred from not seeing one.
- Gloves are only judged when the hands are visible, and goggles only when the face is. That's deliberate, but it means a worker seen from behind is never flagged for goggles.
- About 10% of ordinary glasses still pass as goggles, mostly clear frames that look like safety glasses.
- Safety glasses worn on the forehead or on the hard hat count as worn.
- Workers are identified by a track number (T-1, T-2 …), not by name. If someone leaves the frame and comes back, they get a new number.
- The webcam page sends frames to the server, so it needs `localhost` or HTTPS.
- Not tested yet: the Intel iGPU and NVIDIA paths, a real RTSP camera, our own site footage, the target laptop itself, the `safetyvision-v2` model and the Docker build.

## Test videos and images

These public files were used for testing. They aren't stored in this repo.

- Construction-PPE dataset, Ultralytics, CC BY 4.0: accuracy for all four items.
- Open Images V7 validation and test photos with Glasses or Sunglasses boxes, Google, annotations CC BY 4.0 and photos CC BY 2.0: ordinary eyewear.
- `classroom.mp4`, `worker-zone-detection.mp4` and `head-pose-face-detection-male.mp4` / `-female.mp4` from [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0.
- `ppe-1.mp4`, `ppe-2.mp4` and `ppe-3.mp4` from [Vinayakmane47/PPE_detection_YOLO](https://github.com/Vinayakmane47/PPE_detection_YOLO) (no licence stated; used only for testing).
- `hardhat.mp4` from [snehilsanyal/Construction-Site-Safety-PPE-Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection) (no licence stated; used only for testing).

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a fake detector and a fake eyewear check, so they don't need the models. The one model test runs only after `weights download`.

| Path | What's there |
| --- | --- |
| `ppe_detection/detector.py` | Loads the YOLO model (PyTorch or OpenVINO) |
| `ppe_detection/safe_load.py` | Restricted loader for `.pt` weights |
| `ppe_detection/classes.py` | Maps model class names to items |
| `ppe_detection/association.py` | Matches each item box to a person and judges each item |
| `ppe_detection/eyewear.py` | The ordinary-glasses check |
| `ppe_detection/pipeline.py` | Per frame: detect, match, track people (ByteTrack), raise violations |
| `ppe_detection/violations.py` | Violation timing: minimum duration, gaps, cooldown |
| `ppe_detection/video.py`, `report/` | Recorded-video mode and the HTML/PDF/JSON report |
| `ppe_detection/live.py` | Camera mode: reader, analyser and display threads, reconnects, webhook |
| `ppe_detection/server/` | Web app |
| `scripts/eval_eyewear.py` | Ordinary glasses vs goggles test |
| `scripts/make_eyewear_prompts.py` | Rebuilds the eyewear check's text descriptions (needs `open_clip_torch`) |

## Licence

The Ultralytics YOLO library and these model weights are **AGPL-3.0**. The default `sh17-*` weights were also trained on the SH17 dataset, which is licensed **CC BY-NC-SA 4.0 (non-commercial)**. That's fine for internal use, testing and a demo. Anything sold to customers needs a licence decision first: an Ultralytics Enterprise licence and weights trained on data you're allowed to use commercially. See [NOTICE.md](NOTICE.md) for every dependency.
