"""Command line: `python -m ppe_detection <command> ...`"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from .config import load_config, load_dotenv


def _cmd_video(a) -> int:
    from .video import process_video

    cfg = load_config(a.config)
    if a.weights:
        cfg.model.weights = a.weights
    if a.device:
        cfg.model.device = a.device
    if a.sample_fps:
        cfg.video.sample_fps = a.sample_fps
    if a.no_video:
        cfg.video.save_annotated_video = False
    start = datetime.fromisoformat(a.start_time) if a.start_time else None
    src = Path(a.input)
    out = Path(a.out) if a.out else Path(cfg.output_dir) / "videos" / f"{src.stem}-{datetime.now():%Y%m%d-%H%M%S}"

    last = [-1]

    def progress(p: float) -> None:
        pct = int(p * 100)
        if pct // 5 != last[0] // 5:
            print(f"\r{pct:3d}%", end="", file=sys.stderr, flush=True)
            last[0] = pct

    r = process_video(src, cfg, out, start_time=start, progress=progress)
    print(file=sys.stderr)
    s = r.summary
    print(f"{s['violations_total']} violations, {s['people_tracked']} people tracked, "
          f"{s['frames_analysed']} frames in {s['processing_s']} s ({s['processing_fps']} fps)")
    print(f"Report: {r.report_html}\nPDF:    {r.report_pdf}\nJSON:   {r.report_json}")
    if r.annotated_video:
        print(f"Video:  {r.annotated_video}")
    return 0


def _cmd_live(a) -> int:
    from .live import run_window

    cfg = load_config(a.config)
    if a.source is not None:
        cfg.live.source = a.source
    if a.weights:
        cfg.model.weights = a.weights
    if a.device:
        cfg.model.device = a.device
    _apply_voice(cfg, a)
    return run_window(cfg, show=not a.headless)


def _apply_voice(cfg, a) -> None:
    if getattr(a, "voice", False):
        cfg.voice.enabled = True
    if getattr(a, "voice_lang", None):
        cfg.voice.language = a.voice_lang


def _cmd_serve(a) -> int:
    import uvicorn

    from .server.app import create_app

    cfg = load_config(a.config)
    if a.live_source is not None:
        if str(a.live_source) != str(cfg.live.source):
            from .live import source_label

            # The configured camera name (e.g. PPE_CAMERA_NAME in .env) is that camera's, not this one's.
            cfg.live.camera_name = source_label(a.live_source)
        cfg.live.source = str(a.live_source)
        cfg.live.autostart = True
    _apply_voice(cfg, a)
    host = a.host or cfg.server.host
    port = a.port or cfg.server.port
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info")
    return 0


def _cmd_weights(a) -> int:
    from .detector import Detector
    from .weights import CLIP, DEFAULT, KNOWN, download, export, models_dir

    HELPER = Detector.HELPER_AUTO  # helmet/vest helper for the default model
    if a.action == "list":
        for w in [*KNOWN.values(), CLIP]:
            have = (models_dir() / w.filename).exists()
            print(f"{'*' if have else ' '} {w.alias:18s} {w.imgsz:4d}px  {w.description}")
        print(f"\n* = downloaded into {models_dir()}")
        return 0
    if a.action == "export":
        names = a.names or [DEFAULT, HELPER]  # the helper model runs on every frame too
        for n in names:
            print(f"{n}: {export(n, a.format, a.imgsz)}")
        return 0
    names = [*KNOWN, CLIP.alias] if a.all else (a.names or [DEFAULT, HELPER, CLIP.alias])
    failed = 0
    for n in names:
        if n not in KNOWN and n != CLIP.alias:
            print(f"unknown weights '{n}'. Choose from: {', '.join([*KNOWN, CLIP.alias])}", file=sys.stderr)
            return 2
        try:
            print(f"{n}: {download(n, force=a.force)}")
        except Exception as e:  # noqa: BLE001
            print(f"{n}: download failed: {e}", file=sys.stderr)
            failed += 1
    return 1 if failed == len(names) else 0


def _cmd_evaluate(a) -> int:
    from .evaluate import main as eval_main

    return eval_main(a)


def _voice_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--voice", action="store_true", help="speak warnings (see README 'Voice alerts')")
    p.add_argument("--voice-lang", choices=["rotate", "gu", "hi", "en"],
                   help="language of spoken warnings (default: rotate through gu, hi, en)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ppe_detection", description="VZON.AI PPE detection for live and recorded video (powered by Navisafe)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("video", help="analyse a recorded video and write an HTML + PDF report")
    v.add_argument("input")
    v.add_argument("--out", help="output folder (default outputs/videos/<name>-<time>)")
    v.add_argument("--config")
    v.add_argument("--weights")
    v.add_argument("--device")
    v.add_argument("--sample-fps", type=float)
    v.add_argument("--start-time", help="when the recording started, e.g. 2026-11-30T09:00:00")
    v.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    v.set_defaults(fn=_cmd_video)

    lv = sub.add_parser("live", help="watch a webcam, video file or RTSP stream in a window")
    lv.add_argument("--source", help='webcam index ("0"), file path or rtsp:// URL')
    lv.add_argument("--config")
    lv.add_argument("--weights")
    lv.add_argument("--device")
    lv.add_argument("--headless", action="store_true", help="no window; just log violations")
    _voice_args(lv)
    lv.set_defaults(fn=_cmd_live)

    s = sub.add_parser("serve", help="web app: upload videos, watch the live camera")
    s.add_argument("--config")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--live-source", help="start live monitoring on this source")
    _voice_args(s)
    s.set_defaults(fn=_cmd_serve)

    w = sub.add_parser("weights", help="list, download or export pretrained weights")
    w.add_argument("action", choices=["list", "download", "export"])
    w.add_argument("names", nargs="*")
    w.add_argument("--format", default="openvino", choices=["openvino", "onnx"],
                   help="export format (openvino is 2-3x faster on Intel CPUs)")
    w.add_argument("--imgsz", type=int, help="export image size (default: the model's own)")
    w.add_argument("--all", action="store_true", help="download every known model")
    w.add_argument("--force", action="store_true")
    w.set_defaults(fn=_cmd_weights)

    ev = sub.add_parser("evaluate", help="accuracy on a labelled YOLO-format PPE dataset")
    ev.add_argument("--data", required=True, help="dataset folder with data.yaml, images/, labels/")
    ev.add_argument("--split", default="val")
    ev.add_argument("--weights", nargs="+", default=["auto"])
    ev.add_argument("--imgsz", type=int, nargs="+")
    ev.add_argument("--device")
    ev.add_argument("--config")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--json")
    ev.add_argument("--markdown")
    ev.set_defaults(fn=_cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    loaded = load_dotenv()
    if loaded:
        logging.getLogger(__name__).info("loaded from .env: %s", ", ".join(loaded))
    return a.fn(a)
