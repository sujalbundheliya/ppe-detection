"""Settings: built-in defaults, merged with an optional YAML file and a few environment variables."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    weights: str = "auto"
    imgsz: int | None = None
    device: str = "auto"
    format: str = "auto"  # auto | openvino | torch
    conf: float = 0.25
    iou: float = 0.5
    # A second model whose boxes for ``helper_items`` are added to the main model's. "auto" uses
    # voxdroid-yolo26s (if downloaded) when the main model has no "no helmet"/"no vest" classes.
    helper_weights: str = "auto"
    helper_items: list[str] = field(default_factory=lambda: ["helmet", "vest"])


@dataclass
class Thresholds:
    person: float = 0.35
    # People below this confidence are tracked and drawn but not judged, so faint reflections in
    # glass and posters don't raise violations. Doesn't apply to people built around a "NO-" box.
    person_judge: float = 0.5
    positive: float = 0.35
    negative: float = 0.40


@dataclass
class EyewearConfig:
    enabled: bool = True
    threshold: float = 0.6  # share of CLIP's vote that must go to "safety eyewear"
    crop_padding: float = 0.2  # crop width = eyewear box +20%; the crop starts at the brow, so no hat
    recheck_s: float = 1.0  # reuse an answer for an overlapping box for this long
    weights: str = "clip-b32"


@dataclass
class ColourCheckConfig:
    """Recognise the exact PPE used at an event by its colour, where the detector is unsure.
    Colours are OpenCV HSV ranges [[h, s, v] low, [h, s, v] high] (h 0-180, s and v 0-255)."""

    enabled: bool = False
    # A "bare hand" box this much in glove colour is a gloved hand (default: orange nitrile palms;
    # bare skin under office light measured 0.00-0.10 of this orange, the gloves 0.13-0.45).
    glove_hsv: list[list[int]] = field(default_factory=lambda: [[3, 150, 120], [22, 255, 255]])
    glove_min_share: float = 0.12
    # A chest this much in vest colour is wearing the vest (default: fluorescent lime; measured
    # 0.11-0.36 with the vest on, 0.00-0.02 without).
    vest_hsv: list[list[int]] = field(default_factory=lambda: [[28, 90, 120], [55, 255, 255]])
    vest_min_share: float = 0.08


@dataclass
class PPEConfig:
    required: list[str] = field(default_factory=lambda: ["helmet", "vest", "gloves", "goggles"])
    thresholds: Thresholds = field(default_factory=Thresholds)
    absent_counts_as_missing: bool = True
    # Items judged only when the model sees the item, its "no-" class, or the body part it goes on
    # (a face for goggles, bare hands for gloves). A worker seen from behind isn't flagged for
    # goggles just because their eyes aren't visible.
    require_visible: list[str] = field(default_factory=lambda: ["gloves", "goggles"])
    min_person_height: int = 100
    # Judge a person only when their head is in view (a head, face, helmet or eyewear box on
    # them). Stops arms, hands and shoulders close to the lens being logged as workers, and a
    # head cut off by the top of the frame being logged as "no helmet". Best for close cameras.
    require_head: bool = False
    # A bare-hand box that overlaps a gloves box this much (share of the hand box) is a gloved
    # hand: SH17 often fires both on one glove. 0 = off.
    gloved_hand_overlap: float = 0.3
    # Once an item is seen worn on a person, count it as worn for this long even when the detector
    # loses it for a moment (it often does on a vest or helmet in single frames). 0 = off.
    worn_memory_s: float = 3.0
    # Run the detector a second time on a close crop of the person nearest the camera and add the
    # PPE it finds there. Gloves, a white helmet and a mesh vest are found far more often, at the
    # cost of a second model run per frame. Best for a close camera such as the booth.
    zoom_nearest: bool = False
    orphan_negatives_as_people: bool = True
    # Two person boxes that overlap this much (share of the smaller box) are one person; without
    # this a close-up face and the whole body become two workers with two violations. 0 = off.
    merge_person_overlap: float = 0.8
    # Areas of the picture where people are never judged (mirrors, glass, posters, a TV showing
    # the feed): [x1, y1, x2, y2] as shares of the frame width/height, e.g. [0.7, 0.3, 1.0, 1.0].
    # A person whose box centre falls inside is drawn grey and ignored.
    ignore_zones: list[list[float]] = field(default_factory=list)
    eyewear_check: EyewearConfig = field(default_factory=EyewearConfig)
    colour_check: ColourCheckConfig = field(default_factory=ColourCheckConfig)


@dataclass
class ViolationConfig:
    min_duration_s: float = 2.0
    gap_tolerance_s: float = 1.0
    clear_after_s: float = 3.0
    cooldown_s: float = 30.0
    lost_after_s: float = 3.0


@dataclass
class TrackingConfig:
    activation_threshold: float = 0.35
    high_conf_threshold: float = 0.5
    lost_buffer_s: float = 2.0
    # A new tracker number on someone who looks like a person not seen for at most this long
    # (similar size, clothes colours) keeps that person's number, so turning round doesn't start a
    # new violation. 0 = off. same_person_similarity: 0..1, higher = stricter.
    same_person_s: float = 0.0
    same_person_similarity: float = 0.75


@dataclass
class EvidenceConfig:
    crop_padding: float = 0.25
    jpeg_quality: int = 90


@dataclass
class VideoConfig:
    sample_fps: float = 5.0
    save_annotated_video: bool = True


@dataclass
class LiveConfig:
    source: str = "0"
    camera_name: str = "Camera 1"
    sample_fps: float = 10.0  # analysis rate cap; the model runs as fast as it can up to this
    display_fps: float = 20.0  # the picture is redrawn this often with the latest boxes
    capture_width: int = 1280  # asked of webcams; 0 = the camera's default
    capture_height: int = 720
    autostart: bool = False
    loop_file: bool = True
    webhook_url: str | None = None


@dataclass
class VoiceConfig:
    """Spoken warnings in live mode ("Please wear your helmet"). See README "Voice alerts"."""

    enabled: bool = False
    language: str = "rotate"  # rotate | gu | hi | en
    languages: list[str] = field(default_factory=lambda: ["gu", "hi", "en"])  # rotation order
    clips_dir: str = "voice_clips"  # WAV files: <clips_dir>/<language>/<clip>.wav
    muted: bool = False  # start muted (the TV banner still shows)
    pc_speaker: bool = True  # play on this computer's sound output (the TV over HDMI)
    camera_speaker: bool = False  # also play through the camera's speaker via go2rtc
    go2rtc_url: str | None = None  # e.g. http://127.0.0.1:1984
    go2rtc_stream: str = "camera"  # the stream's name in go2rtc.yaml
    largest_person_only: bool = True  # only speak to the person nearest the camera
    max_items: int = 2  # name at most this many items in one warning
    priority: list[str] = field(default_factory=lambda: ["helmet", "vest", "goggles", "gloves"])
    # Each person is warned once (and thanked at most once) while they stay in view. A person
    # who leaves and isn't seen for remember_s is forgotten: if they come back, they are new.
    remember_s: float = 6.0
    # A new track that looks this much like someone the tracker lost a moment ago (colours of
    # clothes, 0..1) is taken to be them, so a tracker number change doesn't repeat the warning.
    # Higher: fewer mix-ups between visitors in similar clothes, more repeats after a number change.
    same_person_similarity: float = 0.75
    repeat_after_s: float = 0.0  # remind a warned person still missing it after this long; 0 = never
    message_cooldown_s: float = 3.0  # a new person hears the sentence someone just heard after this long
    track_cooldown_s: float | None = None  # no longer used (replaced by one warning per person)
    # Items beyond max_items are said in a follow-up sentence this long after the previous one,
    # while the person is still missing them (so all four get named, two at a time).
    followup_s: float = 6.0
    thank_after_s: float = 1.5  # say "thank you" once a warned person is compliant this long
    gap_s: float = 0.5  # silence after each sentence


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    ppe: PPEConfig = field(default_factory=PPEConfig)
    violations: ViolationConfig = field(default_factory=ViolationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    output_dir: str = "outputs"
    server: ServerConfig = field(default_factory=ServerConfig)

    def copy(self) -> "Config":
        return copy.deepcopy(self)


def _apply(obj: Any, data: dict, path: str = "") -> None:
    if not isinstance(data, dict):
        raise ValueError(f"config section '{path or 'root'}' must be a mapping")
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown config key '{path}{key}'")
        current = getattr(obj, key)
        if is_dataclass(current):
            _apply(current, value or {}, f"{path}{key}.")
        else:
            setattr(obj, key, value)


ENV_OVERRIDES = {
    "PPE_WEIGHTS": ("model", "weights"),
    "PPE_DEVICE": ("model", "device"),
    "PPE_LIVE_SOURCE": ("live", "source"),
    "PPE_CAMERA_NAME": ("live", "camera_name"),
    "PPE_WEBHOOK_URL": ("live", "webhook_url"),
    "PPE_OUTPUT_DIR": (None, "output_dir"),
    "PPE_VOICE_CLIPS": ("voice", "clips_dir"),
    "PPE_GO2RTC_URL": ("voice", "go2rtc_url"),
}


def load_dotenv(path: str | os.PathLike = ".env") -> list[str]:
    """Copy KEY=VALUE lines from a .env file into os.environ. Variables already set win.

    Returns the names it set. A missing file is not an error.
    """
    p = Path(path)
    if not p.is_file():
        return []
    added = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            added.append(key)
    return added


def load_config(path: str | os.PathLike | None = None, env: dict | None = None) -> Config:
    """Build a Config from defaults, then the YAML file (if any), then environment variables."""
    env = os.environ if env is None else env
    cfg = Config()
    path = path or env.get("PPE_CONFIG")
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        _apply(cfg, data)
    for var, (section, key) in ENV_OVERRIDES.items():
        value = env.get(var)
        if value:
            setattr(getattr(cfg, section) if section else cfg, key, value)
    cfg.live.source = str(cfg.live.source)
    cfg.ppe.required = [str(x).strip().lower() for x in cfg.ppe.required]
    cfg.ppe.require_visible = [str(x).strip().lower() for x in cfg.ppe.require_visible]
    cfg.voice.language = str(cfg.voice.language).strip().lower()
    cfg.voice.languages = [str(x).strip().lower() for x in cfg.voice.languages]
    return cfg
