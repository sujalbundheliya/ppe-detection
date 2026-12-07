"""Load third-party YOLO ``.pt`` weights without running code hidden in them.

A ``.pt`` file is a pickle, and an ordinary ``torch.load`` / ``YOLO("x.pt")`` can run any Python
the file's author put inside. These weights come from strangers' GitHub repos, so we never do
that. Instead we read the pickle's list of imports without executing anything, refuse the file if
it imports anything beyond torch / ultralytics / numpy building blocks, and then load it with
torch's restricted unpickler (``weights_only=True``) allowing exactly those classes.

ONNX and OpenVINO exports are not pickles, so they load the normal way.
"""

from __future__ import annotations

import importlib
import io
import pickletools
import zipfile
from pathlib import Path

ALLOWED_MODULE_PREFIXES = ("ultralytics.", "torch", "numpy", "collections")
SAFE_BUILTINS = {
    ("builtins", "set"): set,
    ("__builtin__", "set"): set,
    ("builtins", "getattr"): getattr,
}


class UnsafeWeightsError(ValueError):
    """The weights file imports something other than model building blocks."""


def pickle_imports(path: str | Path) -> set[tuple[str, str]]:
    """Every (module, name) the pickles inside a torch zip file import, read without unpickling."""
    found: set[tuple[str, str]] = set()
    with zipfile.ZipFile(path) as z:
        for member in z.namelist():
            if not member.endswith(".pkl"):
                continue
            strings: list[str] = []
            for op, arg, _ in pickletools.genops(io.BytesIO(z.read(member))):
                if isinstance(arg, str) and op.name.endswith(("UNICODE", "STRING")):
                    strings.append(arg)
                if op.name == "STACK_GLOBAL" and len(strings) >= 2:
                    found.add((strings[-2], strings[-1]))
                elif op.name in ("GLOBAL", "INST"):
                    mod, _, name = str(arg).partition(" ")
                    found.add((mod, name))
    return found


def _allowlist(path: str | Path) -> list:
    allowed = []
    for mod, name in sorted(pickle_imports(path)):
        if (mod, name) in SAFE_BUILTINS:
            allowed.append(SAFE_BUILTINS[(mod, name)])
            continue
        if not mod.startswith(ALLOWED_MODULE_PREFIXES):
            raise UnsafeWeightsError(f"{Path(path).name} imports {mod}.{name}; refusing to load it")
        if mod.startswith("torch._utils") or mod == "collections":
            continue  # torch's own unpickler handles these
        try:
            obj = importlib.import_module(mod)
            for part in name.split("."):
                obj = getattr(obj, part)
        except (ImportError, AttributeError) as e:
            raise UnsafeWeightsError(
                f"{Path(path).name} needs {mod}.{name}, which this ultralytics version lacks ({e})"
            ) from e
        allowed.append(obj)
    return allowed


def load_checkpoint(path: str | Path) -> dict:
    import torch

    allowed = _allowlist(path)
    with torch.serialization.safe_globals(allowed):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def load_yolo(path: str | Path):
    """An ``ultralytics.YOLO`` object built from ``path`` using the restricted loader."""
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.utils import callbacks

    ck = load_checkpoint(path)
    model = (ck.get("ema") or ck["model"]).float()
    args = ck.get("train_args") or {}
    args = args if isinstance(args, dict) else vars(args)
    model.args = {**DEFAULT_CFG_DICT, **{k: v for k, v in args.items() if k in DEFAULT_CFG_DICT}}
    model.pt_path = str(path)
    model.task = "detect"
    model = model.fuse().eval()

    yolo = YOLO.__new__(YOLO)
    torch.nn.Module.__init__(yolo)
    yolo.callbacks = callbacks.get_default_callbacks()
    yolo.predictor = yolo.trainer = yolo.metrics = yolo.session = None
    yolo.model, yolo.task, yolo.ckpt, yolo.cfg, yolo.ckpt_path = model, "detect", ck, None, str(path)
    yolo.overrides = {"task": "detect", "model": str(path)}
    yolo.model_name = str(path)
    return yolo
