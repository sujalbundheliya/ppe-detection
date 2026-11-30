"""Map each model's own class names onto common roles: a person, or a PPE item worn / not worn.

Different pretrained models name the same thing differently ("Hardhat", "helmet", "hard_hat",
"NO-Hardhat", "no_helmet" ...). Everything downstream works on the canonical item names below,
so a model can be swapped without touching the rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Canonical PPE items and the (normalised) class names that mean them.
ITEM_SYNONYMS: dict[str, set[str]] = {
    "helmet": {"hardhat", "hardhats", "helmet", "helmets", "safetyhelmet"},
    "vest": {"safetyvest", "vest", "vests", "reflectivevest", "hivis", "highvis", "safetyjacket"},
    "gloves": {"gloves", "glove", "safetygloves"},
    "goggles": {"goggles", "goggle", "glasses", "glass", "safetyglasses", "eyeprotection"},
    "mask": {"mask", "masks", "facemask", "respirator"},
    "harness": {"harness", "safetyharness"},
    "boots": {"boots", "boot", "safetyboots", "safetyshoe", "safetyshoes", "shoes", "shoe"},
    "ear_protection": {"earprotection", "earmuffs", "earmuff", "earplugs"},
}
PERSON_NAMES = {"person", "people", "worker", "workers", "human"}

ITEM_LABELS = {
    "helmet": "Helmet",
    "vest": "Safety vest",
    "gloves": "Gloves",
    "goggles": "Goggles",
    "mask": "Mask",
    "harness": "Harness",
    "boots": "Safety boots",
    "ear_protection": "Ear protection",
}

# Where on the body each item is expected, as a share of the person box height
# (0 = top of the box, 1 = bottom). A PPE box counts for a person only if its centre falls here.
ITEM_REGIONS: dict[str, tuple[float, float]] = {
    "helmet": (-0.15, 0.40),
    "goggles": (-0.10, 0.40),
    "mask": (-0.10, 0.45),
    "ear_protection": (-0.10, 0.40),
    "vest": (0.10, 0.85),
    "harness": (0.05, 0.85),
    "gloves": (0.15, 1.05),
    "boots": (0.55, 1.15),
}

POSITIVE = "positive"
NEGATIVE = "negative"
PERSON = "person"


def normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


@dataclass(frozen=True)
class ClassRole:
    role: str  # "person" | "positive" | "negative"
    item: str | None = None


def role_for(name: str) -> ClassRole | None:
    """Return what a model class means, or None if it's irrelevant (cones, vehicles ...)."""
    key = normalise(name)
    if key in PERSON_NAMES:
        return ClassRole(PERSON)
    for item, names in ITEM_SYNONYMS.items():
        if key in names:
            return ClassRole(POSITIVE, item)
    for prefix in ("no", "without", "missing"):
        if key.startswith(prefix):
            rest = key[len(prefix):]
            for item, names in ITEM_SYNONYMS.items():
                if rest in names:
                    return ClassRole(NEGATIVE, item)
    return None


@dataclass
class ClassMap:
    """Roles for one loaded model, indexed by its class id."""

    names: dict[int, str]
    roles: dict[int, ClassRole]

    @classmethod
    def from_names(cls, names: dict[int, str]) -> "ClassMap":
        roles = {}
        for cid, name in names.items():
            r = role_for(name)
            if r is not None:
                roles[int(cid)] = r
        return cls(names={int(k): v for k, v in names.items()}, roles=roles)

    @property
    def has_person(self) -> bool:
        return any(r.role == PERSON for r in self.roles.values())

    def detectable_items(self) -> set[str]:
        return {r.item for r in self.roles.values() if r.item}

    def items_with_negative(self) -> set[str]:
        return {r.item for r in self.roles.values() if r.role == NEGATIVE}
