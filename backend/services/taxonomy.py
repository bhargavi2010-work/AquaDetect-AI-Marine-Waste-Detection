"""
Single source of truth for the waste taxonomy.

The detector predicts one *item type* per box (e.g. ``plastic_bottle``).
The *material category* (Plastic / Glass / Metal / Organic / Paper / Other)
is derived from the item type, so the two can never disagree.

IMPORTANT: class order = class id in the YOLO model. The first six ids are
identical to the original 6-class model, so older weights keep working.
Keep this list in sync with ``backend/dataset/data.yaml``.
"""
import re
from typing import Dict, List, Optional

# (class name, material category)  -- order defines the class id
CLASS_TABLE = [
    ("plastic_bottle",          "Plastic Waste"),   # 0
    ("plastic_bag",             "Plastic Waste"),   # 1
    ("food_wrapper",            "Plastic Waste"),   # 2
    ("plastic_container",       "Plastic Waste"),   # 3  cups, boxes, trays, styrofoam
    ("fishing_related_plastic", "Plastic Waste"),   # 4  nets, ropes, floats
    ("other_plastic_waste",     "Plastic Waste"),   # 5  caps, straws, fragments
    ("glass_bottle",            "Glass Waste"),     # 6
    ("metal_can",               "Metal Waste"),     # 7
    ("other_metal_waste",       "Metal Waste"),     # 8  foil, scrap, metal lids
    ("organic_waste",           "Organic Waste"),   # 9  food scraps, fruit peel
    ("paper_cardboard",         "Paper Waste"),     # 10
    ("other_waste",             "Other Waste"),     # 11
]

CLASSES: List[str] = [c for c, _ in CLASS_TABLE]
CLASS_TO_ID: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
WASTE_CATEGORY_MAP: Dict[str, str] = dict(CLASS_TABLE)

# Generic COCO classes that are plausible floating litter. Only used when the
# custom model is missing and the generic COCO model is the fallback.
COCO_FALLBACK_MAP: Dict[str, str] = {
    "bottle": "plastic_bottle",
    "cup": "plastic_container",
    "bowl": "plastic_container",
    "wine glass": "glass_bottle",
    "banana": "organic_waste",
    "apple": "organic_waste",
    "orange": "organic_waste",
}


def category_for(class_name: str) -> str:
    return WASTE_CATEGORY_MAP.get(class_name, "Other Waste")


# --------------------------------------------------------------------------
# Keyword mapping used by the dataset builder to translate *any* public
# dataset's class names (TACO, TrashCan, Roboflow exports ...) into the
# taxonomy above. Order matters: first matching rule wins.
# Returns None when the source class is not waste (boat, person, water ...).
# --------------------------------------------------------------------------
def _has(text: str, *words: str) -> bool:
    return any(re.search(rf"\b{re.escape(w)}", text) for w in words)


def map_source_class(raw_name: str) -> Optional[str]:
    t = re.sub(r"[_\-/]+", " ", raw_name.lower()).strip()

    if _has(t, "glass", "jar"):
        return "glass_bottle"
    if _has(t, "paper", "cardboard", "carton", "newspaper", "tissue", "napkin"):
        return "paper_cardboard"
    if _has(t, "metal", "aluminium", "aluminum", "steel", "scrap", "pop tab") or re.search(r"\b(can|cans|tin)\b", t):
        if re.search(r"\b(can|cans|tin)\b", t) and not _has(t, "foil", "lid", "cap"):
            return "metal_can"
        return "other_metal_waste"
    if _has(t, "fishing", "net", "rope", "buoy", "ghost") or re.search(r"\bfloats?\b", t):
        return "fishing_related_plastic"
    if _has(t, "cap", "lid", "straw", "cutlery", "fragment", "piece", "pellet"):
        return "other_plastic_waste"
    if _has(t, "bottle"):
        return "plastic_bottle"
    if _has(t, "bag", "film", "sheet", "sack"):
        return "plastic_bag"
    if _has(t, "wrapper", "wrapping", "packet", "sachet", "crisp", "snack", "blister", "pouch"):
        return "food_wrapper"
    if _has(t, "cup", "container", "box", "tray", "tub", "styrofoam", "polystyrene", "foam", "tupperware", "plate"):
        return "plastic_container"
    if _has(t, "food", "fruit", "vegetable", "peel", "organic", "banana", "bio", "leftover"):
        return "organic_waste"
    if _has(t, "plastic", "polythene", "polyethylene"):
        return "other_plastic_waste"
    if _has(t, "waste", "trash", "garbage", "litter", "debris", "rubbish", "cigarette", "tire", "tyre", "shoe", "cloth", "textile", "rubber"):
        return "other_waste"
    return None
