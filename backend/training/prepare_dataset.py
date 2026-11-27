"""
Merge public / self-annotated datasets into backend/dataset in the project's
12-class YOLO taxonomy (see backend/services/taxonomy.py).

Why this exists: the detector can only be as good as its training data. The
original model was trained on 13 images. Use this script to add thousands.

Run from the project root. Examples
-----------------------------------
# 1) COCO-format dataset (e.g. TACO: images in data/, annotations.json)
python backend/training/prepare_dataset.py --source taco --format coco \
    --images path/to/TACO/data --ann path/to/TACO/data/annotations.json --dry-run
#    ...check the printed class mapping, then run again without --dry-run

# 2) A YOLO-format export (Roboflow, etc.): folder containing data.yaml + images/labels
python backend/training/prepare_dataset.py --source roboflow_river --format yolo --root path/to/export

# 3) Add water images that contain NO waste (reflections, waves, foam, boats).
#    These "background" images are what stops false positives on water.
python backend/training/prepare_dataset.py --source water_bg --format background --images path/to/empty_water

Override the automatic class mapping with --map mapping.yaml:
    "Some odd class": plastic_bottle
    "boat": null          # null = ignore this class
"""
import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import yaml

# import taxonomy without needing the backend package to be installed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.services.taxonomy import CLASSES, CLASS_TO_ID, map_source_class  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# (image_path, [(class_name, x_center, y_center, w, h) normalised])
Sample = Tuple[Path, List[Tuple[str, float, float, float, float]]]


# ----------------------------------------------------------------- readers
def read_coco(images_dir: Path, ann_file: Path) -> Iterator[Sample]:
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    per_image = defaultdict(list)
    for a in data["annotations"]:
        per_image[a["image_id"]].append(a)
    for im in data["images"]:
        path = images_dir / im["file_name"]
        if not path.exists():
            continue
        W, H = float(im["width"]), float(im["height"])
        boxes = []
        for a in per_image.get(im["id"], []):
            x, y, w, h = a["bbox"]
            x, y = max(0.0, x), max(0.0, y)
            w, h = min(w, W - x), min(h, H - y)
            if w < 2 or h < 2:
                continue
            boxes.append((cats[a["category_id"]], (x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
        yield path, boxes


def read_yolo(root: Path) -> Iterator[Sample]:
    cfg = next(iter(root.glob("data.y*ml")), None)
    if cfg is None:
        sys.exit(f"[error] no data.yaml found in {root}")
    names = yaml.safe_load(cfg.read_text())["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS):
        # .../images/<split>/x.jpg -> .../labels/<split>/x.txt
        parts = list(img.parts)
        if "images" not in parts:
            continue
        idx = len(parts) - 1 - parts[::-1].index("images")
        lab = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                f = line.split()
                if len(f) == 5:
                    boxes.append((names[int(f[0])], *map(float, f[1:])))
        yield img, boxes


def read_background(images_dir: Path) -> Iterator[Sample]:
    for img in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS):
        yield img, []


# ------------------------------------------------------------------- logic
def build_mapping(names: List[str], override: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    mapping = {}
    for n in names:
        if n in override:
            tgt = override[n]
        else:
            tgt = map_source_class(n)
        if tgt is not None and tgt not in CLASS_TO_ID:
            sys.exit(f"[error] mapping target '{tgt}' for '{n}' is not one of {CLASSES}")
        mapping[n] = tgt
    return mapping


def split_of(key: str, val: float, test: float) -> str:
    r = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10000 / 10000.0
    if r < test:
        return "test"
    if r < test + val:
        return "val"
    return "train"


def count_labels(out: Path) -> Dict[str, Counter]:
    stats = {}
    for split in ("train", "val", "test"):
        c = Counter()
        n_img = len(list((out / "images" / split).glob("*"))) if (out / "images" / split).exists() else 0
        for lab in (out / "labels" / split).glob("*.txt") if (out / "labels" / split).exists() else []:
            for line in lab.read_text().splitlines():
                if line.strip():
                    c[CLASSES[int(line.split()[0])]] += 1
        c["__images__"] = n_img
        stats[split] = c
    return stats


def print_stats(out: Path):
    stats = count_labels(out)
    print("\n" + "=" * 64)
    print(f"{'class':26s}{'train':>8s}{'val':>8s}{'test':>8s}")
    print("-" * 64)
    for cls in CLASSES:
        print(f"{cls:26s}{stats['train'][cls]:>8d}{stats['val'][cls]:>8d}{stats['test'][cls]:>8d}")
    print("-" * 64)
    print(f"{'images':26s}{stats['train']['__images__']:>8d}{stats['val']['__images__']:>8d}{stats['test']['__images__']:>8d}")
    print("=" * 64)
    weak = [c for c in CLASSES if stats["train"][c] < 100]
    if weak:
        print("[warn] classes with < 100 training instances (expect poor accuracy):")
        print("       " + ", ".join(f"{c} ({stats['train'][c]})" for c in weak))
    if stats["train"]["__images__"] < 1000:
        print(f"[warn] only {stats['train']['__images__']} training images. Aim for 2,000+ for a usable model.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="short dataset tag, used as file-name prefix")
    ap.add_argument("--format", required=True, choices=["coco", "yolo", "background"])
    ap.add_argument("--images", type=Path, help="image folder (coco / background)")
    ap.add_argument("--ann", type=Path, help="COCO annotations .json")
    ap.add_argument("--root", type=Path, help="dataset root (yolo)")
    ap.add_argument("--map", type=Path, help="optional YAML: source class -> taxonomy class (or null)")
    ap.add_argument("--out", type=Path, default=Path("backend/dataset"))
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--dry-run", action="store_true", help="only print the class mapping and counts")
    args = ap.parse_args()

    if args.format == "coco":
        if not (args.images and args.ann):
            sys.exit("[error] --format coco needs --images and --ann")
        samples = list(read_coco(args.images, args.ann))
    elif args.format == "yolo":
        if not args.root:
            sys.exit("[error] --format yolo needs --root")
        samples = list(read_yolo(args.root))
    else:
        if not args.images:
            sys.exit("[error] --format background needs --images")
        samples = list(read_background(args.images))

    override = yaml.safe_load(args.map.read_text()) if args.map else {}
    src_names = sorted({b[0] for _, boxes in samples for b in boxes})
    mapping = build_mapping(src_names, override or {})

    if src_names:
        print("\nClass mapping (source -> taxonomy)   [REVIEW THIS]")
        print("-" * 64)
        src_count = Counter(b[0] for _, boxes in samples for b in boxes)
        for n in src_names:
            print(f"  {n:34s} -> {mapping[n] or '(ignored)':26s} x{src_count[n]}")
    print(f"\nImages found: {len(samples)}")

    if args.dry_run:
        print("[dry-run] nothing written.")
        return

    written = Counter()
    for img, boxes in samples:
        keep = [(CLASS_TO_ID[mapping[n]], x, y, w, h) for n, x, y, w, h in boxes if mapping.get(n)]
        if boxes and not keep:       # image only had ignored classes -> would teach the model "no waste"
            continue
        split = split_of(f"{args.source}:{img.stem}", args.val, args.test)
        name = f"{args.source}_{img.stem}"
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, args.out / "images" / split / f"{name}{img.suffix.lower()}")
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in keep]
        (args.out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        written[split] += 1

    print(f"\nWrote images -> train: {written['train']}  val: {written['val']}  test: {written['test']}")
    print_stats(args.out)


if __name__ == "__main__":
    main()
