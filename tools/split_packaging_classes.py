"""Build the five-class dataset: split packaging_material back into inner_sleeve and outer_bag.

The prepared V2 and V4 datasets merge sleeves and bags into one class. Take 3 annotates the same
main-recording frames with separate sleeve and bag classes, so each main-recording box takes the
class of the Take 3 box it overlaps. In the three bag-label clips the only packaging box in every
image is the outer bag. Images, splits and pocket boxes are copied unchanged.

Run from the project root: python tools/split_packaging_classes.py
"""

import json
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_loader import read_annotations  # noqa: E402

EXPORTS = ROOT / "data" / "exports"  # CVAT exports (zip files). See data/README.md.
TAKE3 = EXPORTS / "ranim_detection_images take 3.zip"  # Separate Inner-sleeves and outer-bag classes.
TAKE4 = EXPORTS / "ranim_detection_images take4 .zip"  # Source of recording_01 in the prepared datasets.
PREPARED = (ROOT / "data" / "pocket_detection_v2" / "frames.zip", ROOT / "data" / "pocket_detection_v4" / "frames.zip")
OUTPUT = ROOT / "data" / "pocket_detection_v5"

NAMES = {0: "KSK", 1: "inner_sleeve", 2: "outer_bag", 3: "pocket_empty", 4: "pocket_with_label"}
OLD_TO_NEW = {0: 0, 2: 3, 3: 4}  # Old ids: 0 KSK, 1 packaging_material, 2 pocket_empty, 3 pocket_with_label.
BAG_ONLY_RECORDINGS = {"recording_02", "recording_03", "recording_04"}
MIN_MATCH_IOU = 0.1
SPLIT_FOLDERS = {"pocket_detection_v2": {"train": "train", "val": "val", "test": "test"},
                 "pocket_detection_v4": {"train": "train", "val": "pink_holdout"}}  # V4 validation was a holdout.
FRAME_SIZE = (1920, 1080)


def polygon_iou(a, b):
    a, b = (a * FRAME_SIZE).astype(np.float32), (b * FRAME_SIZE).astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return inter / union if union > 0 else 0.0


def main_recording_classes():
    """For each Take 4 frame, the new class of every packaging box in label-file order."""
    with ZipFile(TAKE3) as archive:
        names3 = yaml.safe_load(archive.read("data.yaml"))["names"]
        take3 = read_annotations(archive, names3)
    with ZipFile(TAKE4) as archive:
        names4 = yaml.safe_load(archive.read("data.yaml"))["names"]
        take4 = read_annotations(archive, names4)
    to_new = {"Inner-sleeves": 1, "outer-bag": 2}
    areas = {1: [], 2: []}
    decisions, unresolved, report = {}, [], Counter()
    for frame, (_, classes, corners) in take4.items():
        reference = [(to_new[names3[c]], box) for c, box in zip(*take3.get(frame, (None, [], []))[1:])
                     if names3[c] != "KSK"]
        chosen = []
        for cls, box in zip(classes, corners):
            if names4[cls] != "Inner-sleeves":
                continue
            iou, match = max(((polygon_iou(box, ref), new) for new, ref in reference), default=(0.0, None))
            if iou >= MIN_MATCH_IOU:
                chosen.append(match)
                areas[match].append(cv2.contourArea((box * FRAME_SIZE).astype(np.float32)))
                report["matched" if iou >= 0.5 else "weak_match"] += 1
            else:
                chosen.append(None)
                unresolved.append((frame, len(chosen) - 1, box))
        decisions[frame] = chosen
    # The few boxes without a Take 3 counterpart are decided by size: bags are much larger than sleeves.
    threshold = (np.median(areas[1]) * np.median(areas[2])) ** 0.5
    for frame, index, box in unresolved:
        bag = cv2.contourArea((box * FRAME_SIZE).astype(np.float32)) > threshold
        decisions[frame][index] = 2 if bag else 1
        report["by_size_bag" if bag else "by_size_sleeve"] += 1
    print(f"Main recording packaging boxes: {dict(report)}")
    return decisions


def relabel(text, recording, frame, main_classes):
    lines = [line.split() for line in text.splitlines() if line.strip()]
    packaging = [line for line in lines if line[0] == "1"]
    if recording in BAG_ONLY_RECORDINGS:
        if len(packaging) != 1:
            raise ValueError(f"{recording} frame {frame} has {len(packaging)} packaging boxes, expected one bag.")
        new_packaging = [2]
    else:
        new_packaging = list(main_classes[frame])
        if len(new_packaging) != len(packaging):
            raise ValueError(f"{recording} frame {frame}: label and Take 4 packaging boxes differ.")
    output = []
    for line in lines:
        cls = new_packaging.pop(0) if line[0] == "1" else OLD_TO_NEW[int(line[0])]
        output.append(" ".join([str(cls), *line[1:]]))
    return "\n".join(output) + "\n"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists. Delete it or choose another OUTPUT.")
    staging = OUTPUT.with_name(OUTPUT.name + ".partial")
    if staging.exists():
        raise FileExistsError(f"{staging} is left from an interrupted run. Delete it first.")
    main_classes = main_recording_classes()
    counts = {}
    for path in PREPARED:
        folders = SPLIT_FOLDERS[path.parent.name]
        with ZipFile(path) as archive:
            for member in archive.namelist():
                kind, split, recording, file = PurePosixPath(member).parts
                folder = folders[split]
                target = staging / kind / folder / recording / file
                target.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(member)
                if kind == "labels":
                    frame = int(PurePosixPath(file).stem.removeprefix("frame_"))
                    data = relabel(data.decode(), recording, frame, main_classes).encode()
                    counts.setdefault(folder, Counter()).update(
                        NAMES[int(line.split()[0])] for line in data.decode().splitlines())
                target.write_bytes(data)
        print(f"Copied {path.parent.name}", flush=True)

    dataset = {"path": str(OUTPUT), "train": "images/train", "val": "images/val", "test": "images/test",
               "names": NAMES}
    (staging / "data.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    holdout = {**dataset, "val": "images/pink_holdout"}
    (staging / "pink_holdout.yaml").write_text(yaml.safe_dump(holdout, sort_keys=False), encoding="utf-8")
    summary = {split: dict(sorted(counter.items())) for split, counter in counts.items()}
    (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    staging.rename(OUTPUT)
    print(json.dumps(summary, indent=2))
    print(f"Dataset written to {OUTPUT}")


if __name__ == "__main__":
    main()
