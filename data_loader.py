"""Read CVAT exports and build chronological YOLO dataset splits."""

import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile

import cv2
import numpy as np

import config


POCKET_CLASSES = {
    0: "KSK",
    1: "packaging_material",
    2: "pocket_empty",
    3: "pocket_with_label",
}
POCKET_CLASS_IDS = {name.lower().replace("_", "-"): key for key, name in POCKET_CLASSES.items()}
POCKET_CLASS_IDS.update({"inner-sleeves": 1, "outer-bag": 1, "empty-pocket": 2})


def image_paths(entry, root):
    from ultralytics.data.utils import IMG_FORMATS

    path = (root / entry).resolve()
    if path.is_dir():
        images = [file.resolve() for file in path.rglob("*") if file.is_file() and file.suffix[1:].lower() in IMG_FORMATS]
    else:
        images = [(path.parent / line.strip()).resolve() for line in path.read_text().splitlines() if line.strip()]
    if not images:
        raise ValueError(f"No dataset images found in {path}.")
    return sorted(images, key=lambda image: (image.parent, int(image.stem.removeprefix("frame_"))))


def manifest_bytes(images):
    return "".join(f"{image}\n" for image in images).encode("utf-8")


def training_dataset_config(source, run_dir, stride):
    """Write per-run manifests while preserving the source validation and test membership."""
    import yaml

    if type(stride) is not int or stride < 1:
        raise ValueError("TRAIN_FRAME_STRIDE must be a positive integer.")
    dataset = yaml.safe_load(source.read_text(encoding="utf-8"))
    root = (source.parent / dataset.get("path", ".")).resolve()
    images = {split: image_paths(dataset[split], root) for split in ("train", "val", "test")}
    held_out = {split: manifest_bytes(images[split]) for split in ("val", "test")}
    directory = run_dir / "dataset"
    directory.mkdir()
    dataset["path"] = str(root)
    for split, paths in images.items():
        manifest = directory / f"{split}.txt"
        selected = paths[::stride] if split == "train" else paths
        manifest.write_bytes(manifest_bytes(selected))
        if split in held_out:
            assert manifest.read_bytes() == held_out[split], f"{split} changed under train stride {stride}"
        dataset[split] = str(manifest)
    resolved = directory / "data.yaml"
    resolved.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    return resolved


def dataset_config():
    """Return the YAML path used by Ultralytics to load the prepared dataset."""
    path = config.DATA_YAML
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Prepare the dataset with python data_loader.py.")
    if config.POCKET_RECORDINGS and (path.parent / "frames.zip").is_file():  # Unpacked datasets need no cache.
        if config.POCKET_BASE_DATASET:
            restore_pocket_cache(config.ROOT / config.POCKET_BASE_DATASET)
        restore_pocket_cache(path.parent)
    return path


def build_test_loader(validator, model, device, data_path):
    """Configure Ultralytics to read only test images and their labels."""
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(str(data_path), split="test")
    if model.names != data["names"]:
        raise ValueError("The checkpoint and test dataset have different class mappings.")
    validator.data = data
    validator.device = device
    validator.stride = int(model.stride.max())
    validator.names = model.names
    return validator.get_dataloader(data["test"], validator.args.batch)


def build_training_validation_loader(trainer, dataset_path, batch_size, rank, workers):
    """Use a separate worker budget for the training run's validation loader."""
    from ultralytics.data import build_dataloader
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    with torch_distributed_zero_first(rank):
        dataset = trainer.build_dataset(dataset_path, "val", batch_size)
    return build_dataloader(
        dataset, batch=batch_size, workers=workers, shuffle=False, rank=rank, device=trainer.device,
    )


def read_annotations(archive, names):
    """Read nonempty, four-corner labels keyed by original video frame."""
    samples = {}
    members = set(archive.namelist())
    for name in sorted(members):
        image = PurePosixPath(name)
        if image.parent != PurePosixPath("images/train") or image.suffix != ".png":
            continue
        label = f"labels/train/{image.stem}.txt"
        if label not in members:
            continue
        rows = [line.split() for line in archive.read(label).decode().splitlines() if line.strip()]
        if not rows:
            continue
        classes = [int(row[0]) for row in rows]
        if any(len(row) != 9 for row in rows) or any(cls not in names for cls in classes):
            raise ValueError(f"Invalid four-corner annotation in {label}.")
        corners = np.array([row[1:] for row in rows], dtype=float).reshape(-1, 4, 2)
        if not np.isfinite(corners).all():
            raise ValueError(f"Nonfinite coordinates in {label}.")
        frame = int(image.stem.removeprefix("frame_"))
        samples[frame] = (name, classes, corners)
    return samples


def assign_splits(frames):
    """Assign entire time blocks and use cumulative rounding for split counts."""
    ratios = (config.TRAIN_RATIO, config.VALIDATION_RATIO, config.TEST_RATIO)
    if min(ratios) <= 0 or not math.isclose(sum(ratios), 1.0):
        raise ValueError("Set positive train, validation and test ratios that sum to 1.")

    frames = sorted(frames)
    assignments = dict.fromkeys(frames, "train")
    previous = 0
    for start, stop in zip((0, *config.SECTION_ENDS), (*config.SECTION_ENDS, math.inf)):
        section = [frame for frame in frames if start <= frame < stop]
        end = previous + len(section)
        val_count = round(end * config.VALIDATION_RATIO) - round(previous * config.VALIDATION_RATIO)
        test_count = round(end * config.TEST_RATIO) - round(previous * config.TEST_RATIO)
        train_count = len(section) - val_count - test_count
        val_start = train_count // 3
        test_start = val_count + 2 * train_count // 3
        for frame in section[val_start:val_start + val_count]:
            assignments[frame] = "val"
        for frame in section[test_start:test_start + test_count]:
            assignments[frame] = "test"
        previous = end

    return assignments


def create_split_directories(root):
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)


def write_sample(archive, sample, root, split, recording=""):
    """Pad the image as needed and keep the original box angles."""
    name, classes, corners = sample
    encoded = np.frombuffer(archive.read(name), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {name}.")

    height, width = image.shape[:2]
    pixels = corners * [width, height]
    x_min, y_min = pixels.min(axis=(0, 1))
    x_max, y_max = pixels.max(axis=(0, 1))
    left = max(0, math.ceil(-x_min))
    top = max(0, math.ceil(-y_min))
    right = max(0, math.ceil(x_max - width))
    bottom = max(0, math.ceil(y_max - height))
    if any((left, top, right, bottom)):
        image = cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

    normalized = (pixels + [left, top]) / [image.shape[1], image.shape[0]]
    if not np.all((normalized >= 0) & (normalized <= 1)):
        raise ValueError(f"Invalid normalized coordinates for {name}.")
    stem = PurePosixPath(name).stem
    image_path = root / "images" / split / recording / f"{stem}.jpg"
    if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Cannot write {image_path}.")
    with (root / "labels" / split / recording / f"{stem}.txt").open("w", encoding="utf-8") as label:
        for cls, values in zip(classes, normalized.reshape(-1, 8)):
            coordinates = " ".join(f"{value:.8f}" for value in values)
            label.write(f"{cls} {coordinates}\n")


def write_dataset_config(root, names, image_root=None):
    import yaml

    # Relative split directories resolve from this YAML in Ultralytics.
    data = {"train": "images/train", "val": "images/val", "test": "images/test", "names": names}
    if image_root is not None:
        data["path"] = str(image_root)
    (root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def check_class_coverage(samples, assignments, names):
    for split in ("train", "val", "test"):
        classes = {cls for frame, group in assignments.items() if group == split for cls in samples[frame][1]}
        if classes != set(names):
            raise ValueError(f"The {split} split does not contain all classes. Check SECTION_ENDS in config.py.")


def in_frame_ranges(frame, ranges):
    return any(start <= frame <= end for start, end in ranges)


def pocket_samples(archive, recording):
    """Normalize class names and withhold uncertain pocket states."""
    import yaml

    original_names = yaml.safe_load(archive.read("data.yaml"))["names"]
    class_ids = {
        key: POCKET_CLASS_IDS[name.lower().replace("_", "-")] for key, name in original_names.items()
    }
    grouped = {split: [] for split in ("train", "val", "test")}
    removed = 0
    removed_empty = 0
    samples = read_annotations(archive, original_names)
    for frame, (name, classes, corners) in samples.items():
        held_out = [split for split in ("val", "test") if in_frame_ranges(frame, recording[split])]
        if len(held_out) > 1:
            raise ValueError(f"{recording['name']} frame {frame} is assigned to both validation and test.")
        split = held_out[0] if held_out else "train"
        mapped = [class_ids[key] for key in classes]
        uncertain_label = in_frame_ranges(frame, recording.get("uncertain_label_frames", ()))
        uncertain_empty = in_frame_ranges(frame, recording.get("uncertain_empty_frames", ()))
        if uncertain_label or uncertain_empty:
            keep = [(key != 3 or not uncertain_label) and (key != 2 or not uncertain_empty) for key in mapped]
            removed += mapped.count(3) if uncertain_label else 0
            removed_empty += mapped.count(2) if uncertain_empty else 0
            mapped = [key for key, use in zip(mapped, keep) if use]
            corners = corners[keep]
        if not mapped:
            raise ValueError(f"{recording['name']} frame {frame} needs a packaging or KSK annotation.")
        grouped[split].append((name, mapped, corners))
    images = sum(Path(name).parent.as_posix() == "images/train" and name.endswith(".png") for name in archive.namelist())
    source = {**recording, "archive": str(recording["archive"]), "image_count": images,
              "without_annotations": images - len(samples), "withheld_pocket_annotations": removed,
              "withheld_empty_pocket_annotations": removed_empty,
              "split_images": {split: len(entries) for split, entries in grouped.items()}}
    return grouped, source


def pocket_cache(destination):
    # An unpacked dataset would exceed this drive's remaining space due to 1 MiB allocations for small files.
    base = Path(gettempdir()) / f"ksk_training_{os.getuid()}"
    base.mkdir(mode=0o700, exist_ok=True)
    return base / destination.name


def held_out_archive_members(path):
    with ZipFile(path) as archive:
        return {item.filename: (item.CRC, item.file_size) for item in archive.infolist()
                if PurePosixPath(item.filename).parts[1] in ("val", "test")}


def restore_pocket_cache(directory):
    cache = pocket_cache(directory)
    if not cache.is_dir():
        with TemporaryDirectory(dir=cache.parent) as temp, ZipFile(directory / "frames.zip") as archive:
            archive.extractall(temp)
            Path(temp).rename(cache)
    return cache


def write_combined_pocket_config(base, extra_root, cache, staged, destination):
    """Reuse the original splits and append only the extra training images."""
    import yaml

    base_config = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
    base_root = restore_pocket_cache(base)
    train = image_paths(base_config["train"], base_root)
    train += [cache / path.relative_to(extra_root) for path in image_paths("images/train", extra_root)]
    (staged / "train.txt").write_bytes(manifest_bytes(train))
    dataset = {**base_config, "path": str(cache), "train": str(destination / "train.txt")}
    for split in ("val", "test"):
        dataset[split] = str(base_root / base_config[split])
    (staged / "data.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    holdout = {**dataset, "val": "images/val"}
    (staged / "pink_holdout.yaml").write_text(yaml.safe_dump(holdout, sort_keys=False), encoding="utf-8")


def prepare_pocket_dataset(destination):
    """Prepare the exports without treating identical frame numbers as the same image."""
    counts = {split: Counter() for split in ("train", "val", "test")}
    image_counts = Counter()
    sources = []
    cache = pocket_cache(destination)
    if cache.exists():
        raise FileExistsError(cache)
    with TemporaryDirectory(dir=cache.parent) as temp, TemporaryDirectory(dir=destination.parent) as output:
        root = Path(temp) / "dataset"
        stored = Path(output) / "dataset"
        stored.mkdir()
        create_split_directories(root)
        with ThreadPoolExecutor(max_workers=4) as workers:
            for recording in config.POCKET_RECORDINGS:
                identifier = recording["name"]
                with ZipFile(recording["archive"]) as archive:
                    grouped, source = pocket_samples(archive, recording)
                    sources.append(source)
                    for split, samples in grouped.items():
                        image_counts[split] += len(samples)
                        counts[split].update(key for _, classes, _ in samples for key in classes)
                        if not samples:
                            continue
                        for kind in ("images", "labels"):
                            (root / kind / split / identifier).mkdir()
                        save = partial(write_sample, archive, root=root, split=split, recording=identifier)
                        for _ in workers.map(save, samples):
                            pass
                print(f"Prepared {identifier}: {source['split_images']}", flush=True)
        summary = {
            "recordings": sources,
            "splits": {split: {"images": image_counts[split], "objects": {
                name: counter[key] for key, name in POCKET_CLASSES.items()
            }} for split, counter in counts.items()},
        }
        if config.POCKET_BASE_DATASET:
            base = config.ROOT / config.POCKET_BASE_DATASET
            write_combined_pocket_config(base, root, cache, stored, destination)
            base_summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
            summary["pink_holdout"] = summary["splits"]["val"]
            extra = summary["splits"]["train"]
            summary["splits"] = base_summary["splits"]
            summary["splits"]["train"]["images"] += extra["images"]
            for name, count in extra["objects"].items():
                summary["splits"]["train"]["objects"][name] += count
        else:
            for split in ("train", "val"):
                if set(counts[split]) != POCKET_CLASSES.keys():
                    raise ValueError(f"The {split} split needs an example of every pocket model class.")
            write_dataset_config(stored, POCKET_CLASSES, cache)
        (stored / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with ZipFile(stored / "frames.zip", "w") as archive:
            for entry in root.rglob("*"):
                if entry.is_file():
                    archive.write(entry, entry.relative_to(root))
        if config.COMPARISON_RUN and not config.POCKET_BASE_DATASET:
            baseline = config.ROOT / config.experiment_overrides(config.COMPARISON_RUN)["DATASET_DIR"] / "frames.zip"
            if held_out_archive_members(baseline) != held_out_archive_members(stored / "frames.zip"):
                raise ValueError("The prepared validation or test images or annotations differ from the baseline.")
        stored.rename(destination)
        root.rename(cache)
    print(json.dumps(summary["splits"], indent=2), flush=True)


def prepare_dataset():
    import yaml

    archive_path = config.DATASET_ARCHIVE
    destination = config.DATASET_DIR
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Set DATASET_DIR to a new location in config.py.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if config.POCKET_RECORDINGS:
        prepare_pocket_dataset(destination)
        return

    # Publish the dataset only after all images and labels have been written.
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=destination.parent) as temp:
        names = yaml.safe_load(archive.read("data.yaml"))["names"]
        samples = read_annotations(archive, names)
        assignments = assign_splits(samples)
        check_class_coverage(samples, assignments, names)
        root = Path(temp) / "dataset"
        create_split_directories(root)
        for frame, sample in samples.items():
            write_sample(archive, sample, root, assignments[frame])
        write_dataset_config(root, names)
        root.rename(destination)

    for split in ("train", "val", "test"):
        print(f"{split}: {sum(group == split for group in assignments.values()):,} images")


if __name__ == "__main__":
    prepare_dataset()
