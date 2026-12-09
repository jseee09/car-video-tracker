"""Convert the Kaggle CVAT video annotations to a YOLO detection dataset."""

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = {"car": 0, "minivan": 1}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_annotations(xml_path):
    root = ET.parse(xml_path).getroot()
    size = root.find("meta/task/original_size")
    if size is None:
        raise ValueError("CVAT video XML is missing the original frame size.")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    if width < 1 or height < 1:
        raise ValueError("The annotated frame dimensions must be positive.")

    labels = defaultdict(list)
    annotated_indices = set()
    for track in root.findall("track"):
        class_id = CLASSES.get(track.get("label", "").strip().lower())
        if class_id is None:
            continue
        for box in track.findall("box"):
            index = int(box.attrib["frame"])
            annotated_indices.add(index)
            if box.get("outside") == "1":
                continue
            left = max(0, float(box.attrib["xtl"]))
            top = max(0, float(box.attrib["ytl"]))
            right = min(width, float(box.attrib["xbr"]))
            bottom = min(height, float(box.attrib["ybr"]))
            if right <= left or bottom <= top:
                continue

            centre_x = (left + right) / (2 * width)
            centre_y = (top + bottom) / (2 * height)
            box_width = (right - left) / width
            box_height = (bottom - top) / height
            labels[index].append(
                f"{class_id} {centre_x:.8f} {centre_y:.8f} "
                f"{box_width:.8f} {box_height:.8f}"
            )

    if not labels:
        raise ValueError("No visible car or minivan boxes found in the CVAT XML.")
    return labels, max(annotated_indices)


def find_frames(images_dir):
    frames = {}
    for path in sorted(images_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = re.search(r"\d+$", path.stem)
        if match is None:
            raise ValueError(f"Image name has no frame number: {path.name}")
        index = int(match.group())
        if index in frames:
            raise ValueError(f"Multiple images match frame {index}.")
        frames[index] = path
    if not frames:
        raise ValueError(f"No numbered images found in {images_dir}.")
    return frames


def prepare_dataset(source, output, val_fraction, gap):
    if not 0 < val_fraction < 1 or gap < 0:
        raise ValueError("Use a validation fraction between 0 and 1 and a nonnegative gap.")
    labels, last_annotated = read_annotations(source / "annotations.xml")
    frames = find_frames(source / "images")
    indices = sorted(index for index in frames if index <= last_annotated)
    validation_count = max(1, round(len(indices) * val_fraction))
    if len(indices) <= validation_count:
        raise ValueError("At least two annotated-range frames are required.")

    val_indices = indices[-validation_count:]
    train_indices = [index for index in indices if index < val_indices[0] - gap]
    splits = {"train": train_indices, "val": val_indices}
    for split, selected in splits.items():
        if not any(labels.get(index) for index in selected):
            raise ValueError(f"The {split} split has no labelled cars or minivans. Check frame names or adjust --val-fraction and --gap.")

    output.mkdir(parents=True)
    for split, selected in splits.items():
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        counts = Counter()
        for index in selected:
            image = frames[index]
            shutil.copyfile(image, image_dir / image.name)
            rows = labels.get(index, [])
            counts.update(int(row.split()[0]) for row in rows)
            (label_dir / f"{image.stem}.txt").write_text(
                "".join(f"{row}\n" for row in rows), encoding="utf-8"
            )
        print(f"{split}: {len(selected)} frames, " + ", ".join(
            f"{counts[class_id]} {name} boxes" for name, class_id in CLASSES.items()
        ))

    config = output / "dataset.yaml"
    # An absolute path lets training locate the images from any working directory.
    config.write_text(
        f"path: {json.dumps(output.resolve().as_posix(), ensure_ascii=False)}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        + "".join(f"  {class_id}: {name}\n" for name, class_id in CLASSES.items()),
        encoding="utf-8",
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted folder with annotations.xml and images/")
    parser.add_argument("--output", type=Path, default=Path("data/yolo"), help="New output directory")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--gap", type=int, default=10, help="Frame gap before validation")
    args = parser.parse_args()

    try:
        config = prepare_dataset(args.source, args.output, args.val_fraction, args.gap)
    except (OSError, ValueError, KeyError, ET.ParseError) as error:
        parser.exit(1, f"Dataset preparation failed: {error}\n")
    print(f"Dataset ready: {config}")


if __name__ == "__main__":
    main()
