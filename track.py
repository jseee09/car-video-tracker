"""Detect cars in a video and save the video with ByteTrack IDs."""

import argparse
import math
from pathlib import Path


def track_video(source, output, weights, imgsz, confidence, device):
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights)
    classes = [
        class_id for class_id, name in model.names.items()
        if name.lower() in {"car", "minivan"}
    ]
    if not classes:
        raise ValueError("The model needs a class named car or minivan.")

    capture = cv2.VideoCapture(str(source))
    writer = None
    written = 0
    tracked_ids = set()
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not read the first frame of {source}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not read the video's frame rate.")
        height, width = frame.shape[:2]
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise ValueError(f"Could not open the MP4 writer for {output}.")

        while ok:
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=classes,
                imgsz=imgsz,
                conf=confidence,
                device=device,
                verbose=False,
            )[0]
            if result.boxes is not None and result.boxes.id is not None:
                tracked_ids.update(int(value) for value in result.boxes.id.tolist())
            writer.write(result.plot())
            written += 1
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    return written, len(tracked_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Path to the input video")
    parser.add_argument("--output", type=Path, default=Path("outputs/tracked.mp4"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--device", default=None, help="Use cpu or a GPU index such as 0")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video file missing: {args.video}")
    if args.output.suffix.lower() != ".mp4":
        parser.error("Choose an output filename ending in .mp4.")
    if args.video.resolve() == args.output.resolve() or args.output.exists():
        parser.error("Choose a new output path so existing files stay intact.")
    if not 0 < args.conf <= 1 or args.imgsz < 1:
        parser.error("Use confidence in (0, 1] and a positive image size.")

    try:
        frames, tracks = track_video(
            args.video, args.output, args.weights, args.imgsz, args.conf, args.device
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Tracking failed: {error}\n")
    print(f"Saved {frames} frames with {tracks} distinct track IDs to {args.output}")


if __name__ == "__main__":
    main()
