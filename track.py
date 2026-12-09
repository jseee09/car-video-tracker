"""Detect cars in a video and save the video with ByteTrack IDs."""

import argparse
import math
from contextlib import closing
from pathlib import Path


DEFAULT_WEIGHTS = "yolo11s.pt"
DEFAULT_SIZE = 960
DEFAULT_CONFIDENCE = 0.1
TRACKER_CONFIG = Path(__file__).with_name("traffic_tracker.yaml")


def write_tracking(source, output, weights, imgsz, confidence, device):
    """Write annotated frames and yield each one for a live preview."""
    import cv2
    from imageio_ffmpeg import write_frames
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
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not read the first frame of {source}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not read the video's frame rate.")
        height, width = frame.shape[:2]
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = write_frames(
            str(output), (width, height), pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
            fps=fps, codec="libx264", macro_block_size=1,
            output_params=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"],
        )
        writer.send(None)

        while ok:
            result = model.track(
                frame,
                persist=True,
                tracker=str(TRACKER_CONFIG),
                classes=classes,
                imgsz=imgsz,
                conf=confidence,
                device=device,
                verbose=False,
            )[0]
            ids = result.boxes.id if result.boxes is not None else None
            annotated = result.plot()
            writer.send(annotated.tobytes())
            yield annotated, fps, ids
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.close()
    if not output.is_file() or output.stat().st_size == 0:
        raise OSError("The MP4 encoder did not produce a video.")


def track_video(source, output, weights, imgsz, confidence, device):
    written = 0
    tracked_ids = set()
    with closing(write_tracking(source, output, weights, imgsz, confidence, device)) as frames:
        for _, _, ids in frames:
            written += 1
            if ids is not None:
                tracked_ids.update(int(value) for value in ids.tolist())
    return written, len(tracked_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Path to the input video")
    parser.add_argument("--output", type=Path, default=Path("outputs/tracked.mp4"))
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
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
