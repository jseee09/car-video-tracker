"""Fine-tune YOLO11n on the converted car and minivan boxes."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/yolo/dataset.yaml"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default=None, help="Use cpu or a GPU index such as 0")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset config missing: {args.data}. Run prepare_dataset.py first.")
    if min(args.epochs, args.imgsz, args.batch) < 1:
        parser.error("Epochs, image size and batch size must be positive.")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=str(Path("runs").resolve()),
        name="car_detector",
    )
    print(f"Best checkpoint: {model.trainer.best}")


if __name__ == "__main__":
    main()
