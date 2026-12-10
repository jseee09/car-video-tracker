# Shit Car Video Tracker

[Open the website](https://jseee09.github.io/car-video-tracker/), choose a video, and click **Track cars**. Watch boxes and IDs appear in the live preview, then replay or download the finished video. The preview can run slower than the original video on slower devices.

While the website is tracking your video:

- Click **Pause** to temporarily stop tracking. Click **Resume** to continue where you left off.
- Click **Finish here** to stop early and export the portion tracked so far. You can do this while tracking is running or paused, once the button is enabled.

GitHub Pages runs YOLO11n through ONNX Runtime in your browser. Your video stays on your device. The Python app uses YOLO11s and ByteTrack, processes every frame, and supports fine-tuning on the Kaggle dataset. Both versions export silent video. The website prefers MP4 and uses WebM if your browser cannot encode MP4.

## Run the Python version on Windows

1. Install Python 3.12 and open this folder in VS Code.
2. Run these commands in the PowerShell terminal.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

3. Open [http://127.0.0.1:5000](http://127.0.0.1:5000), choose a video and click **Track cars**. Keep the terminal open while the live preview runs and the download is prepared.

The first upload downloads the pretrained model. The page accepts MP4, MOV, AVI and MKV videos under 200 MB and downloads an H.264 MP4.

On macOS or Linux, use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## Optional training

Extract the [Kaggle dataset](https://www.kaggle.com/datasets/trainingdatapro/cars-video-object-tracking) into `data/raw` so it contains `annotations.xml` and `images/`. Then run the following with your virtual environment's Python.

```text
python prepare_dataset.py data/raw
python train.py
python track.py "traffic.mp4" --weights runs/car_detector/weights/best.pt
```

The training script prints the checkpoint path to pass after `--weights`. Both upload pages use their pretrained models. The command-line tracker saves its video to `outputs/tracked.mp4` by default.
