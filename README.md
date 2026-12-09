# Shit Car Video Tracker

[Open the website](https://jseee09.github.io/car-video-tracker/), choose a video, and click **Track cars**. When it finishes, preview or download the tracked video. The site uses TensorFlow.js to detect cars in your browser. Your video stays on your device. The download is silent.

The Python version below uses YOLO11n and ByteTrack and supports training with the Kaggle dataset.

## Run the Python version on Windows

1. Install Python 3.12 and open this folder in VS Code.
2. Run these commands in the PowerShell terminal.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

3. Open [http://127.0.0.1:5000](http://127.0.0.1:5000), choose a video and click **Track cars**. Keep the terminal open until your download finishes.

The first upload downloads the pretrained model. The page runs on your computer and accepts MP4, MOV, AVI and MKV videos under 200 MB. The downloaded video is silent.

On macOS or Linux, use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## Optional training

Extract the [Kaggle dataset](https://www.kaggle.com/datasets/trainingdatapro/cars-video-object-tracking) into `data/raw` so it contains `annotations.xml` and `images/`. Then run the following with your virtual environment's Python.

```text
python prepare_dataset.py data/raw
python train.py
python track.py "traffic.mp4" --weights runs/car_detector/weights/best.pt
```

The training script prints the checkpoint path to pass after `--weights`. The browser page uses the pretrained model. The command-line tracker saves its video to `outputs/tracked.mp4` by default.
