"""Run the car tracker in your browser."""

from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, render_template, request, send_file

from track import track_video

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


@app.get("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def video_too_large(_error):
    return "Choose a video under 200 MB.", 413


@app.post("/track")
def track_upload():
    upload = request.files.get("video")
    if not upload or not upload.filename:
        return "Choose a video first.", 400
    extension = Path(upload.filename).suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        return "Choose an MP4, MOV, AVI or MKV video.", 400

    temp = TemporaryDirectory()
    folder = Path(temp.name)
    source = folder / f"input{extension}"
    result = folder / "tracked.mp4"
    try:
        upload.save(source)
        track_video(source, result, "yolo11n.pt", 960, 0.15, None)
        response = send_file(result, as_attachment=True, download_name="tracked.mp4")
        response.direct_passthrough = False
        response.call_on_close(temp.cleanup)
        return response
    except (ValueError, OSError) as error:
        temp.cleanup()
        app.logger.warning("Could not process video: %s", error)
        return "Could not process this video. Try an MP4 encoded with H.264.", 422
    except Exception:
        temp.cleanup()
        raise


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
