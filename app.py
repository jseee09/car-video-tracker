"""Run the car tracker in your browser."""

import base64
import json
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, Response, render_template, request, send_file

from track import (
    DEFAULT_CONFIDENCE, DEFAULT_SIZE, DEFAULT_WEIGHTS, track_video, write_tracking,
)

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
@app.post("/track/live")
def track_upload():
    upload = request.files.get("video")
    if not upload or not upload.filename:
        return "Choose a video first.", 400
    extension = Path(upload.filename).suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        return "Choose an MP4, MOV, AVI or MKV video.", 400

    live = request.path.endswith("/live")
    temp = TemporaryDirectory()
    folder = Path(temp.name)
    source = folder / f"input{extension}"
    result = folder / "tracked.mp4"
    try:
        upload.save(source)
        if live:
            response = Response(
                stream_tracking(source, result), mimetype="application/x-ndjson",
                headers={"Cache-Control": "no-store"},
            )
            response.call_on_close(temp.cleanup)
            return response
        track_video(source, result, DEFAULT_WEIGHTS, DEFAULT_SIZE, DEFAULT_CONFIDENCE, None)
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


def stream_tracking(source, result):
    """Stream preview frames first, then the finished video in bounded chunks."""
    import cv2

    def event(**values):
        return json.dumps(values) + "\n"

    try:
        started = time.monotonic()
        with closing(write_tracking(
            source, result, DEFAULT_WEIGHTS, DEFAULT_SIZE, DEFAULT_CONFIDENCE, None,
        )) as frames:
            next_preview = 0
            for index, (frame, fps, _) in enumerate(frames):
                timestamp = index / fps
                if timestamp < next_preview:
                    continue
                next_preview = timestamp + 0.1
                height, width = frame.shape[:2]
                if width > 800:
                    frame = cv2.resize(frame, (800, round(height * 800 / width)))
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ok:
                    delay = started + timestamp - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    yield event(preview=base64.b64encode(jpeg).decode("ascii"), time=round(timestamp, 1))

        yield event(exporting=True)
        with result.open("rb") as video:
            while chunk := video.read(256 * 1024):
                yield event(video=base64.b64encode(chunk).decode("ascii"))
        yield event(done=True)
    except (ValueError, OSError) as error:
        app.logger.warning("Could not process video: %s", error)
        yield event(error="Could not process this video. Try an MP4 encoded with H.264.")
    except Exception:
        app.logger.exception("Tracking failed")
        yield event(error="Tracking failed. Check the terminal for details.")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
