import { isCameraCut, linkDetections, loadDetector } from "./browser-detector.js?v=camera-cuts";

const form = document.querySelector("form");
const input = document.querySelector("#video");
const submit = form.querySelector("button");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
const download = document.querySelector("#download");
const preview = document.querySelector("#preview");
const controls = document.querySelector("#tracking-controls");
const pause = document.querySelector("#pause");
const finish = document.querySelector("#finish");
const sampleRate = 10;
let resultUrl;
let model;
let paused = false;
let finishRequested = false;
let resumeTracking;
let trackingStatus;

pause.addEventListener("click", () => {
    paused = !paused;
    pause.textContent = paused ? "Resume" : "Pause";
    status.textContent = paused ? "Tracking paused." : trackingStatus;
    if (!paused) resumeTracking?.();
});

finish.addEventListener("click", () => {
    finishRequested = true;
    pause.disabled = finish.disabled = true;
    status.textContent = "Preparing the tracked section…";
    resumeTracking?.();
});

async function waitWhilePaused() {
    while (paused && !finishRequested) {
        await new Promise(resolve => { resumeTracking = resolve; });
    }
    resumeTracking = undefined;
}

function waitForVideo(video, event, message) {
    return new Promise((resolve, reject) => {
        function finish(error) {
            video.removeEventListener(event, onReady);
            video.removeEventListener("error", onError);
            if (error) reject(new Error(message));
            else resolve();
        }
        const onReady = () => finish(false);
        const onError = () => finish(true);
        video.addEventListener(event, onReady, { once: true });
        video.addEventListener("error", onError, { once: true });
    });
}

async function seek(video, time) {
    if (Math.abs(video.currentTime - time) < 0.001 && !video.seeking) return;
    const ready = waitForVideo(video, "seeked", "This video could not be read. Try an MP4 or WebM.");
    video.currentTime = time;
    await ready;
}

async function analyse(video, canvas) {
    if (!model) {
        trackingStatus = "Loading the car detector…";
        if (!paused) status.textContent = trackingStatus;
        try {
            model = await loadDetector();
        } catch (error) {
            console.error(error);
            throw new Error("The detector could not load. Check your internet connection and try again.");
        }
    }
    const ctx = canvas.getContext("2d");
    const previewContext = preview.getContext("2d");
    const frames = Math.ceil(video.duration * sampleRate);
    const samples = [];
    const ids = { next: 1 };
    const thumbnail = document.createElement("canvas");
    thumbnail.width = 24;
    thumbnail.height = 16;
    const thumbnailContext = thumbnail.getContext("2d", { willReadFrequently: true });
    let previousShot;
    let active = [];
    for (let frame = 0; frame < frames; frame++) {
        await waitWhilePaused();
        if (finishRequested) break;
        await seek(video, frame / sampleRate);
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        if (finishRequested) break;
        await waitWhilePaused();
        if (finishRequested) break;
        const cars = await model(canvas);
        await waitWhilePaused();
        if (finishRequested) break;
        thumbnailContext.drawImage(canvas, 0, 0, thumbnail.width, thumbnail.height);
        const shot = thumbnailContext.getImageData(0, 0, thumbnail.width, thumbnail.height).data;
        if (previousShot && isCameraCut(previousShot, shot)) active = [];
        previousShot = shot;
        const linked = linkDetections(cars, active, frame, ids);
        active = linked.active;
        samples.push(linked.visible);
        draw(video, preview, previewContext, linked.visible);
        trackingStatus = `Tracking cars… ${(frame / sampleRate).toFixed(1)} / ${video.duration.toFixed(1)} s`;
        status.textContent = trackingStatus;
        finish.disabled = false;
    }
    return samples;
}

function draw(video, canvas, ctx, tracks) {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    ctx.font = "bold 16px system-ui";
    ctx.lineWidth = 2;
    for (const { id, box: [x, y, width, height] } of tracks) {
        const label = id === null ? "Car" : `Car #${id}`;
        const labelY = Math.max(0, y - 22);
        ctx.strokeStyle = "#57e8af";
        ctx.strokeRect(x, y, width, height);
        ctx.fillStyle = "#0a2e26";
        ctx.fillRect(x, labelY, ctx.measureText(label).width + 10, 22);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, x + 5, labelY + 16);
    }
}

async function record(video, canvas, samples, duration) {
    await seek(video, 0);
    const ctx = canvas.getContext("2d");
    const format = ["video/mp4;codecs=avc1", "video/webm;codecs=vp8", "video/webm"]
        .find(candidate => MediaRecorder.isTypeSupported(candidate));
    if (!format) throw new Error("This browser cannot export the video. Try Chrome or Edge.");

    const stream = canvas.captureStream(30);
    let recorder;
    let frameCallback;
    let recordingEnded;
    const cutoffReached = new Promise(resolve => { recordingEnded = resolve; });
    function checkCutoff(time) {
        if (duration >= video.duration || time < duration) return false;
        video.pause();
        recordingEnded();
        return true;
    }
    const onTimeUpdate = () => checkCutoff(video.currentTime);
    const nextFrame = video.requestVideoFrameCallback
        ? callback => video.requestVideoFrameCallback(callback)
        : callback => requestAnimationFrame(callback);
    const cancelFrame = video.cancelVideoFrameCallback
        ? callback => video.cancelVideoFrameCallback(callback)
        : callback => cancelAnimationFrame(callback);
    const redraw = (_, metadata) => {
        const time = metadata?.mediaTime ?? video.currentTime;
        if (checkCutoff(time)) return;
        const index = Math.min(samples.length - 1, Math.floor(time * sampleRate));
        const following = samples[index + 1] ?? [];
        const fraction = Math.min(1, time * sampleRate - index);
        const tracks = samples[index].map(track => {
            const next = track.id === null ? undefined : following.find(item => item.id === track.id);
            if (!next) return track;
            return { id: track.id, box: track.box.map((value, i) => value + fraction * (next.box[i] - value)) };
        });
        draw(video, canvas, ctx, tracks);
        if (!video.ended) frameCallback = nextFrame(redraw);
    };

    try {
        recorder = new MediaRecorder(stream, { mimeType: format });
        const chunks = [];
        const saved = new Promise((resolve, reject) => {
            recorder.addEventListener("dataavailable", event => {
                if (event.data.size) chunks.push(event.data);
            });
            recorder.addEventListener("stop", () => resolve(new Blob(chunks, { type: recorder.mimeType || format })), { once: true });
            recorder.addEventListener("error", () => reject(new Error("The video could not be exported.")), { once: true });
        });
        recorder.start(1000);
        redraw();
        const ended = waitForVideo(video, "ended", "The video stopped responding during export.");
        video.addEventListener("timeupdate", onTimeUpdate);
        await Promise.all([video.play(), Promise.race([ended, saved, cutoffReached])]);
        if (recorder.state !== "inactive") recorder.stop();
        const blob = await saved;
        if (!blob.size) throw new Error("The video could not be exported.");
        if (blob.type.startsWith("video/webm") && typeof window.ysFixWebmDuration === "function") {
            // MediaRecorder can leave WebM duration unset, preventing reliable scrubbing.
            return await window.ysFixWebmDuration(blob, duration * 1000, undefined, { logger: false });
        }
        return blob;
    } finally {
        video.removeEventListener("timeupdate", onTimeUpdate);
        if (frameCallback !== undefined) cancelFrame(frameCallback);
        video.pause();
        if (recorder && recorder.state !== "inactive") recorder.stop();
        for (const track of stream.getTracks()) track.stop();
    }
}

form.addEventListener("submit", async event => {
    event.preventDefault();
    if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream) {
        status.textContent = "This browser cannot export the video. Try Chrome or Edge.";
        return;
    }
    if (resultUrl) {
        result.pause();
        result.removeAttribute("src");
        result.load();
        URL.revokeObjectURL(resultUrl);
    }
    result.hidden = true;
    preview.hidden = true;
    download.hidden = true;
    input.disabled = true;
    submit.disabled = true;
    paused = false;
    finishRequested = false;
    pause.textContent = "Pause";
    pause.disabled = false;
    finish.disabled = true;

    const sourceUrl = URL.createObjectURL(input.files[0]);
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    try {
        status.textContent = "Opening video…";
        const loaded = waitForVideo(video, "loadeddata", "This video could not be opened. Try an MP4 or WebM.");
        video.src = sourceUrl;
        await loaded;
        if (!Number.isFinite(video.duration) || video.duration <= 0 || !video.videoWidth) {
            throw new Error("This file does not contain a playable video.");
        }
        const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(2, Math.round(video.videoWidth * scale / 2) * 2);
        canvas.height = Math.max(2, Math.round(video.videoHeight * scale / 2) * 2);
        preview.width = canvas.width;
        preview.height = canvas.height;
        draw(video, preview, preview.getContext("2d"), []);
        preview.hidden = false;
        trackingStatus = "Starting tracking…";
        status.textContent = trackingStatus;
        controls.hidden = false;
        const samples = await analyse(video, canvas);
        controls.hidden = true;
        const duration = Math.min(video.duration, samples.length / sampleRate);
        status.textContent = "Exporting tracked video…";
        const output = await record(video, canvas, samples, duration);
        resultUrl = URL.createObjectURL(output);
        result.src = resultUrl;
        preview.hidden = true;
        result.hidden = false;
        download.href = resultUrl;
        download.download = output.type.startsWith("video/mp4") ? "tracked.mp4" : "tracked.webm";
        download.hidden = false;
        status.textContent = samples.some(sample => sample.length)
            ? "Tracking complete."
            : "No cars were detected in this video.";
    } catch (error) {
        status.textContent = error.message || "The video could not be processed.";
    } finally {
        controls.hidden = true;
        video.removeAttribute("src");
        video.load();
        URL.revokeObjectURL(sourceUrl);
        input.disabled = false;
        submit.disabled = false;
    }
});
