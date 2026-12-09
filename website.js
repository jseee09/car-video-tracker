const form = document.querySelector("form");
const input = document.querySelector("#video");
const submit = form.querySelector("button");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
const download = document.querySelector("#download");
const sampleRate = 8;
let resultUrl;
let model;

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

function overlap([ax, ay, aw, ah], [bx, by, bw, bh]) {
    const width = Math.max(0, Math.min(ax + aw, bx + bw) - Math.max(ax, bx));
    const height = Math.max(0, Math.min(ay + ah, by + bh) - Math.max(ay, by));
    const intersection = width * height;
    return intersection / (aw * ah + bw * bh - intersection);
}

function linkDetections(detections, previous, frame, ids) {
    const matches = [];
    for (const [index, detection] of detections.entries()) {
        for (const track of previous) {
            const score = overlap(track.box, detection.bbox);
            if (score >= 0.2) matches.push({ index, track, score });
        }
    }
    matches.sort((a, b) => b.score - a.score);
    const used = new Set();
    const assigned = new Map();
    for (const { index, track } of matches) {
        if (used.has(track.id) || assigned.has(index)) continue;
        used.add(track.id);
        assigned.set(index, track.id);
    }

    const visible = detections.map((detection, index) => ({
        id: assigned.get(index) ?? ids.next++,
        box: detection.bbox,
        frame
    }));
    const missed = previous.filter(track => !used.has(track.id) && frame - track.frame < 3);
    return { visible, active: [...visible, ...missed] };
}

async function analyse(video, canvas) {
    if (!model) {
        if (!window.cocoSsd) throw new Error("The detector could not load. Check your internet connection and try again.");
        status.textContent = "Loading the car detector…";
        try {
            model = await window.cocoSsd.load({ base: "lite_mobilenet_v2" });
        } catch {
            throw new Error("The detector could not load. Check your internet connection and try again.");
        }
    }
    const ctx = canvas.getContext("2d");
    const frames = Math.ceil(video.duration * sampleRate);
    const samples = [];
    const ids = { next: 1 };
    let active = [];
    for (let frame = 0; frame < frames; frame++) {
        await seek(video, frame / sampleRate);
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const predictions = await model.detect(canvas, 40, 0.35);
        const cars = predictions.filter(prediction => prediction.class === "car");
        const linked = linkDetections(cars, active, frame, ids);
        active = linked.active;
        samples.push(linked.visible);
        status.textContent = `Tracking cars… ${Math.round(100 * (frame + 1) / frames)}%`;
    }
    return samples;
}

function draw(video, canvas, ctx, tracks) {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    ctx.font = "bold 16px system-ui";
    ctx.lineWidth = 2;
    for (const { id, box: [x, y, width, height] } of tracks) {
        const label = `Car #${id}`;
        const labelY = Math.max(0, y - 22);
        ctx.strokeStyle = "#57e8af";
        ctx.strokeRect(x, y, width, height);
        ctx.fillStyle = "#0a2e26";
        ctx.fillRect(x, labelY, ctx.measureText(label).width + 10, 22);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, x + 5, labelY + 16);
    }
}

async function record(video, canvas, samples) {
    await seek(video, 0);
    const ctx = canvas.getContext("2d");
    const format = ["video/webm;codecs=vp8", "video/webm", "video/mp4"]
        .find(candidate => MediaRecorder.isTypeSupported(candidate));
    if (!format) throw new Error("This browser cannot export the video. Try Chrome or Edge.");

    const stream = canvas.captureStream(30);
    let recorder;
    let frameCallback;
    const nextFrame = video.requestVideoFrameCallback
        ? callback => video.requestVideoFrameCallback(callback)
        : callback => requestAnimationFrame(callback);
    const cancelFrame = video.cancelVideoFrameCallback
        ? callback => video.cancelVideoFrameCallback(callback)
        : callback => cancelAnimationFrame(callback);
    const redraw = (_, metadata) => {
        const time = metadata?.mediaTime ?? video.currentTime;
        const index = Math.min(samples.length - 1, Math.floor(time * sampleRate));
        draw(video, canvas, ctx, samples[index]);
        if (!video.ended) frameCallback = nextFrame(redraw);
    };

    try {
        recorder = new MediaRecorder(stream, { mimeType: format });
        const chunks = [];
        const saved = new Promise((resolve, reject) => {
            recorder.addEventListener("dataavailable", event => {
                if (event.data.size) chunks.push(event.data);
            });
            recorder.addEventListener("stop", () => resolve(new Blob(chunks, { type: format })), { once: true });
            recorder.addEventListener("error", () => reject(new Error("The video could not be exported.")), { once: true });
        });
        recorder.start(1000);
        redraw();
        const ended = waitForVideo(video, "ended", "The video stopped responding during export.");
        await Promise.all([video.play(), Promise.race([ended, saved])]);
        if (recorder.state !== "inactive") recorder.stop();
        const blob = await saved;
        if (!blob.size) throw new Error("The video could not be exported.");
        if (format.startsWith("video/webm") && typeof window.ysFixWebmDuration === "function") {
            // MediaRecorder can leave WebM duration unset, preventing reliable scrubbing.
            return await window.ysFixWebmDuration(blob, video.duration * 1000, undefined, { logger: false });
        }
        return blob;
    } finally {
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
    download.hidden = true;
    input.disabled = true;
    submit.disabled = true;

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
        const samples = await analyse(video, canvas);
        status.textContent = "Exporting tracked video…";
        const output = await record(video, canvas, samples);
        resultUrl = URL.createObjectURL(output);
        result.src = resultUrl;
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
        video.removeAttribute("src");
        video.load();
        URL.revokeObjectURL(sourceUrl);
        input.disabled = false;
        submit.disabled = false;
    }
});
