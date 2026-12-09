const size = 640;
const minimumScore = 0.12;
const startScore = 0.30;
const carClass = 2;
const runtimePath = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const modelUrl = "https://huggingface.co/webnn/yolo11n/resolve/8d544dd/onnx/yolo11n.onnx";

export async function loadDetector() {
    const runtime = window.ort;
    if (!runtime) throw new Error("ONNX Runtime did not load.");
    runtime.env.wasm.wasmPaths = runtimePath;
    runtime.env.wasm.numThreads = 1;
    const session = await runtime.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
    const input = document.createElement("canvas");
    input.width = input.height = size;
    const ctx = input.getContext("2d", { willReadFrequently: true });
    const pixels = size * size;
    const tensor = new Float32Array(3 * pixels);

    return async function detect(canvas) {
        const scale = size / Math.max(canvas.width, canvas.height);
        const width = Math.round(canvas.width * scale);
        const height = Math.round(canvas.height * scale);
        const left = Math.floor((size - width) / 2);
        const top = Math.floor((size - height) / 2);
        ctx.fillStyle = "#727272";
        ctx.fillRect(0, 0, size, size);
        ctx.drawImage(canvas, left, top, width, height);
        const rgba = ctx.getImageData(0, 0, size, size).data;
        for (let pixel = 0; pixel < pixels; pixel++) {
            tensor[pixel] = rgba[4 * pixel] / 255;
            tensor[pixels + pixel] = rgba[4 * pixel + 1] / 255;
            tensor[2 * pixels + pixel] = rgba[4 * pixel + 2] / 255;
        }
        const output = await session.run({ images: new runtime.Tensor("float32", tensor, [1, 3, size, size]) });
        return decodeCars(output.output0, left, top, width / canvas.width, height / canvas.height, canvas);
    };
}

function decodeCars(output, left, top, scaleX, scaleY, canvas) {
    const points = output.dims[2];
    const values = output.data;
    const cars = [];
    for (let i = 0; i < points; i++) {
        const score = values[(4 + carClass) * points + i];
        if (score < minimumScore) continue;
        let bestClass = carClass;
        for (let cls = 0; cls < 80; cls++) {
            if (values[(4 + cls) * points + i] > score) {
                bestClass = cls;
                break;
            }
        }
        if (bestClass !== carClass) continue;
        const halfWidth = values[2 * points + i] / 2;
        const halfHeight = values[3 * points + i] / 2;
        const x = Math.max(0, (values[i] - halfWidth - left) / scaleX);
        const y = Math.max(0, (values[points + i] - halfHeight - top) / scaleY);
        const right = Math.min(canvas.width, (values[i] + halfWidth - left) / scaleX);
        const bottom = Math.min(canvas.height, (values[points + i] + halfHeight - top) / scaleY);
        if (right > x && bottom > y) cars.push({ score, box: [x, y, right - x, bottom - y] });
    }
    cars.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const car of cars) {
        if (!kept.some(other => overlap(car.box, other.box) > 0.5)) kept.push(car);
        if (kept.length === 60) break;
    }
    return kept;
}

function overlap([ax, ay, aw, ah], [bx, by, bw, bh]) {
    const width = Math.max(0, Math.min(ax + aw, bx + bw) - Math.max(ax, bx));
    const height = Math.max(0, Math.min(ay + ah, by + bh) - Math.max(ay, by));
    const intersection = width * height;
    return intersection / (aw * ah + bw * bh - intersection);
}

function matchScore(track, box, frame) {
    const [x, y, w, h] = track.box;
    const elapsed = frame - track.frame;
    const predicted = [x + track.vx * elapsed, y + track.vy * elapsed, w, h];
    return Math.max(overlap(predicted, box), overlap(track.box, box) * 0.75);
}

export function linkDetections(detections, previous, frame, ids) {
    const matches = [];
    for (const [index, detection] of detections.entries()) {
        for (const track of previous) {
            const score = matchScore(track, detection.box, frame);
            if (score >= (track.hits > 1 ? 0.18 : 0.28)) {
                matches.push({ index, track, score: score + (detection.score >= startScore ? 1 : 0) });
            }
        }
    }
    matches.sort((a, b) => b.score - a.score);
    const used = new Set();
    const assigned = new Map();
    for (const { index, track } of matches) {
        if (used.has(track) || assigned.has(index)) continue;
        used.add(track);
        assigned.set(index, track);
    }

    const current = [];
    for (const [index, detection] of detections.entries()) {
        const prior = assigned.get(index);
        if (prior) {
            const elapsed = frame - prior.frame;
            current.push({
                id: prior.id ?? ids.next++, box: detection.box, frame, hits: prior.hits + 1,
                vx: (detection.box[0] - prior.box[0]) / elapsed,
                vy: (detection.box[1] - prior.box[1]) / elapsed
            });
        } else if (detection.score >= startScore) {
            current.push({ id: null, box: detection.box, frame, hits: 1, vx: 0, vy: 0 });
        }
    }
    const missed = previous.filter(track => !used.has(track) && frame - track.frame < (track.hits > 1 ? 6 : 2));
    return {
        visible: current.map(track => ({ id: track.id, box: track.box })),
        active: [...current, ...missed]
    };
}
