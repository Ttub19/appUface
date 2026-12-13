/**
 * Temporal smoothing of face landmarks: a ring buffer of the last N frames (pixel 3D points)
 * and their per-point, per-axis median. The median ignores the odd frame where the tracker
 * jumps, which an average would not.
 *
 * Only for measurement (golden ratio, proportions). The AR try-on screens keep using the raw
 * landmarks: smoothing over 20 frames would make glasses and hair lag behind the face.
 */
import { SMOOTHING } from "./faceConfig.js";

function median(values, scratch) {
    const n = values.length;
    for (let i = 0; i < n; i++) scratch[i] = values[i];
    const s = scratch.subarray(0, n).sort();
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

export class LandmarkSmoother {
    constructor(size = SMOOTHING.frames) {
        if (!Number.isInteger(size) || size < 1) throw new RangeError("size must be a positive integer");
        this.size = size;
        this.reset();
    }
    reset() {
        this.frames = [];
        this.next = 0;
        this.pointCount = 0;
    }
    get count() { return this.frames.length; }
    get full() { return this.frames.length >= this.size; }
    /** Adds one frame of points [{x, y, z}] (same length every time; a new length restarts the buffer). */
    push(points) {
        if (!points?.length) return;
        if (this.pointCount && points.length !== this.pointCount) this.reset();
        this.pointCount = points.length;
        const flat = new Float32Array(points.length * 3);
        for (let i = 0; i < points.length; i++) {
            flat[i * 3] = points[i].x; flat[i * 3 + 1] = points[i].y; flat[i * 3 + 2] = points[i].z || 0;
        }
        if (this.frames.length < this.size) this.frames.push(flat);
        else this.frames[this.next] = flat;
        this.next = (this.next + 1) % this.size;
    }
    /** Median points, or null before the first frame. `indices` limits the work to some points. */
    value(indices = null) {
        const F = this.frames, n = F.length;
        if (!n) return null;
        const scratch = new Float32Array(n), col = new Float32Array(n);
        const out = new Array(this.pointCount);
        const which = indices || Array.from({ length: this.pointCount }, (_, i) => i);
        for (const i of which) {
            const p = {};
            for (const [axis, key] of [[0, "x"], [1, "y"], [2, "z"]]) {
                for (let f = 0; f < n; f++) col[f] = F[f][i * 3 + axis];
                p[key] = median(col.subarray(0, n), scratch);
            }
            out[i] = p;
        }
        return out;
    }
}
