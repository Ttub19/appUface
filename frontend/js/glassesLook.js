/**
 * Makes the 2D glasses photo sit on the face more believably. Pure helpers
 * (no DOM) so they can be unit tested in Node:
 *  - glassesPose: undo the height squash on head turns and push the frame
 *    slightly toward the nose (it sits in front of the eyes);
 *  - lensComponents: find the lens openings in a frame photo's alpha channel,
 *    so a lens tint + glare layer can be drawn under the frame;
 *  - meanLuma / lightFactor: dim or brighten the frame to match the light on the face.
 */

/** Frame front sits ~1-1.5 cm in front of the eye landmarks; as a fraction of face width (~14 cm). */
export const FRAME_DEPTH_RATIO = 0.05;
/** Don't stretch the height more than this on big turns (yaw is only an estimate). */
export const MIN_YAW_COS = 0.75;

/**
 * On-screen placement of the glasses front.
 * The fit scale comes from the projected temple-to-temple width, which shrinks
 * by cos(yaw) when the head turns; the width should shrink (foreshortening) but
 * the height should not, so scaleY is divided back by cos(yaw).
 * t: smoothed transform { cx, cy, angle, yaw, faceWidth }; scale: fitted scale.
 */
export function glassesPose(t, scale, { depthRatio = FRAME_DEPTH_RATIO, minCos = MIN_YAW_COS } = {}) {
    const yaw = Number.isFinite(t?.yaw) ? t.yaw : 0;
    const cos = Math.max(minCos, Math.cos(yaw));
    const faceWidth = t?.faceWidth > 0 ? t.faceWidth / cos : 0;   // un-projected width
    const shift = faceWidth * depthRatio * Math.sin(yaw);           // toward where the nose points
    return {
        cx: t.cx + Math.cos(t.angle) * shift,
        cy: t.cy + Math.sin(t.angle) * shift,
        angle: t.angle,
        scaleX: scale,
        scaleY: scale / cos,
    };
}

/**
 * Lens openings of a transparent-background frame photo: transparent pixels
 * that cannot be reached from the image border (i.e. enclosed by the rim).
 * Returns the mask (1 = lens) and the kept components with their boxes.
 * Small holes (nose pads, rivets) are dropped; rimless frames give none.
 */
export function lensComponents(alpha, w, h, { threshold = 40, minAreaRatio = 0.03 } = {}) {
    const n = w * h;
    const open = new Uint8Array(n);
    for (let i = 0; i < n; i++) open[i] = alpha[i] < threshold ? 1 : 0;

    // 1) flood the outside from every border pixel
    const outside = new Uint8Array(n);
    const stack = [];
    const seed = (i) => { if (open[i] && !outside[i]) { outside[i] = 1; stack.push(i); } };
    for (let x = 0; x < w; x++) { seed(x); seed((h - 1) * w + x); }
    for (let y = 0; y < h; y++) { seed(y * w); seed(y * w + w - 1); }
    const drain = (push) => {
        while (stack.length) {
            const i = stack.pop(), x = i % w;
            if (x > 0) push(i - 1);
            if (x < w - 1) push(i + 1);
            if (i >= w) push(i - w);
            if (i < n - w) push(i + w);
        }
    };
    drain(seed);

    // 2) label what is left (enclosed openings)
    const label = new Int32Array(n);
    const comps = [];
    for (let i = 0; i < n; i++) {
        if (!open[i] || outside[i] || label[i]) continue;
        const id = comps.length + 1;
        const c = { id, area: 0, x0: w, y0: h, x1: 0, y1: 0 };
        const push = (j) => { if (open[j] && !outside[j] && !label[j]) { label[j] = id; stack.push(j); } };
        label[i] = id; stack.push(i);
        while (stack.length) {
            const j = stack.pop(), x = j % w, y = (j - x) / w;
            c.area++;
            if (x < c.x0) c.x0 = x; if (x > c.x1) c.x1 = x;
            if (y < c.y0) c.y0 = y; if (y > c.y1) c.y1 = y;
            if (x > 0) push(j - 1);
            if (x < w - 1) push(j + 1);
            if (j >= w) push(j - w);
            if (j < n - w) push(j + w);
        }
        comps.push(c);
    }
    // the two biggest openings are the lenses; smaller enclosed gaps (e.g. between a double bridge) are not
    const big = comps.filter((c) => c.area >= n * minAreaRatio).sort((a, b) => b.area - a.area);
    let kept = big.slice(0, 2).filter((c) => c.area >= big[0].area * 0.3);
    if (kept.length !== 2) kept = [];   // one tinted lens and one bare one looks worse than none
    const keep = new Set(kept.map((c) => c.id));
    const mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) if (label[i] && keep.has(label[i])) mask[i] = 1;
    return { mask, components: kept };
}

/** Grow a 0/1 mask by r pixels (square), so the lens tucks under the rim. */
export function dilateMask(mask, w, h, r = 2) {
    const out = new Uint8Array(mask.length);
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            if (!mask[y * w + x]) continue;
            for (let dy = -r; dy <= r; dy++) {
                const yy = y + dy;
                if (yy < 0 || yy >= h) continue;
                for (let dx = -r; dx <= r; dx++) {
                    const xx = x + dx;
                    if (xx >= 0 && xx < w) out[yy * w + xx] = 1;
                }
            }
        }
    }
    return out;
}

/** Mean luma (0..1) of RGBA pixel data. */
export function meanLuma(data) {
    let sum = 0, count = 0;
    for (let i = 0; i + 3 < data.length; i += 4) {
        if (data[i + 3] === 0) continue;
        sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
        count++;
    }
    return count ? sum / count / 255 : NaN;
}

/** Brightness multiplier for the frame from the face luma: a well-lit face (~0.55) keeps 1. */
export function lightFactor(luma, { reference = 0.55, min = 0.7, max = 1.1 } = {}) {
    if (!Number.isFinite(luma)) return 1;
    return Math.max(min, Math.min(max, luma / reference));
}
