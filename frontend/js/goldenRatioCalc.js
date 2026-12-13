import { LM, clamp, isLandmarkPoint } from "./landmarks.js";

const PHI = (1 + Math.sqrt(5)) / 2;
const EPS = 1e-6;
const REQUIRED = [
    LM.FOREHEAD, LM.BROW_MID, LM.GLABELLA, LM.NOSE_BRIDGE, LM.NOSE_TIP, LM.NOSE_BASE, LM.CHIN,
    LM.CHEEK_L, LM.CHEEK_R, LM.EYE_L_OUTER, LM.EYE_L_INNER,
    LM.EYE_R_INNER, LM.EYE_R_OUTER, LM.BROW_L_OUTER, LM.BROW_L_INNER,
    LM.BROW_R_INNER, LM.BROW_R_OUTER, LM.MOUTH_L, LM.MOUTH_R, LM.JAW_L, LM.JAW_R,
];
const PAIRS = [
    [LM.EYE_L_OUTER, LM.EYE_R_OUTER, 1], [LM.EYE_L_INNER, LM.EYE_R_INNER, 1],
    [LM.BROW_L_OUTER, LM.BROW_R_OUTER, .8], [LM.BROW_L_INNER, LM.BROW_R_INNER, .8],
    [LM.CHEEK_L, LM.CHEEK_R, 1.2], [LM.MOUTH_L, LM.MOUTH_R, .9], [LM.JAW_L, LM.JAW_R, .8],
];

/**
 * Hairline height above landmark 10 in temple widths when it can't be measured (bangs, hat,
 * no hair mask yet). Typical measured values are .15–.3; landmark 10 alone sits well below
 * the hairline, which made every forehead read short.
 */
export const DEFAULT_HAIRLINE_LIFT = .2;

/** Weights of the overall score. */
const WEIGHTS = { thirds: .3, ratio: .25, fifths: .15, mouthNose: .1, symmetry: .2 };

function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
const scale = (a, k) => ({ x: a.x * k, y: a.y * k, z: a.z * k });
const norm = (a) => Math.hypot(a.x, a.y, a.z);
const cross = (a, b) => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 });

/** Equal-parts score: 100 when every part is 100/n %, minus 6 points per % of average error (×n/3). */
function partsScore(values) {
    const ideal = 100 / values.length;
    return clamp(100 - values.reduce((sum, value) => sum + Math.abs(value - ideal), 0) / values.length * 6, 0, 100);
}
function ratioScore(value, ideal = PHI) { return clamp(100 - Math.abs(value - ideal) * 60, 0, 100); }

function overallOf(m) {
    let sum = 0, weight = 0;
    const add = (score, w) => { if (Number.isFinite(score)) { sum += score * w; weight += w; } };
    add(m.thirdsScore, WEIGHTS.thirds);
    add(m.ratioScore, WEIGHTS.ratio);
    add(m.fifthsScore, WEIGHTS.fifths);
    add(m.mouthNoseScore, WEIGHTS.mouthNose);
    add(m.symmetryScore, WEIGHTS.symmetry);
    return weight ? clamp(sum / weight, 0, 100) : 0;
}

/**
 * Face frame from the 3D landmarks: x along the eyes, y from forehead to chin (made
 * perpendicular to x), z out of the face. Measuring in this frame undoes head roll, yaw
 * and pitch, so nodding no longer stretches or squashes the thirds. MediaPipe z is in
 * the same units as x (fraction of the frame width); without z it reduces to 2D.
 */
function faceFrame(P) {
    const eyeL = mid(P(LM.EYE_L_OUTER), P(LM.EYE_L_INNER));
    const eyeR = mid(P(LM.EYE_R_OUTER), P(LM.EYE_R_INNER));
    let ex = sub(eyeR, eyeL);
    const span = norm(ex);
    if (span <= EPS) throw new RangeError("eye landmarks are too close together");
    ex = scale(ex, 1 / span);
    if (ex.x < 0) ex = scale(ex, -1);                    // image left → right, whichever eye is which
    const down = sub(P(LM.CHIN), P(LM.FOREHEAD));
    let ey = sub(down, scale(ex, dot(down, ex)));
    const len = norm(ey);
    if (len <= EPS) throw new RangeError("face dimensions are too small");
    ey = scale(ey, 1 / len);
    const ez = cross(ex, ey);
    const origin = mid(eyeL, eyeR);
    return { ex, ey, ez, origin, eyeSpan: span };
}

/**
 * Heuristic geometry comparison, not an attractiveness score or diagnosis.
 *
 * Vertical thirds run hairline → brow line (between the brows) → nose base → chin. The hairline comes from the
 * hair mask (`hairlineLift`, temple widths above landmark 10, see measureHairlineLift);
 * when it is missing a typical value is used and `hairlineEstimated` is set.
 */
export const GoldenRatioCalc = {
    PHI,
    /**
     * measure: "3d" (default) uses MediaPipe depth so turning or nodding doesn't change the
     * proportions; "2d" drops z and measures in the image plane (kept for the 2D vs 3D comparison).
     */
    compute(lm, w, h, { hairlineLift = null, measure = "3d" } = {}) {
        if (!Array.isArray(lm)) throw new TypeError("landmarks must be an array");
        if (![w, h].every(Number.isFinite) || w <= 0 || h <= 0) throw new RangeError("invalid frame size");
        for (const index of REQUIRED) {
            if (!isLandmarkPoint(lm[index])) throw new RangeError(`missing or invalid face landmark at index ${index}`);
        }
        const useDepth = measure !== "2d";
        const P = (index) => ({ x: lm[index].x * w, y: lm[index].y * h, z: (useDepth && Number.isFinite(lm[index].z) ? lm[index].z : 0) * w });
        const has = (index) => isLandmarkPoint(lm[index]);
        const { ex, ey, ez, origin, eyeSpan } = faceFrame(P);
        const F = (p) => { const d = sub(p, origin); return { x: dot(d, ex), y: dot(d, ey) }; };
        const f = (index) => F(P(index));

        // ---- hairline (frontal coordinates)
        const cheekA = f(LM.CHEEK_L), cheekB = f(LM.CHEEK_R);
        const faceWidth = Math.abs(cheekB.x - cheekA.x);
        const templeWidth = has(LM.TEMPLE_L) && has(LM.TEMPLE_R) ? Math.abs(f(LM.TEMPLE_R).x - f(LM.TEMPLE_L).x) : 0;
        const unit = templeWidth > faceWidth * .5 ? templeWidth : faceWidth * .9;
        const hairlineEstimated = !(Number.isFinite(hairlineLift) && hairlineLift >= 0);
        const lift = hairlineEstimated ? DEFAULT_HAIRLINE_LIFT : hairlineLift;
        const top = f(LM.FOREHEAD);
        const hairline = { x: top.x, y: top.y - lift * unit };

        // ---- vertical thirds and length : width
        const ys = [hairline.y, f(LM.BROW_MID).y, f(LM.NOSE_BASE).y, f(LM.CHIN).y];
        const rawSegments = [ys[1] - ys[0], ys[2] - ys[1], ys[3] - ys[2]];
        const ordered = rawSegments.every((value) => value > eyeSpan * .04);
        const segments = rawSegments.map(Math.abs);
        const faceHeight = segments.reduce((sum, value) => sum + value, 0);
        if (faceHeight <= EPS || faceWidth <= EPS) throw new RangeError("face dimensions are too small");
        const thirds = segments.map((value) => value / faceHeight * 100);
        const ratio = faceHeight / faceWidth;

        // ---- horizontal fifths at the eyes: cheek | eye | between the eyes | eye | cheek
        const xs = [cheekA.x, f(LM.EYE_L_OUTER).x, f(LM.EYE_L_INNER).x, f(LM.EYE_R_INNER).x, f(LM.EYE_R_OUTER).x, cheekB.x]
            .sort((a, b) => a - b);
        const fifthParts = xs.slice(1).map((x, i) => x - xs[i]);
        const fifths = fifthParts.map((v) => v / faceWidth * 100);
        const eyeWidth = (fifthParts[1] + fifthParts[3]) / 2;
        const eyeSpacing = eyeWidth > EPS ? fifthParts[2] / eyeWidth : null;

        // ---- mouth : nose width (ideal φ)
        let mouthNose = null;
        if (has(LM.NOSE_ALA_L) && has(LM.NOSE_ALA_R)) {
            const nose = Math.abs(f(LM.NOSE_ALA_R).x - f(LM.NOSE_ALA_L).x);
            const mouth = Math.abs(f(LM.MOUTH_R).x - f(LM.MOUTH_L).x);
            if (nose > faceWidth * .05) mouthNose = mouth / nose;
        }

        // ---- symmetry about the midline
        const midlineX = median([
            top.x, f(LM.GLABELLA).x, f(LM.NOSE_BRIDGE).x, f(LM.NOSE_BASE).x, f(LM.CHIN).x, (cheekA.x + cheekB.x) / 2, 0,
        ]);
        let deviation = 0, weights = 0;
        for (const [aIndex, bIndex, weight] of PAIRS) {
            const a = f(aIndex), b = f(bIndex);
            const horizontal = Math.abs(Math.abs(a.x - midlineX) - Math.abs(b.x - midlineX)) / faceWidth;
            const verticalDiff = Math.abs(a.y - b.y) / faceHeight;
            deviation += (horizontal * .75 + verticalDiff * .25) * weight;
            weights += weight;
        }
        const symmetryScore = clamp(100 - deviation / weights * 260, 0, 100);

        // ---- capture quality (image-space checks; the 3D frame can't fix a face it can't see)
        const eye2 = [mid(P(LM.EYE_L_OUTER), P(LM.EYE_L_INNER)), mid(P(LM.EYE_R_OUTER), P(LM.EYE_R_INNER))]
            .sort((a, b) => a.x - b.x);
        const rollDeg = Math.abs(Math.atan2(eye2[1].y - eye2[0].y, eye2[1].x - eye2[0].x) * 180 / Math.PI);
        const ux = (eye2[1].x - eye2[0].x), uy = (eye2[1].y - eye2[0].y), ul = Math.hypot(ux, uy) || 1;
        const along = (p) => ((p.x - eye2[0].x) * ux + (p.y - eye2[0].y) * uy) / ul;
        const noseAt = along(P(LM.NOSE_TIP));
        const noseLeft = Math.abs(noseAt), noseRight = Math.abs(ul - noseAt);
        const yawAsymmetry = Math.abs(noseLeft - noseRight) / Math.max(noseLeft + noseRight, EPS);
        const noseBetweenEyes = noseAt > 0 && noseAt < ul;
        // head pitch from the face normal (0 when landmarks have no depth)
        const pitchDeg = Math.abs(Math.atan2(ez.y, Math.abs(ez.z) || EPS) * 180 / Math.PI);
        const faceSizeRatio = faceWidth / Math.min(w, h);
        const inside = [LM.FOREHEAD, LM.CHIN, LM.CHEEK_L, LM.CHEEK_R]
            .map((index) => lm[index]).every((p) => p.x >= .015 && p.x <= .985 && p.y >= .015 && p.y <= .985);
        const reasons = [];
        if (!ordered) reasons.push("vertical-order");
        if (rollDeg > 20) reasons.push("roll");
        if (!noseBetweenEyes || yawAsymmetry > .32) reasons.push("yaw");
        if (pitchDeg > 25) reasons.push("pitch");
        if (faceSizeRatio < .18) reasons.push("face-too-small");
        if (!inside) reasons.push("face-clipped");
        const qualityScore = clamp(((1 - clamp(rollDeg / 28, 0, 1)) * .2 +
            (1 - clamp(yawAsymmetry / .4, 0, 1)) * .3 + (1 - clamp(pitchDeg / 30, 0, 1)) * .1 +
            clamp((faceSizeRatio - .12) / .18, 0, 1) * .2 + (inside ? .1 : 0) + (ordered ? .1 : 0)) * 100, 0, 100);

        const m = {
            thirds, ratio, fifths, eyeSpacing, mouthNose, hairlineEstimated, hairlineLift: lift,
            thirdsScore: partsScore(thirds), ratioScore: ratioScore(ratio), fifthsScore: partsScore(fifths),
            mouthNoseScore: mouthNose === null ? null : ratioScore(mouthNose), symmetryScore,
        };
        m.overall = overallOf(m);
        m.quality = { isUsable: reasons.length === 0, score: qualityScore, reasons, rollDeg, yawAsymmetry, pitchDeg, faceSizeRatio };
        return m;
    },
};

/**
 * Guide lines for the overlay, in image pixels: the four thirds lines across the face and the
 * five-fifths lines at eye level, plus the face midline. Lines follow the head's roll.
 * @returns {{thirds:{a:{x,y},b:{x,y}}[], fifths:{a:{x,y},b:{x,y}}[], midline:{a:{x,y},b:{x,y}}}}
 */
export function goldenGuides(lm, w, h, hairlineLift = null) {
    const pt = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
    const eyes = [pt(LM.EYE_L_OUTER), pt(LM.EYE_L_INNER), pt(LM.EYE_R_INNER), pt(LM.EYE_R_OUTER)];
    const l = { x: (eyes[0].x + eyes[1].x) / 2, y: (eyes[0].y + eyes[1].y) / 2 };
    const r = { x: (eyes[2].x + eyes[3].x) / 2, y: (eyes[2].y + eyes[3].y) / 2 };
    let ux = r.x - l.x, uy = r.y - l.y;
    const ul = Math.hypot(ux, uy) || 1;
    ux /= ul; uy /= ul;
    if (ux < 0) { ux = -ux; uy = -uy; }
    const vx = -uy, vy = ux;                                     // perpendicular, towards the chin
    const top = pt(LM.FOREHEAD), chin = pt(LM.CHIN);
    const tl = pt(LM.TEMPLE_L), tr = pt(LM.TEMPLE_R), cl = pt(LM.CHEEK_L), cr = pt(LM.CHEEK_R);
    const cheekW = Math.abs((cr.x - cl.x) * ux + (cr.y - cl.y) * uy);
    const templeW = Math.abs((tr.x - tl.x) * ux + (tr.y - tl.y) * uy);
    const unit = templeW > cheekW * .5 ? templeW : cheekW * .9;
    const lift = Number.isFinite(hairlineLift) && hairlineLift >= 0 ? hairlineLift : DEFAULT_HAIRLINE_LIFT;
    const hairline = { x: top.x - vx * lift * unit, y: top.y - vy * lift * unit };
    const centre = { x: (cl.x + cr.x) / 2, y: (cl.y + cr.y) / 2 };
    const half = cheekW * .62;
    const across = (p) => {
        // through p's height (measured along the face axis), centred on the face
        const t = (p.x - centre.x) * vx + (p.y - centre.y) * vy;
        const c = { x: centre.x + vx * t, y: centre.y + vy * t };
        return { a: { x: c.x - ux * half, y: c.y - uy * half }, b: { x: c.x + ux * half, y: c.y + uy * half } };
    };
    const thirds = [hairline, pt(LM.BROW_MID), pt(LM.NOSE_BASE), chin].map(across);
    const fifthXs = [cl, eyes[0], eyes[1], eyes[2], eyes[3], cr];
    const eyeMid = { x: (l.x + r.x) / 2, y: (l.y + r.y) / 2 };
    const reach = cheekW * .18;
    const fifths = fifthXs.map((p) => {
        const s = (p.x - eyeMid.x) * ux + (p.y - eyeMid.y) * uy;
        const c = { x: eyeMid.x + ux * s, y: eyeMid.y + uy * s };
        return { a: { x: c.x - vx * reach, y: c.y - vy * reach }, b: { x: c.x + vx * reach, y: c.y + vy * reach } };
    });
    const midline = {
        a: { x: (thirds[0].a.x + thirds[0].b.x) / 2, y: (thirds[0].a.y + thirds[0].b.y) / 2 },
        b: { x: (thirds[3].a.x + thirds[3].b.x) / 2, y: (thirds[3].a.y + thirds[3].b.y) / 2 },
    };
    return { thirds, fifths, midline };
}

/** Median sliding window used to prevent saving a noisy single frame. */
export class GoldenRatioStabilizer {
    constructor({ windowSize = 15, minSamples = 7, minStabilityScore = 65 } = {}) {
        if (!Number.isInteger(windowSize) || windowSize < 3) throw new RangeError("windowSize must be at least 3");
        if (!Number.isInteger(minSamples) || minSamples < 2 || minSamples > windowSize) throw new RangeError("invalid minSamples");
        this.windowSize = windowSize;
        this.minSamples = minSamples;
        this.minStabilityScore = minStabilityScore;
        this.reset();
    }
    reset() { this.samples = []; }
    push(metrics) {
        if (!metrics?.quality?.isUsable) return null;
        this.samples.push(metrics);
        if (this.samples.length > this.windowSize) this.samples.shift();
        const S = this.samples;
        const normalised = (key, n) => {
            const raw = Array.from({ length: n }, (_, i) => median(S.map((s) => s[key][i])));
            const total = raw.reduce((sum, value) => sum + value, 0);
            return raw.map((value) => value * 100 / Math.max(total, EPS));
        };
        const medianOrNull = (key) => {
            const values = S.map((s) => s[key]).filter(Number.isFinite);
            return values.length ? median(values) : null;
        };
        const thirds = normalised("thirds", 3);
        const fifths = normalised("fifths", 5);
        const ratio = median(S.map((s) => s.ratio));
        const mouthNose = medianOrNull("mouthNose");
        const m = {
            thirds, ratio, fifths, mouthNose,
            eyeSpacing: medianOrNull("eyeSpacing"),
            hairlineEstimated: S.filter((s) => s.hairlineEstimated).length * 2 > S.length,
            hairlineLift: median(S.map((s) => s.hairlineLift)),
            thirdsScore: partsScore(thirds), ratioScore: ratioScore(ratio), fifthsScore: partsScore(fifths),
            mouthNoseScore: mouthNose === null ? null : ratioScore(mouthNose),
            symmetryScore: median(S.map((s) => s.symmetryScore)),
        };
        m.overall = overallOf(m);
        const center = median(S.map((s) => s.overall));
        const mad = median(S.map((s) => Math.abs(s.overall - center)));
        const stabilityScore = clamp(100 - mad * 15, 0, 100);
        return {
            ...m,
            quality: { isUsable: true, reasons: [], score: median(S.map((s) => s.quality.score)) },
            sampleCount: S.length,
            stabilityScore,
            stable: S.length >= this.minSamples && stabilityScore >= this.minStabilityScore,
        };
    }
}
