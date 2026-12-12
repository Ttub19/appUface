/**
 * Makes a cut-out hairpiece look like it belongs in the camera frame instead
 * of a sticker on top of it:
 *   - colour: recolour the studio-brown asset to a preset or to the user's own
 *     hair colour (sampled from the segmentation mask), keeping its shading;
 *   - edges: feather the cut-out alpha so strands fade instead of ending hard;
 *   - contact shadow: a soft shadow baked under the hair where it meets the
 *     forehead — the cue that it sits ON the head, not in front of it;
 *   - lighting: scale brightness with the scene, measured from the face skin.
 *
 * Pixel maths (recolorPixels, lightingFactor, quantizeColor) is pure so it runs
 * under `node --test`; prepareHairCanvas needs a DOM canvas.
 */
import { clamp } from "../landmarks.js";

export const HAIR_COLORS = Object.freeze([
    { id: "mine", label: "เหมือนผมฉัน", rgb: null },
    { id: "original", label: "สีของทรง", rgb: null, swatch: [54, 44, 40] },
    { id: "black", label: "ดำ", rgb: [26, 24, 24] },
    { id: "dark-brown", label: "น้ำตาลเข้ม", rgb: [62, 46, 37] },
    { id: "brown", label: "น้ำตาล", rgb: [98, 72, 54] },
    { id: "ash", label: "เทาหม่น", rgb: [116, 110, 104] },
    { id: "blonde", label: "บลอนด์", rgb: [182, 146, 100] },
    { id: "wine", label: "แดงไวน์", rgb: [104, 40, 46] },
]);

export const DEFAULT_HAIR_COLOR = "mine";

export function getHairColor(id) {
    return HAIR_COLORS.find((c) => c.id === id) || HAIR_COLORS[0];
}

const luminance = (r, g, b) => .299 * r + .587 * g + .114 * b;

/** Soft highlight roll-off so light targets (blonde) keep strand detail instead of clipping. */
function softClip(v) {
    return v <= 200 ? v : 200 + 55 * (1 - Math.exp(-(v - 200) / 55));
}

/**
 * Recolours RGBA pixels in place to `target` while keeping the asset's own
 * light/dark strand pattern: each pixel's luminance relative to the asset's
 * mean luminance scales the target colour.
 * @param {Uint8ClampedArray} data RGBA
 * @param {number[]} target [r,g,b]
 */
export function recolorPixels(data, target) {
    let sum = 0, n = 0;
    for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] < 128) continue;
        sum += luminance(data[i], data[i + 1], data[i + 2]); n++;
    }
    if (!n) return data;
    const mean = Math.max(1, sum / n);
    // Light colours keep less of the dark asset's strand contrast, or blonde looks like metal foil.
    const contrast = .85 - .3 * clamp((luminance(...target) - 60) / 100, 0, 1);
    for (let i = 0; i < data.length; i += 4) {
        if (!data[i + 3]) continue;
        const ratio = 1 + (luminance(data[i], data[i + 1], data[i + 2]) / mean - 1) * contrast;
        for (let c = 0; c < 3; c++) data[i + c] = softClip(target[c] * Math.max(0, ratio));
    }
    return data;
}

/** Box-blurred alpha (0..1) with the given radius: how "inside" the cut-out each pixel is. */
function boxAlpha(data, w, h, r) {
    const a = new Float32Array(w * h), tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) a[i] = data[i * 4 + 3] / 255;
    const span = 2 * r + 1;
    for (let y = 0; y < h; y++) {
        let sum = 0;
        for (let x = -r; x <= r; x++) sum += a[y * w + clamp(x, 0, w - 1)];
        for (let x = 0; x < w; x++) {
            tmp[y * w + x] = sum / span;
            sum += a[y * w + Math.min(w - 1, x + r + 1)] - a[y * w + Math.max(0, x - r)];
        }
    }
    for (let x = 0; x < w; x++) {
        let sum = 0;
        for (let y = -r; y <= r; y++) sum += tmp[clamp(y, 0, h - 1) * w + x];
        for (let y = 0; y < h; y++) {
            out[y * w + x] = sum / span;
            sum += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
        }
    }
    return out;
}

/**
 * Removes the light outline that cut-out photos keep along their edges (studio
 * background mixed into the strand pixels next to the cut). Pixels near the
 * edge that are lighter than the solid hair are pulled toward its mean colour,
 * more the closer they are to the edge and the more transparent they are.
 * Without it a dark style gets a pale rim, most visible along the hairline.
 * Dark edge strands are real and stay as they are.
 * @param {Uint8ClampedArray} data RGBA, edited in place
 * @param {number} w @param {number} h
 * @param {number} [radius] edge band width in pixels
 */
export function defringePixels(data, w, h, radius = 6) {
    let r = 0, g = 0, b = 0, n = 0;
    for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] < 250) continue;
        r += data[i]; g += data[i + 1]; b += data[i + 2]; n++;
    }
    if (!n) return data;
    const mean = [r / n, g / n, b / n];
    const meanL = luminance(...mean);
    const inside = boxAlpha(data, w, h, radius);
    for (let p = 0, i = 0; p < w * h; p++, i += 4) {
        const a = data[i + 3];
        if (!a) continue;
        const edge = clamp((1 - inside[p]) * 3, 0, 1) * .85 + (1 - a / 255) * .5;
        if (edge <= 0) continue;
        const l = luminance(data[i], data[i + 1], data[i + 2]);
        if (l <= meanL) continue;
        const t = clamp(edge, 0, 1);
        for (let c = 0; c < 3; c++) data[i + c] = data[i + c] * (1 - t) + mean[c] * t;
    }
    return data;
}

/**
 * Brightness multiplier for the hair so it follows the scene exposure.
 * The assets are lit like a studio shot of skin at ~150 luminance; a dim
 * room makes the face (and so the real hair) darker, and the new hair should
 * follow. Square-rooted and clamped: lighting cues, not a full re-exposure.
 */
export function lightingFactor(skinRgb) {
    if (!skinRgb) return 1;
    const l = luminance(skinRgb[0], skinRgb[1], skinRgb[2]);
    return clamp(Math.sqrt(l / 150), .7, 1.15);
}

/** Rounds a sampled colour to a coarse grid so tiny frame-to-frame changes don't rebuild the hair image. */
export function quantizeColor(rgb, step = 12) {
    return rgb ? rgb.map((v) => clamp(Math.round(v / step) * step, 0, 255)) : null;
}

/** Hair colour actually used for a preset id, given the user's sampled hair colour (if any). */
export function resolveHairRgb(colorId, sampledHair) {
    if (colorId === "mine") return quantizeColor(sampledHair);
    return getHairColor(colorId).rgb;
}

function makeCanvas(w, h) {
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    return c;
}

const filterSupport = (() => {
    let ok = null;
    return () => {
        if (ok === null) {
            try {
                const ctx = makeCanvas(1, 1).getContext("2d");
                ctx.filter = "blur(1px)";
                ok = ctx.filter === "blur(1px)";
            } catch { ok = false; }
        }
        return ok;
    };
})();

/** Feather radius in asset pixels (assets are ~2× the on-screen size, so ~0.6px on screen). */
const FEATHER_PX = 1.4;

/**
 * Builds the image actually drawn for a style: optional recolour, feathered
 * edges and a baked contact shadow. Same pixel grid as the source (anchor
 * coordinates are unchanged); only extra rows are added at the bottom for
 * the shadow of the hair tips.
 * @param {CanvasImageSource & {width:number,height:number}} img
 * @param {{rgb?: number[]|null, faceWidthPx: number}} opts
 * @returns {HTMLCanvasElement}
 */
export function prepareHairCanvas(img, { rgb = null, faceWidthPx }) {
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    const hair = makeCanvas(w, h);
    const hctx = hair.getContext("2d", { willReadFrequently: true });
    hctx.drawImage(img, 0, 0, w, h);
    try {
        const data = hctx.getImageData(0, 0, w, h);
        defringePixels(data.data, w, h);
        if (rgb) recolorPixels(data.data, rgb);
        hctx.putImageData(data, 0, 0);
    } catch (error) {
        if (rgb) throw error;   // recolour needs pixel access; the plain asset can still be drawn
    }
    const filters = filterSupport();
    if (filters) {
        // alpha × blurred(alpha): solid areas stay solid, the outer strands fade out
        const soft = makeCanvas(w, h);
        const sctx = soft.getContext("2d");
        sctx.filter = `blur(${FEATHER_PX}px)`;
        sctx.drawImage(hair, 0, 0);
        hctx.globalCompositeOperation = "destination-in";
        hctx.drawImage(soft, 0, 0);
        hctx.globalCompositeOperation = "source-over";
    }

    const shadowOffset = Math.round(.025 * faceWidthPx);
    const shadowBlur = .035 * faceWidthPx;
    const pad = filters ? Math.ceil(shadowOffset + 2 * shadowBlur) : 0;
    const out = makeCanvas(w, h + pad);
    const ctx = out.getContext("2d");
    if (filters) {
        ctx.save();
        ctx.filter = `blur(${shadowBlur.toFixed(1)}px) brightness(0)`;
        ctx.globalAlpha = .42;
        ctx.drawImage(hair, 0, shadowOffset);
        ctx.restore();
    }
    ctx.drawImage(hair, 0, 0);
    return out;
}

/**
 * Camera noise level of a photo: standard deviation of the luma difference
 * between horizontal neighbours (divided by √2), measured in a skin patch.
 * Filled-in areas are smooth; grain of this size makes them match the photo.
 * @param {Uint8ClampedArray} data RGBA patch
 */
export function estimateGrain(data, width, height) {
    let sum = 0, sq = 0, n = 0;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x + 1 < width; x++) {
            const i = (y * width + x) * 4;
            const d = luminance(data[i], data[i + 1], data[i + 2]) - luminance(data[i + 4], data[i + 5], data[i + 6]);
            sum += d; sq += d * d; n++;
        }
    }
    if (n < 16) return 0;
    const variance = Math.max(0, sq / n - (sum / n) ** 2);
    return clamp(Math.sqrt(variance / 2), 0, 12);
}

/**
 * A w×h canvas of mid-grey noise (for "overlay" blending) with the given
 * standard deviation in 0..255 luma units. Deterministic per seed.
 */
export function makeGrainCanvas(w, h, sigma, seed = 1) {
    const c = makeCanvas(w, h);
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(w, h);
    let s = seed >>> 0 || 1;
    const rand = () => { s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
    // overlay on mid-tones moves the base by about the noise's own deviation;
    // uniform noise of half-range sigma·√3 has standard deviation sigma
    const amp = sigma * Math.sqrt(3);
    for (let i = 0; i < img.data.length; i += 4) {
        const v = 128 + (rand() * 2 - 1) * amp;
        img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
        img.data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return c;
}

export { filterSupport as canvasFilterSupported };
