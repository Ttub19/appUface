import { test } from "node:test";
import assert from "node:assert/strict";
import { buildEraseLayer, skinToned, TEMPLE_WIDEN } from "../js/hairTryOn/hairEraser.js";
import { defringePixels, estimateGrain } from "../js/hairTryOn/hairLook.js";

test("forehead fill keeps the skin tone and only borrows brightness, clamped", () => {
    const out = new Float32Array(4);
    skinToned([120, 120, 120], [200, 150, 100], out, 0);   // grey fill next to glasses
    const lum = (r, g, b) => .299 * r + .587 * g + .114 * b;
    assert.ok(out[0] > out[1] && out[1] > out[2], `still skin-coloured: ${[...out.slice(0, 3)]}`);
    assert.ok(lum(...out.slice(0, 3)) >= .85 * lum(200, 150, 100), "not darker than the clamp");
});

test("erase fill beside the forehead (temples) is skin, below the eyes it stays background", () => {
    const W = 40, H = 40, SKIN = [200, 150, 120], BG = [20, 200, 20];
    const ellipse = { cx: 20, cy: 22, rx: 10, ry: 14, angle: 0 };
    const conf = new Float32Array(W * H), frame = new Uint8ClampedArray(W * H * 4);
    const inEl = (x, y) => ((x - 20) / 10) ** 2 + ((y - 22) / 14) ** 2 <= 1;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x, hair = (x === 30 && (y === 17 || y === 27));   // just outside the face, above and below its middle
        conf[i] = hair ? 1 : 0;
        frame.set([...(hair ? [0, 0, 0] : inEl(x, y) ? SKIN : BG), 255], i * 4);
    }
    const out = buildEraseLayer({ conf, frame, width: W, height: H, ellipse, skinPoint: { x: 20, y: 22 }, templeWiden: TEMPLE_WIDEN });
    const px = (x, y) => Array.from(out.rgba.slice((y * W + x) * 4, (y * W + x) * 4 + 3));
    const near = (a, b) => Math.hypot(...a.map((v, k) => v - b[k])) < 60;
    assert.ok(near(px(30, 17), SKIN), `temple → skin: ${px(30, 17)}`);
    assert.ok(near(px(30, 27), BG), `cheek side → background: ${px(30, 27)}`);
});

test("defringe darkens a light rim at the cut-out edge, leaves the inside and dark strands", () => {
    const W = 30, H = 30, data = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        if (y >= 20) continue;                                  // transparent below the hairline
        const rim = y >= 17;
        data.set(rim ? [140, 120, 100, 255] : [50, 40, 30, 255], i);
    }
    data.set([10, 8, 6, 255], (19 * W + 5) * 4);               // a dark strand on the edge
    defringePixels(data, W, H);
    const at = (x, y) => Array.from(data.slice((y * W + x) * 4, (y * W + x) * 4 + 3));
    assert.ok(at(15, 19)[0] < 100, `rim pulled toward the hair: ${at(15, 19)}`);
    assert.deepEqual(at(15, 2), [50, 40, 30], "inside untouched");
    assert.deepEqual(at(5, 19), [10, 8, 6], "dark strand untouched");
});

test("grain: flat patch has none, noisy patch measures its noise", () => {
    const W = 32, H = 32, flat = new Uint8ClampedArray(W * H * 4).fill(128);
    assert.equal(estimateGrain(flat, W, H), 0);
    const noisy = new Uint8ClampedArray(W * H * 4);
    let s = 7;
    for (let i = 0; i < noisy.length; i += 4) {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        const v = 128 + ((s / 0x7fffffff) * 2 - 1) * 10 * Math.sqrt(3);   // std 10
        noisy[i] = noisy[i + 1] = noisy[i + 2] = v; noisy[i + 3] = 255;
    }
    const g = estimateGrain(noisy, W, H);
    assert.ok(g > 8 && g < 12, `≈10: ${g}`);
});
