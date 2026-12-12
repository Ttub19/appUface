import test from "node:test";
import assert from "node:assert/strict";
import { glassesPose, lensComponents, dilateMask, meanLuma, lightFactor, MIN_YAW_COS } from "../js/glassesLook.js";

const T = (yaw, angle = 0) => ({ cx: 500, cy: 300, angle, yaw, faceWidth: 400 });

test("pose: frontal face keeps the fitted scale and position", () => {
    const p = glassesPose(T(0), 0.8);
    assert.equal(p.cx, 500);
    assert.equal(p.cy, 300);
    assert.equal(p.scaleX, 0.8);
    assert.equal(p.scaleY, 0.8);
});

test("pose: on a head turn the height is restored and the frame moves toward the nose", () => {
    const right = glassesPose(T(0.4), 0.8);
    assert.ok(right.scaleY > right.scaleX, "height un-squashed");
    assert.ok(Math.abs(right.scaleY - 0.8 / Math.cos(0.4)) < 1e-9);
    assert.ok(right.cx > 500, "nose to image right -> frame shifts right");
    const left = glassesPose(T(-0.4), 0.8);
    assert.ok(left.cx < 500);
    assert.ok(Math.abs(left.scaleY - right.scaleY) < 1e-9);
});

test("pose: height stretch is capped on extreme yaw estimates", () => {
    const p = glassesPose(T(1.4), 1);
    assert.ok(Math.abs(p.scaleY - 1 / MIN_YAW_COS) < 1e-9);
});

test("pose: shift follows the eye line when the head is tilted", () => {
    const p = glassesPose(T(0.3, Math.PI / 2), 1);
    assert.ok(Math.abs(p.cx - 500) < 1e-9);
    assert.ok(p.cy > 300);
});

/** A 40x20 "frame": two closed rings (lenses) and an open-sided gap that touches the border. */
function framePhoto() {
    const w = 40, h = 20, a = new Uint8Array(w * h);
    const ring = (x0, x1) => {
        for (let x = x0; x <= x1; x++) { a[2 * w + x] = 255; a[17 * w + x] = 255; }
        for (let y = 2; y <= 17; y++) { a[y * w + x0] = 255; a[y * w + x1] = 255; }
    };
    ring(2, 17); ring(22, 37);
    a[10 * w + 10] = 255;            // a dot inside the left lens (pad/rivet) stays opaque
    return { a, w, h };
}

test("lens openings: two enclosed lenses found, the outside is not a lens", () => {
    const { a, w, h } = framePhoto();
    const { mask, components } = lensComponents(a, w, h);
    assert.equal(components.length, 2);
    assert.equal(mask[0], 0);                    // corner = outside
    assert.equal(mask[10 * w + 19], 0);          // bridge gap between lenses is outside
    assert.equal(mask[8 * w + 8], 1);            // inside left lens
    assert.equal(mask[8 * w + 30], 1);           // inside right lens
    assert.ok(components.every((c) => c.x1 - c.x0 === 13 && c.y1 - c.y0 === 13));
});

test("lens openings: rimless (nothing enclosed) gives no lens", () => {
    const w = 30, h = 10, a = new Uint8Array(w * h);
    for (let x = 0; x < w; x++) a[5 * w + x] = 255;   // a bar touching both sides
    assert.equal(lensComponents(a, w, h).components.length, 0);
});

test("lens openings: tiny holes are dropped", () => {
    const w = 20, h = 20, a = new Uint8Array(w * h).fill(255);
    a[10 * w + 10] = 0;                                 // a 1-pixel hole
    assert.equal(lensComponents(a, w, h).components.length, 0);
});

test("lens openings: an enclosed gap between a double bridge is not a third lens", () => {
    const { a, w, h } = framePhoto();
    for (let x = 17; x <= 22; x++) { a[4 * w + x] = 255; a[8 * w + x] = 255; }   // two bridge bars close a small gap
    const { components } = lensComponents(a, w, h, { minAreaRatio: 0.005 });
    assert.equal(components.length, 2);
});

test("dilate grows the mask by r", () => {
    const w = 7, h = 7, m = new Uint8Array(w * h);
    m[3 * w + 3] = 1;
    const out = dilateMask(m, w, h, 2);
    assert.equal(out.reduce((s, v) => s + v, 0), 25);
    assert.equal(out[1 * w + 1], 1);
    assert.equal(out[0], 0);
});

test("light: mean luma and brightness factor", () => {
    assert.ok(Math.abs(meanLuma(new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255])) - 0.5) < 1e-9);
    assert.ok(Number.isNaN(meanLuma(new Uint8ClampedArray([255, 255, 255, 0]))));
    assert.equal(lightFactor(0.55), 1);
    assert.equal(lightFactor(0.1), 0.7);          // dark room: dimmed, but not black
    assert.equal(lightFactor(0.95), 1.1);         // bright: capped
    assert.equal(lightFactor(NaN), 1);
});
