import test from "node:test";
import assert from "node:assert/strict";
import { assessPhoto, faceProportions, describeProportions, lumaStats, sharpness } from "../js/photoQuality.js";
import { LM } from "../js/landmarks.js";

function face() {
    const lm = Array.from({ length: 478 }, () => ({ x: .5, y: .5, z: 0 }));
    const p = (i, x, y) => { lm[i] = { x, y, z: 0 }; };
    p(LM.FOREHEAD, .5, .2); p(LM.CHIN, .5, .8); p(LM.NOSE_TIP, .5, .5);
    p(LM.CHEEK_L, .3, .5); p(LM.CHEEK_R, .7, .5);
    p(LM.JAW_L, .34, .7); p(LM.JAW_R, .66, .7);
    p(LM.EYE_L_OUTER, .36, .42); p(LM.EYE_R_OUTER, .64, .42);
    p(54, .33, .3); p(284, .67, .3);
    return lm;
}
const ok = { width: 600, height: 600, luma: { mean: 130, std: 40 }, sharp: 8 };
const ids = (r) => r.issues.map((i) => i.id);

test("no face blocks the scan", () => {
    const r = assessPhoto({ faces: 0, ...ok });
    assert.equal(r.blocking, true);
    assert.deepEqual(ids(r), ["no-face"]);
});

test("a good frontal photo passes", () => {
    const r = assessPhoto({ faces: 1, landmarks: face(), ...ok });
    assert.equal(r.ok, true);
    assert.equal(r.blocking, false);
});

test("turned, tilted, dark, blurry and several faces are flagged but not blocking", () => {
    const f = face();
    f[LM.NOSE_TIP] = { x: .62, y: .5, z: 0 };
    f[LM.EYE_R_OUTER] = { x: .64, y: .52, z: 0 };
    const r = assessPhoto({ faces: 2, landmarks: f, width: 600, height: 600, luma: { mean: 30, std: 10 }, sharp: 1 });
    assert.equal(r.blocking, false);
    for (const id of ["many-faces", "turned", "tilted", "dark", "blurry"]) assert.ok(ids(r).includes(id), id);
});

test("face at the edge or tiny is flagged", () => {
    const f = face();
    f[LM.CHIN] = { x: .5, y: 1, z: 0 };
    assert.ok(ids(assessPhoto({ faces: 1, landmarks: f, ...ok })).includes("clipped"));
    const small = face().map((q) => ({ x: .5 + (q.x - .5) * .3, y: .5 + (q.y - .5) * .3, z: 0 }));
    assert.ok(ids(assessPhoto({ faces: 1, landmarks: small, ...ok })).includes("small"));
});

test("proportions and their descriptions", () => {
    const m = faceProportions(face(), 600, 600);
    assert.ok(Math.abs(m.lengthToWidth - 1.5) < 1e-9);
    assert.ok(Math.abs(m.jawToCheek - .8) < 1e-9);
    assert.ok(Math.abs(m.foreheadToCheek - .85) < 1e-9);
    const rows = describeProportions(m);
    assert.deepEqual(rows.map((r) => r.id), ["length", "jaw", "forehead"]);
    assert.equal(rows[0].text, "หน้าค่อนข้างยาว");
    assert.deepEqual(describeProportions(null), []);
});

test("luma and sharpness", () => {
    const flat = new Uint8ClampedArray(8 * 8 * 4).fill(200);
    assert.ok(Math.abs(lumaStats(flat).mean - 200) < 1e-6);
    assert.equal(sharpness(flat, 8, 8), 0);
    const checker = new Uint8ClampedArray(8 * 8 * 4);
    for (let i = 0; i < 64; i++) { const v = ((i % 8) + Math.floor(i / 8)) % 2 ? 255 : 0; checker.fill(v, i * 4, i * 4 + 3); checker[i * 4 + 3] = 255; }
    assert.ok(sharpness(checker, 8, 8) > 100);
});
