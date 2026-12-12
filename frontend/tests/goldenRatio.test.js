import { test } from "node:test";
import assert from "node:assert/strict";
import { GoldenRatioCalc, GoldenRatioStabilizer, DEFAULT_HAIRLINE_LIFT, goldenGuides } from "../js/goldenRatioCalc.js";
import { LM } from "../js/landmarks.js";

const PHI = (1 + Math.sqrt(5)) / 2;
const close = (a, b, eps = 1e-6, msg) => assert.ok(Math.abs(a - b) < eps, msg || `${a} ≈ ${b}`);

/** A face that hits every target: thirds, φ length:width, equal fifths, mouth = φ × nose. */
function idealFace() {
    const lm = Array.from({ length: 478 }, () => ({ x: .5, y: .5, z: 0 }));
    const p = (i, x, y) => { lm[i] = { x, y, z: 0 }; };
    const W = .4, H = W * PHI, top = .1;          // face width .4, length .647 (hairline → chin)
    const fifth = W / 5, x0 = .5 - W / 2;
    const hair = top, glab = top + H / 3, base = top + 2 * H / 3, chin = top + H;
    const lift = .05;                              // landmark 10 sits .05 below the hairline
    p(LM.FOREHEAD, .5, hair + lift); p(LM.GLABELLA, .5, glab + .01); p(LM.BROW_MID, .5, glab); p(LM.NOSE_BRIDGE, .5, glab + .03);
    p(LM.NOSE_TIP, .5, base - .03); p(LM.NOSE_BASE, .5, base); p(LM.CHIN, .5, chin);
    p(LM.CHEEK_L, x0, .33); p(LM.CHEEK_R, x0 + W, .33);
    p(LM.TEMPLE_L, x0 + .025, .3); p(LM.TEMPLE_R, x0 + W - .025, .3);   // temple width .35
    p(LM.EYE_L_OUTER, x0 + fifth, .33); p(LM.EYE_L_INNER, x0 + 2 * fifth, .33);
    p(LM.EYE_R_INNER, x0 + 3 * fifth, .33); p(LM.EYE_R_OUTER, x0 + 4 * fifth, .33);
    p(LM.BROW_L_OUTER, x0 + fifth, .29); p(LM.BROW_L_INNER, x0 + 2 * fifth, .29);
    p(LM.BROW_R_INNER, x0 + 3 * fifth, .29); p(LM.BROW_R_OUTER, x0 + 4 * fifth, .29);
    const nose = .07, mouth = nose * PHI;
    p(LM.NOSE_ALA_L, .5 - nose / 2, base - .01); p(LM.NOSE_ALA_R, .5 + nose / 2, base - .01);
    p(LM.MOUTH_L, .5 - mouth / 2, base + .07); p(LM.MOUTH_R, .5 + mouth / 2, base + .07);
    p(LM.JAW_L, x0 + .04, chin - .12); p(LM.JAW_R, x0 + W - .04, chin - .12);
    return { lm, lift: lift / .35 };
}

test("every target hit → every score ~100 when the hairline is measured", () => {
    const { lm, lift } = idealFace();
    const r = GoldenRatioCalc.compute(lm, 1000, 1000, { hairlineLift: lift });
    assert.equal(r.quality.isUsable, true, r.quality.reasons.join());
    r.thirds.forEach((t) => close(t, 100 / 3, 1e-6));
    close(r.ratio, PHI, 1e-6);
    r.fifths.forEach((v) => close(v, 20, 1e-6));
    close(r.eyeSpacing, 1, 1e-6);
    close(r.mouthNose, PHI, 1e-6);
    assert.ok(r.overall > 99.9, `${r.overall}`);
    assert.equal(r.hairlineEstimated, false);
});

test("landmark 10 alone makes the forehead short; the hairline fixes it", () => {
    const { lm } = idealFace();
    const at10 = GoldenRatioCalc.compute(lm, 1000, 1000, { hairlineLift: 0 });
    assert.ok(at10.thirds[0] < 30, `forehead from landmark 10: ${at10.thirds[0]}`);
    const est = GoldenRatioCalc.compute(lm, 1000, 1000);
    assert.equal(est.hairlineEstimated, true);
    close(est.hairlineLift, DEFAULT_HAIRLINE_LIFT, 1e-12);
    assert.ok(est.thirds[0] > at10.thirds[0]);
});

test("nodding (pitch) and turning (yaw) in 3D barely change the measurements", () => {
    const { lm, lift } = idealFace();
    const base = GoldenRatioCalc.compute(lm, 1000, 1000, { hairlineLift: lift });
    // give the face depth (nose forward, cheeks back), then rotate it about the x and y axes
    const depth = (p, i) => ({ ...p, z: [LM.NOSE_TIP, LM.NOSE_BASE].includes(i) ? -.06 : [LM.CHEEK_L, LM.CHEEK_R, LM.TEMPLE_L, LM.TEMPLE_R].includes(i) ? .05 : 0 });
    const rot = (pts, pitch, yaw) => pts.map((p) => {
        let x = p.x - .5, y = p.y - .4, z = p.z;
        [y, z] = [y * Math.cos(pitch) - z * Math.sin(pitch), y * Math.sin(pitch) + z * Math.cos(pitch)];
        [x, z] = [x * Math.cos(yaw) + z * Math.sin(yaw), -x * Math.sin(yaw) + z * Math.cos(yaw)];
        return { x: x + .5, y: y + .4, z };
    });
    const deep = lm.map(depth);
    const flat = GoldenRatioCalc.compute(deep, 1000, 1000, { hairlineLift: lift });
    const tilted = GoldenRatioCalc.compute(rot(deep, .3, .15), 1000, 1000, { hairlineLift: lift });
    for (let i = 0; i < 3; i++) close(tilted.thirds[i], flat.thirds[i], .3, `third ${i}: ${tilted.thirds[i]} vs ${flat.thirds[i]}`);
    close(tilted.ratio, flat.ratio, .01);
    close(flat.ratio, base.ratio, .01);
    assert.ok(tilted.quality.pitchDeg > 10, `pitch seen: ${tilted.quality.pitchDeg}`);
    // without the 3D frame the same nod would shrink the face length by cos(.3)
    const projected = rot(deep, .3, 0).map((p) => ({ ...p, z: 0 }));
    const r2d = GoldenRatioCalc.compute(projected, 1000, 1000, { hairlineLift: lift });
    assert.ok(Math.abs(r2d.ratio - flat.ratio) > .03, "2D-only would be off");
});

test("missing nose wings → mouth:nose skipped, overall still computed", () => {
    const { lm, lift } = idealFace();
    lm[LM.NOSE_ALA_L] = undefined;
    const r = GoldenRatioCalc.compute(lm, 1000, 1000, { hairlineLift: lift });
    assert.equal(r.mouthNose, null);
    assert.equal(r.mouthNoseScore, null);
    assert.ok(r.overall > 99.9);
});

test("stabiliser keeps the new metrics and the estimated-hairline flag", () => {
    const { lm, lift } = idealFace();
    const s = new GoldenRatioStabilizer({ minSamples: 3 });
    const measured = GoldenRatioCalc.compute(lm, 1000, 1000, { hairlineLift: lift });
    const estimated = GoldenRatioCalc.compute(lm, 1000, 1000);
    s.push(measured); s.push(measured);
    const out = s.push(estimated);
    assert.equal(out.stable, true);
    assert.equal(out.hairlineEstimated, false, "2 of 3 measured");
    out.fifths.forEach((v) => close(v, 20, 1e-6));
    close(out.mouthNose, PHI, 1e-6);
});

test("guides: thirds lines sit at hairline / brow line / nose base / chin heights", () => {
    const { lm, lift } = idealFace();
    const g = goldenGuides(lm, 1000, 1000, lift);
    assert.equal(g.thirds.length, 4);
    assert.equal(g.fifths.length, 6);
    close(g.thirds[0].a.y, 100, 1e-6);                     // hairline .1
    close(g.thirds[3].a.y, (.1 + .4 * PHI) * 1000, 1e-6);   // chin
    close(g.fifths[0].a.x, 300, 1e-6);                      // left cheek
    close(g.fifths[5].a.x, 700, 1e-6);
});
