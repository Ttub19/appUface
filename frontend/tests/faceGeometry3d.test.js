import test from "node:test";
import assert from "node:assert/strict";
import { toPixel3D, dist3D, headPose, faceRatios, checkPose, PoseHold, rotatePoints, FACE_POINTS as P, dist2D } from "../js/faceGeometry.js";
import { LandmarkSmoother } from "../js/landmarkSmoother.js";

/** A frontal face in pixels (600x600 frame): cheeks behind the face plane, nose in front. */
function frontal() {
    const pts = Array.from({ length: 478 }, () => ({ x: 300, y: 300, z: 0 }));
    const s = (i, x, y, z) => { pts[i] = { x, y, z }; };
    s(P.FOREHEAD, 300, 160, 10); s(P.CHIN, 300, 460, 10);
    s(P.CHEEK_L, 180, 300, 40); s(P.CHEEK_R, 420, 300, 40);
    s(P.EYE_L_OUTER, 220, 260, 15); s(P.EYE_R_OUTER, 380, 260, 15);
    s(P.FOREHEAD_L, 200, 190, 30); s(P.FOREHEAD_R, 400, 190, 30);
    s(P.JAW_L, 210, 400, 30); s(P.JAW_R, 390, 400, 30);
    s(1, 300, 330, -40);
    return pts;
}
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b}`);

test("toPixel3D scales z by the width", () => {
    const [p] = toPixel3D([{ x: .5, y: .25, z: -.1 }], 640, 480);
    assert.deepEqual(p, { x: 320, y: 120, z: -64 });
    assert.throws(() => toPixel3D([], 0, 10));
});

test("dist3D includes depth", () => {
    assert.equal(dist3D({ x: 0, y: 0, z: 0 }, { x: 3, y: 4, z: 12 }), 13);
    assert.equal(dist2D({ x: 0, y: 0, z: 0 }, { x: 3, y: 4, z: 12 }), 5);
});

test("frontal face: pose near zero and the gate passes", () => {
    const pose = headPose(frontal(), { pitchNeutralDeg: 0 });
    near(pose.yaw, 0, 1e-9, "yaw"); near(pose.pitch, 0, 1e-9, "pitch"); near(pose.roll, 0, 1e-9, "roll");
    assert.equal(checkPose(frontal(), 600).ok, true);
});

test("rotated faces give the right angle and sign", () => {
    for (const deg of [10, 20]) {
        const left = headPose(rotatePoints(frontal(), { yawDeg: deg }), { pitchNeutralDeg: 0 });
        const right = headPose(rotatePoints(frontal(), { yawDeg: -deg }), { pitchNeutralDeg: 0 });
        near(Math.abs(left.yaw), deg, 1e-6, "yaw size"); assert.ok(left.yaw * right.yaw < 0, "yaw sign flips");
        near(headPose(rotatePoints(frontal(), { pitchDeg: deg }), { pitchNeutralDeg: 0 }).pitch, deg, 1e-6, "pitch");
        near(headPose(rotatePoints(frontal(), { pitchDeg: -deg }), { pitchNeutralDeg: 0 }).pitch, -deg, 1e-6, "pitch down");
        near(headPose(rotatePoints(frontal(), { rollDeg: deg }), { pitchNeutralDeg: 0 }).roll, deg, 1e-6, "roll");
    }
    const m = headPose(rotatePoints(frontal(), { yawDeg: 10 }), { mirrored: true, pitchNeutralDeg: 0 });
    near(m.yaw, -headPose(rotatePoints(frontal(), { yawDeg: 10 }), { pitchNeutralDeg: 0 }).yaw, 1e-9, "mirrored yaw");
});

test("pose gate reports the main issue", () => {
    assert.equal(checkPose(rotatePoints(frontal(), { yawDeg: 20 }), 600).issue, "yaw");
    assert.equal(checkPose(rotatePoints(frontal(), { pitchDeg: 20 }), 600).issue, "pitch");
    assert.equal(checkPose(rotatePoints(frontal(), { rollDeg: 15 }), 600).issue, "roll");
    assert.equal(checkPose(frontal(), 2000).issue, "small");
});

test("faceRatios from 3D distances", () => {
    const r = faceRatios(frontal());
    near(r.lengthToWidth, 300 / 240, 1e-9, "length");
    near(r.foreheadToCheek, 200 / 240, 1e-9, "forehead");
    near(r.jawToCheek, 180 / 240, 1e-9, "jaw");
    const turned = rotatePoints(frontal(), { yawDeg: 10 });
    near(faceRatios(turned).lengthToWidth, r.lengthToWidth, 1e-9, "3D unchanged by rotation");
    assert.ok(faceRatios(turned, dist2D).lengthToWidth > r.lengthToWidth + .01, "2D drifts when turned");
});

test("hold timer needs continuous passes", () => {
    const h = new PoseHold(500);
    assert.equal(h.update(true, 0).ready, false);
    assert.equal(h.update(true, 400).ready, false);
    assert.equal(h.update(false, 450).ready, false);
    h.update(true, 500);
    assert.equal(h.update(true, 1000).ready, true);
});

test("smoother: per-point median ignores an outlier frame", () => {
    const s = new LandmarkSmoother(5);
    for (let i = 0; i < 4; i++) s.push([{ x: 10 + i, y: 20, z: 1 }]);
    s.push([{ x: 999, y: -999, z: 50 }]);
    assert.equal(s.full, true);
    assert.deepEqual(s.value()[0], { x: 12, y: 20, z: 1 });
    for (let i = 0; i < 5; i++) s.push([{ x: 1, y: 2, z: 3 }]);
    assert.deepEqual(s.value()[0], { x: 1, y: 2, z: 3 });      // ring buffer dropped old frames
    assert.equal(s.count, 5);
    s.push([{ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }]);
    assert.equal(s.count, 1);                                    // new point count restarts
});
