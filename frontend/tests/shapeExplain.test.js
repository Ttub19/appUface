import test from "node:test";
import assert from "node:assert/strict";
import { explainShape, ratioLevels, shapeScores } from "../js/shapeExplain.js";

const long = { lengthToWidth: 1.4, foreheadToCheek: .88, jawToCheek: .83 };
const roundish = { lengthToWidth: 1.08, foreheadToCheek: .88, jawToCheek: .84 };

test("levels and scores", () => {
    assert.deepEqual(ratioLevels(long), { length: "high", jaw: "mid", forehead: "mid" });
    const s = shapeScores(ratioLevels(long));
    assert.equal(s.oblong, 1);
    assert.ok(s.round < 1);
});

test("supporting sentences name the predicted shape and the numbers", () => {
    const r = explainShape("oblong", long);
    assert.deepEqual(r.support, ["ใบหน้ายาวกว่ากว้าง 1.40 เท่า สอดคล้องกับหน้ายาว"]);
    assert.equal(r.note, null);
    const rr = explainShape("round", roundish);
    assert.equal(rr.support.length, 2);
    assert.equal(rr.note, null);
});

test("a clear contradiction gives a soft note, never a different answer", () => {
    const r = explainShape("round", long);
    assert.deepEqual(r.support, ["กรามแคบกว่าโหนกแก้มเล็กน้อย (83%) สอดคล้องกับหน้ากลม"]);
    assert.match(r.note, /ใกล้เคียงทั้งหน้ากลมและหน้ายาว/);
});

test("no ratios or unknown shape -> nothing to explain", () => {
    assert.deepEqual(explainShape("oval", null), { support: [], note: null, scores: null });
    assert.deepEqual(explainShape("diamond", long).support, []);
});
