import test from "node:test";
import assert from "node:assert/strict";
import { compare } from "../tools/compareGolden2d3d.mjs";

test("on a real portrait, turning or nodding 10° moves the 2D numbers but not the 3D ones", () => {
    const rows = compare();
    for (const r of rows.slice(1)) {
        assert.ok(r.err.d2.ratio > 1, `${r.label}: 2D should drift (${r.err.d2.ratio})`);
        assert.ok(r.err.d3.ratio < .1, `${r.label}: 3D should hold (${r.err.d3.ratio})`);
        assert.ok(r.err.d3.lengthToWidth < r.err.d2.lengthToWidth, r.label);
    }
});
