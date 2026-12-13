/**
 * Golden ratio + face proportions measured in 2D (image plane) vs 3D (with MediaPipe depth)
 * on a real frontal portrait, then on the same landmarks turned / nodded by a known angle.
 * A measure that ignores head pose should not change when the head turns.
 *
 *   node tools/compareGolden2d3d.mjs            -> markdown table on stdout
 *   node tools/compareGolden2d3d.mjs --json     -> raw numbers
 *
 * Landmarks: tests/fixtures/portrait-landmarks.json (MediaPipe Face Landmarker, face_landmarker.task,
 * on assets/images/login-portrait.jpg). The turned versions rotate those 3D points about the face
 * centre and project them back (orthographic), so they isolate the effect of pose from everything
 * else (lighting, expression, landmark noise).
 */
import { readFileSync } from "node:fs";
import { GoldenRatioCalc } from "../js/goldenRatioCalc.js";
import { toPixel3D, rotatePoints, faceRatios, dist2D, dist3D } from "../js/faceGeometry.js";

const here = new URL(".", import.meta.url);
const fx = JSON.parse(readFileSync(new URL("../tests/fixtures/portrait-landmarks.json", here), "utf8"));
const { w, h, lm } = fx.photos["login-portrait.jpg"];
const base = lm.map(([x, y, z]) => ({ x, y, z }));
const HAIRLINE = 0.2;   // same fixed hairline for every case, so only the pose differs

export const POSES = [
    { label: "หน้าตรง", yawDeg: 0, pitchDeg: 0 },
    { label: "หันข้าง +10°", yawDeg: 10, pitchDeg: 0 },
    { label: "หันข้าง −10°", yawDeg: -10, pitchDeg: 0 },
    { label: "ก้ม/เงย 10°", yawDeg: 0, pitchDeg: 10 },
    { label: "หันข้าง 20°", yawDeg: 20, pitchDeg: 0 },
];

function posed(p) {
    const px = rotatePoints(toPixel3D(base, w, h), p);
    return px.map((q) => ({ x: q.x / w, y: q.y / h, z: q.z / w }));
}

function measure(points, mode) {
    const g = GoldenRatioCalc.compute(points, w, h, { hairlineLift: HAIRLINE, measure: mode });
    const r = faceRatios(toPixel3D(points, w, h), mode === "2d" ? dist2D : dist3D);
    return { ratio: g.ratio, upperThird: g.thirds[0], fifthsScore: g.fifthsScore, overall: g.overall,
             lengthToWidth: r.lengthToWidth, jawToCheek: r.jawToCheek };
}

export function compare() {
    const rows = POSES.map((p) => {
        const pts = posed(p);
        return { ...p, d2: measure(pts, "2d"), d3: measure(pts, "3d") };
    });
    const ref = rows[0];
    for (const r of rows) {
        r.err = {};
        for (const mode of ["d2", "d3"]) {
            r.err[mode] = {
                ratio: Math.abs(r[mode].ratio - ref[mode].ratio) / ref[mode].ratio * 100,
                lengthToWidth: Math.abs(r[mode].lengthToWidth - ref[mode].lengthToWidth) / ref[mode].lengthToWidth * 100,
                overall: Math.abs(r[mode].overall - ref[mode].overall),
            };
        }
    }
    return rows;
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/").split("/").pop())) {
    const rows = compare();
    if (process.argv.includes("--json")) { console.log(JSON.stringify(rows, null, 2)); process.exit(0); }
    const f = (v, d = 3) => v.toFixed(d);
    console.log("| ท่าทาง | Golden ratio (ยาว:กว้าง) 2D | 3D | เพี้ยนจากหน้าตรง 2D | 3D | ยาว÷กว้าง (10–152 / 234–454) 2D | 3D | เพี้ยน 2D | 3D | คะแนนรวม 2D | 3D |");
    console.log("|---|---|---|---|---|---|---|---|---|---|---|");
    for (const r of rows) {
        console.log(`| ${r.label} | ${f(r.d2.ratio)} | ${f(r.d3.ratio)} | ${f(r.err.d2.ratio, 2)}% | ${f(r.err.d3.ratio, 2)}% | ${f(r.d2.lengthToWidth)} | ${f(r.d3.lengthToWidth)} | ${f(r.err.d2.lengthToWidth, 2)}% | ${f(r.err.d3.lengthToWidth, 2)}% | ${f(r.d2.overall, 1)} | ${f(r.d3.overall, 1)} |`);
    }
}
