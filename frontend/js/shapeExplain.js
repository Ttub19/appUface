/**
 * Explains a face-shape prediction with the measured proportions (pure functions).
 *
 * The CNN's prediction always stands: the proportions only say which measurements agree with
 * it, and add a soft note when they point more clearly at another shape. They never change
 * the result.
 */
import { RATIO_BANDS } from "./faceConfig.js";

export const SHAPE_NAMES_TH = Object.freeze({
    oval: "หน้ารูปไข่", round: "หน้ากลม", square: "หน้าเหลี่ยม", heart: "หน้ารูปหัวใจ", oblong: "หน้ายาว",
});

/** "low" | "mid" | "high" for each proportion (bands in faceConfig.RATIO_BANDS). */
export function ratioLevels(r) {
    const level = (v, [lo, hi]) => (v < lo ? "low" : v > hi ? "high" : "mid");
    return {
        length: level(r.lengthToWidth, RATIO_BANDS.lengthToWidth),
        jaw: level(r.jawToCheek, RATIO_BANDS.jawToCheek),
        forehead: level(r.foreheadToCheek, RATIO_BANDS.foreheadToCheek),
    };
}

/** What each shape typically looks like in these three proportions: [cue, allowed levels]. */
const SIGNATURES = {
    oblong: [["length", ["high"]]],
    round: [["length", ["low"]], ["jaw", ["mid", "high"]]],
    square: [["jaw", ["high"]], ["length", ["low", "mid"]]],
    oval: [["length", ["mid"]], ["jaw", ["low", "mid"]]],
    heart: [["jaw", ["low"]], ["forehead", ["mid", "high"]]],
};

/** Agreement of the proportions with each shape: +1 per matching cue, −1 per contradicting one. */
export function shapeScores(levels) {
    const out = {};
    for (const [shape, cues] of Object.entries(SIGNATURES)) {
        out[shape] = cues.reduce((s, [cue, ok]) => s + (ok.includes(levels[cue]) ? 1 : -1), 0);
    }
    return out;
}

const pct = (v) => `${Math.round(v * 100)}%`;
const x2 = (v) => v.toFixed(2);

function cueSentence(cue, level, r, name) {
    if (cue === "length") {
        if (level === "high") return `ใบหน้ายาวกว่ากว้าง ${x2(r.lengthToWidth)} เท่า สอดคล้องกับ${name}`;
        if (level === "low") return `ใบหน้ายาวเพียง ${x2(r.lengthToWidth)} เท่าของความกว้าง (ค่อนข้างสั้นและกว้าง) สอดคล้องกับ${name}`;
        return `ความยาวต่อความกว้าง ${x2(r.lengthToWidth)} เท่า อยู่ในช่วงสมดุล สอดคล้องกับ${name}`;
    }
    if (cue === "jaw") {
        if (level === "high") return `กรามกว้าง ${pct(r.jawToCheek)} ของโหนกแก้ม (ใกล้เคียงกัน) สอดคล้องกับ${name}`;
        if (level === "low") return `กรามแคบเพียง ${pct(r.jawToCheek)} ของโหนกแก้ม คางเรียว สอดคล้องกับ${name}`;
        return `กรามแคบกว่าโหนกแก้มเล็กน้อย (${pct(r.jawToCheek)}) สอดคล้องกับ${name}`;
    }
    if (level === "low") return `หน้าผากแคบกว่าโหนกแก้ม (${pct(r.foreheadToCheek)}) สอดคล้องกับ${name}`;
    return `หน้าผากกว้าง ${pct(r.foreheadToCheek)} ของโหนกแก้ม สอดคล้องกับ${name}`;
}

/**
 * @param {string} shape predicted shape id (oval | round | square | heart | oblong)
 * @param {{lengthToWidth:number, foreheadToCheek:number, jawToCheek:number}|null} ratios
 * @returns {{support:string[], note:string|null, scores:object|null}}
 */
export function explainShape(shape, ratios) {
    if (!ratios || !SIGNATURES[shape]) return { support: [], note: null, scores: null };
    const levels = ratioLevels(ratios);
    const scores = shapeScores(levels);
    const name = SHAPE_NAMES_TH[shape];
    const support = SIGNATURES[shape]
        .filter(([cue, ok]) => ok.includes(levels[cue]))
        .map(([cue]) => cueSentence(cue, levels[cue], ratios, name));
    let note = null;
    const [rival, rivalScore] = Object.entries(scores)
        .filter(([s]) => s !== shape)
        .sort((a, b) => b[1] - a[1])[0];
    if (scores[shape] <= 0 && rivalScore >= 1) {
        note = `สัดส่วนใกล้เคียงทั้ง${name}และ${SHAPE_NAMES_TH[rival]} ผลด้านบนมาจากโมเดลที่ดูทั้งใบหน้า`;
    } else if (!support.length) {
        note = "สัดส่วนที่วัดได้ไม่ได้ชี้ชัดไปทางใด ผลด้านบนมาจากโมเดลที่ดูทั้งใบหน้า";
    }
    return { support, note, scores };
}
