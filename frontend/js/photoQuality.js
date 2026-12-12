/**
 * Checks a face photo in the browser before it is sent for face-shape analysis, and
 * measures a few plain face proportions to show next to the result.
 *
 * Pure functions (assessPhoto, faceProportions, describeProportions, lumaStats,
 * sharpness) run under `node --test`; checkPhoto() needs the browser (MediaPipe).
 */
import { LM, clamp } from "./landmarks.js";

const px = (lm, i, w, h) => ({ x: lm[i].x * w, y: lm[i].y * h });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** Forehead width at the temples' inner edge (MediaPipe face-oval points above the brows). */
const FOREHEAD_L = 54, FOREHEAD_R = 284;

/** Mean and spread of luma (0..255) in an RGBA buffer. */
export function lumaStats(rgba) {
    let sum = 0, sq = 0, n = 0;
    for (let i = 0; i < rgba.length; i += 4) {
        const l = .299 * rgba[i] + .587 * rgba[i + 1] + .114 * rgba[i + 2];
        sum += l; sq += l * l; n++;
    }
    if (!n) return { mean: 0, std: 0 };
    const mean = sum / n;
    return { mean, std: Math.sqrt(Math.max(0, sq / n - mean * mean)) };
}

/** Sharpness: mean absolute 4-neighbour Laplacian of luma (higher = sharper). */
export function sharpness(rgba, w, h) {
    const L = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) L[i] = .299 * rgba[i * 4] + .587 * rgba[i * 4 + 1] + .114 * rgba[i * 4 + 2];
    let sum = 0, n = 0;
    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            const i = y * w + x;
            sum += Math.abs(4 * L[i] - L[i - 1] - L[i + 1] - L[i - w] - L[i + w]); n++;
        }
    }
    return n ? sum / n : 0;
}

/**
 * Problems that make the face-shape result unreliable, most serious first.
 * @param {{faces:number, landmarks?:object[], width:number, height:number, luma?:{mean:number,std:number}, sharp?:number}} p
 *   luma / sharp are measured on the face box only.
 * @returns {{ok:boolean, blocking:boolean, issues:{id:string, text:string}[]}}
 */
export function assessPhoto({ faces, landmarks, width, height, luma, sharp }) {
    const issues = [];
    if (!faces) {
        return { ok: false, blocking: true, issues: [{ id: "no-face", text: "ไม่เห็นใบหน้าในรูป ใช้รูปหน้าตรงที่เห็นทั้งหน้า" }] };
    }
    if (faces > 1) issues.push({ id: "many-faces", text: "มีหลายคนในรูป ระบบจะอ่านหน้าที่ชัดที่สุด ควรใช้รูปที่มีคุณคนเดียว" });
    if (landmarks) {
        const eL = px(landmarks, LM.EYE_L_OUTER, width, height), eR = px(landmarks, LM.EYE_R_OUTER, width, height);
        const cL = px(landmarks, LM.CHEEK_L, width, height), cR = px(landmarks, LM.CHEEK_R, width, height);
        const nose = px(landmarks, LM.NOSE_TIP, width, height);
        const roll = Math.abs(Math.atan2(eR.y - eL.y, eR.x - eL.x) * 180 / Math.PI);
        const rollDeg = roll > 90 ? 180 - roll : roll;
        const left = dist(nose, cL), right = dist(nose, cR);
        const yaw = Math.abs(left - right) / Math.max(left + right, 1e-6);
        const faceW = dist(cL, cR) / Math.min(width, height);
        const edge = [LM.FOREHEAD, LM.CHIN, LM.CHEEK_L, LM.CHEEK_R].some((i) => {
            const p = landmarks[i];
            return p.x < .01 || p.x > .99 || p.y < .01 || p.y > .99;
        });
        if (edge) issues.push({ id: "clipped", text: "ใบหน้าเกือบหลุดขอบรูป ถ่ายให้เห็นตั้งแต่ไรผมถึงคาง" });
        if (yaw > .22) issues.push({ id: "turned", text: "หน้าหันข้าง มองตรงเข้ากล้อง" });
        if (rollDeg > 12) issues.push({ id: "tilted", text: "ศีรษะเอียง ตั้งศีรษะให้ตรง" });
        if (faceW < .18) issues.push({ id: "small", text: "หน้าเล็กเกินไปในรูป เข้าใกล้กล้องอีกหน่อย" });
    }
    if (luma) {
        if (luma.mean < 55) issues.push({ id: "dark", text: "รูปมืด ถ่ายในที่ที่มีแสงมากขึ้น" });
        else if (luma.mean > 215) issues.push({ id: "bright", text: "รูปสว่างจ้าเกินไป เลี่ยงแสงแรงที่หน้า" });
    }
    if (Number.isFinite(sharp) && sharp < 2.2) issues.push({ id: "blurry", text: "รูปเบลอ ถือกล้องให้นิ่งหรือเช็ดเลนส์" });
    return { ok: issues.length === 0, blocking: false, issues };
}

/**
 * Plain proportions from the landmarks (landmark 10 to chin for the length, so the
 * length:width values are lower than ones measured from the hairline).
 */
export function faceProportions(landmarks, width, height) {
    const p = (i) => px(landmarks, i, width, height);
    const cheek = dist(p(LM.CHEEK_L), p(LM.CHEEK_R));
    if (cheek <= 0) return null;
    return {
        lengthToWidth: dist(p(LM.FOREHEAD), p(LM.CHIN)) / cheek,
        jawToCheek: dist(p(LM.JAW_L), p(LM.JAW_R)) / cheek,
        foreheadToCheek: dist(p(FOREHEAD_L), p(FOREHEAD_R)) / cheek,
    };
}

/** One short Thai line per proportion. Bands set from MediaPipe on frontal photos (10→chin / cheek ≈ 1.11 round … 1.23 oblong). */
export function describeProportions(m) {
    if (!m) return [];
    const band = (v, lo, hi, low, mid, high) => (v < lo ? low : v > hi ? high : mid);
    return [
        { id: "length", label: "ความยาว : ความกว้างหน้า", value: m.lengthToWidth,
          text: band(m.lengthToWidth, 1.13, 1.22, "หน้าค่อนข้างสั้นและกว้าง", "ความยาวกับความกว้างสมดุล", "หน้าค่อนข้างยาว") },
        { id: "jaw", label: "กราม : โหนกแก้ม", value: m.jawToCheek,
          text: band(m.jawToCheek, .79, .86, "คางเรียว กรามแคบกว่าโหนกแก้มชัด", "กรามแคบกว่าโหนกแก้มเล็กน้อย", "กรามกว้างใกล้เคียงโหนกแก้ม") },
        { id: "forehead", label: "หน้าผาก : โหนกแก้ม", value: m.foreheadToCheek,
          text: band(m.foreheadToCheek, .82, .93, "หน้าผากแคบกว่าโหนกแก้ม", "หน้าผากกว้างพอ ๆ กับช่วงกลางหน้า", "หน้าผากกว้าง") },
    ].map((r) => ({ ...r, value: clamp(r.value, 0, 3) }));
}

// ---------------------------------------------------------------- browser part
let landmarkerPromise = null;

async function landmarker() {
    landmarkerPromise ??= (async () => {
        const { loadVision, createTask, FACE_LANDMARKER_MODEL } = await import("./mediapipeTasks.js");
        const { vision, fileset } = await loadVision();
        return createTask(vision.FaceLandmarker, fileset, {
            baseOptions: { modelAssetPath: FACE_LANDMARKER_MODEL },
            runningMode: "IMAGE",
            numFaces: 2,
        });
    })().catch((error) => { landmarkerPromise = null; throw error; });
    return landmarkerPromise;
}

/**
 * Loads a data URL and checks it. Resolves to { ...assessPhoto(), proportions } or null when
 * the checker itself can't run (no WebGL/WASM, offline CDN): then the photo is sent unchecked.
 */
export async function checkPhoto(dataUrl) {
    try {
        // onload, not img.decode(): decode() never settles for a detached image in some embedded browsers
        const img = await new Promise((resolve, reject) => {
            const im = new Image();
            im.onload = () => resolve(im);
            im.onerror = () => reject(new Error("unreadable image"));
            im.src = dataUrl;
        });
        const k = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
        const w = Math.round(img.naturalWidth * k), h = Math.round(img.naturalHeight * k);
        const c = document.createElement("canvas");
        c.width = w; c.height = h;
        const ctx = c.getContext("2d", { willReadFrequently: true });
        ctx.drawImage(img, 0, 0, w, h);
        const result = (await landmarker()).detect(c);
        const all = result.faceLandmarks || [];
        // biggest face first
        const size = (lm) => Math.abs(lm[LM.CHEEK_R].x - lm[LM.CHEEK_L].x);
        const landmarks = [...all].sort((a, b) => size(b) - size(a))[0];
        let luma, sharp;
        if (landmarks) {
            const xs = landmarks.map((p) => p.x * w), ys = landmarks.map((p) => p.y * h);
            const x0 = clamp(Math.floor(Math.min(...xs)), 0, w - 1), y0 = clamp(Math.floor(Math.min(...ys)), 0, h - 1);
            const x1 = clamp(Math.ceil(Math.max(...xs)), x0 + 1, w), y1 = clamp(Math.ceil(Math.max(...ys)), y0 + 1, h);
            const box = ctx.getImageData(x0, y0, x1 - x0, y1 - y0);
            luma = lumaStats(box.data);
            sharp = sharpness(box.data, box.width, box.height);
        }
        const verdict = assessPhoto({ faces: all.length, landmarks, width: w, height: h, luma, sharp });
        return { ...verdict, proportions: landmarks ? faceProportions(landmarks, w, h) : null };
    } catch (error) {
        console.warn("photo check unavailable, sending the photo unchecked", error);
        return null;
    }
}
