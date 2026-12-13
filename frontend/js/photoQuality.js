/**
 * Checks a face photo in the browser before it is sent for face-shape analysis, and
 * measures a few plain face proportions to show next to the result.
 *
 * Pure functions (assessPhoto, faceProportions, describeProportions, lumaStats,
 * sharpness) run under `node --test`; checkPhoto() needs the browser (MediaPipe).
 */
import { LM, clamp } from "./landmarks.js";
import { toPixel3D, checkPose, faceRatios } from "./faceGeometry.js";
import { POSE_GATE, RATIO_BANDS } from "./faceConfig.js";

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

/** Upload messages per pose-gate issue (the photo can still be sent after confirming). */
const POSE_ISSUES = {
    small: { id: "small", text: "หน้าเล็กเกินไปในรูป ใช้รูปที่ถ่ายใกล้กว่านี้" },
    yaw: { id: "turned", text: "หน้าหันข้าง ควรใช้รูปที่หันหน้าตรงเข้าหากล้อง" },
    pitch: { id: "nodding", text: "หน้าก้มหรือเงย ควรใช้รูปที่มองตรงระดับสายตา" },
    roll: { id: "tilted", text: "ศีรษะเอียง ควรใช้รูปที่ตั้งศีรษะตรง" },
};
/** Uploaded photos are often half-body shots; the server crops the face, so allow a smaller face than the live camera. */
const UPLOAD_GATE = { ...POSE_GATE, minFaceWidthFrac: POSE_GATE.minFaceWidthFracUpload };

/**
 * Problems that make the face-shape result unreliable, most serious first.
 * @param {{faces:number, landmarks?:object[], width:number, height:number, luma?:{mean:number,std:number}, sharp?:number}} p
 *   landmarks are MediaPipe's normalised points; luma / sharp are measured on the face box only.
 * @returns {{ok:boolean, blocking:boolean, poseOk:boolean, pose:object|null, issues:{id:string, text:string}[]}}
 */
export function assessPhoto({ faces, landmarks, width, height, luma, sharp }) {
    const issues = [];
    if (!faces) {
        return { ok: false, blocking: true, poseOk: false, pose: null, issues: [{ id: "no-face", text: "ไม่เห็นใบหน้าในรูป ใช้รูปหน้าตรงที่เห็นทั้งหน้า" }] };
    }
    if (faces > 1) issues.push({ id: "many-faces", text: "มีหลายคนในรูป ระบบจะอ่านหน้าที่ชัดที่สุด ควรใช้รูปที่มีคุณคนเดียว" });
    let pose = null, poseOk = true;
    if (landmarks) {
        const edge = [LM.FOREHEAD, LM.CHIN, LM.CHEEK_L, LM.CHEEK_R].some((i) => {
            const p = landmarks[i];
            return p.x < .01 || p.x > .99 || p.y < .01 || p.y > .99;
        });
        if (edge) issues.push({ id: "clipped", text: "ใบหน้าเกือบหลุดขอบรูป ถ่ายให้เห็นตั้งแต่ไรผมถึงคาง" });
        const gate = checkPose(toPixel3D(landmarks, width, height), width, { gate: UPLOAD_GATE });
        pose = { ...gate.pose, widthFrac: gate.widthFrac };
        poseOk = gate.ok;
        if (!gate.ok) issues.push(POSE_ISSUES[gate.issue]);
    }
    if (luma) {
        if (luma.mean < 55) issues.push({ id: "dark", text: "รูปมืด ถ่ายในที่ที่มีแสงมากขึ้น" });
        else if (luma.mean > 215) issues.push({ id: "bright", text: "รูปสว่างจ้าเกินไป เลี่ยงแสงแรงที่หน้า" });
    }
    if (Number.isFinite(sharp) && sharp < 2.2) issues.push({ id: "blurry", text: "รูปเบลอ ถือกล้องให้นิ่งหรือเช็ดเลนส์" });
    return { ok: issues.length === 0, blocking: false, poseOk, pose, issues };
}

/** Face proportions from one photo (3D distances; length is landmark 10 → chin, below the hairline). */
export function faceProportions(landmarks, width, height) {
    return faceRatios(toPixel3D(landmarks, width, height));
}

/** One short Thai line per proportion (bands in faceConfig.RATIO_BANDS). */
export function describeProportions(m) {
    if (!m) return [];
    const band = (v, [lo, hi], low, mid, high) => (v < lo ? low : v > hi ? high : mid);
    return [
        { id: "length", label: "ความยาว : ความกว้างหน้า", value: m.lengthToWidth,
          text: band(m.lengthToWidth, RATIO_BANDS.lengthToWidth, "หน้าค่อนข้างสั้นและกว้าง", "ความยาวกับความกว้างสมดุล", "หน้าค่อนข้างยาว") },
        { id: "jaw", label: "กราม : โหนกแก้ม", value: m.jawToCheek,
          text: band(m.jawToCheek, RATIO_BANDS.jawToCheek, "คางเรียว กรามแคบกว่าโหนกแก้มชัด", "กรามแคบกว่าโหนกแก้มเล็กน้อย", "กรามกว้างใกล้เคียงโหนกแก้ม") },
        { id: "forehead", label: "หน้าผาก : โหนกแก้ม", value: m.foreheadToCheek,
          text: band(m.foreheadToCheek, RATIO_BANDS.foreheadToCheek, "หน้าผากแคบกว่าโหนกแก้ม", "หน้าผากกว้างพอ ๆ กับช่วงกลางหน้า", "หน้าผากกว้าง") },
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
