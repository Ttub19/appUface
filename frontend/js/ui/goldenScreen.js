import { appState } from "../state.js";
import { showToast } from "./toast.js";
import { FaceARSession } from "../cameraUtils.js";
import { GoldenRatioCalc, GoldenRatioStabilizer, goldenGuides } from "../goldenRatioCalc.js";
import { HAIR_SEGMENTER_MODEL, createTask, loadVision } from "../mediapipeTasks.js";
import { measureHairlineLift } from "../hairTryOn/headPose.js";
import { ArRenderer } from "../arRenderer.js";
import { clamp } from "../landmarks.js";
import { apiClient } from "../apiClient.js";
import { toPixel3D, checkPose, POSE_MESSAGES } from "../faceGeometry.js";
import { LandmarkSmoother } from "../landmarkSmoother.js";
import { SMOOTHING } from "../faceConfig.js";
import { buildShareCard, shareCard } from "../shareUtils.js";

let goldenSession = null;
let goldenFrameCount = 0;
let lastMetrics = null;
let frozen = false;          // after "ถ่ายรูป": camera off, that frame + result kept until "วัดใหม่"
let saved = false;           // the frozen result has been saved to the account
const goldenStabilizer = new GoldenRatioStabilizer();
// Measurements use the median of the last frames that passed the pose gate (the overlay
// keeps drawing on the raw landmarks so it stays glued to the face).
const goldenSmoother = new LandmarkSmoother(SMOOTHING.frames);
const SMOOTH_EVERY = 2;         // push every 2nd camera frame: 20 frames ≈ 1.3 s at 30 fps
const HINT_NO_FACE = "ยังไม่เห็นใบหน้า ลองขยับให้อยู่กลางภาพ";

function setHint(hint, text) {
    if (!text) { hint.classList.add("hidden"); return; }
    const span = hint.querySelector("span");
    if (span && span.dataset.text !== text) {
        span.dataset.text = text;
        span.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i>';
        span.append(text);
    }
    hint.classList.remove("hidden");
}

// Thesis data: with localStorage.goldenCompare = "1" every measurement also logs the 2D and 3D
// results and the head pose to the console, and keeps them in window.__goldenCompare (copy as JSON).
const compareLogOn = () => { try { return localStorage.getItem("goldenCompare") === "1"; } catch { return false; } };
function logCompare(points, w, h, hairlineLift) {
    const px = toPixel3D(points, w, h);
    const pose = checkPose(px, w, { mirrored: true }).pose;
    const m2 = GoldenRatioCalc.compute(points, w, h, { hairlineLift, measure: "2d" });
    const m3 = GoldenRatioCalc.compute(points, w, h, { hairlineLift, measure: "3d" });
    const row = { t: Math.round(performance.now()), yaw: +pose.yaw.toFixed(1), pitch: +pose.pitch.toFixed(1), roll: +pose.roll.toFixed(1),
        ratio2d: +m2.ratio.toFixed(4), ratio3d: +m3.ratio.toFixed(4), overall2d: +m2.overall.toFixed(1), overall3d: +m3.overall.toFixed(1) };
    (window.__goldenCompare ||= []).push(row);
    console.info("[golden 2D/3D]", row);
}

function resetMeasurement() {
    goldenStabilizer.reset();
    goldenSmoother.reset();
}

// ---- real hairline from the hair mask (landmark 10 is well below it)
const HAIR_EVERY = 12;          // frames between hair-mask samples (~2.5/s at 30fps)
const HAIR_SAMPLE_WIDTH = 256;
const HAIR_SAMPLES = 9;
let hairSegmenterPromise = null;
let hairSegmenter = null;
let hairCanvas = null;
let liftSamples = [];           // measured lifts (temple widths above landmark 10); null = not visible

function loadHairSegmenter() {
    hairSegmenterPromise ??= (async () => {
        const { vision, fileset } = await loadVision();
        return createTask(vision.ImageSegmenter, fileset, {
            baseOptions: { modelAssetPath: HAIR_SEGMENTER_MODEL },
            runningMode: "IMAGE",
            outputCategoryMask: false,
            outputConfidenceMasks: true,
        });
    })().then((task) => { hairSegmenter = task; return task; }).catch((error) => {
        console.warn("hair segmenter unavailable, hairline will be estimated", error);
        hairSegmenterPromise = null;
        return null;
    });
    return hairSegmenterPromise;
}

/** Median of the recent hairline measurements, or null while most frames can't see it (bangs, hat). */
function currentHairlineLift() {
    const seen = liftSamples.filter((v) => v !== null);
    if (seen.length < 3 || seen.length * 2 < liftSamples.length) return null;
    const sorted = [...seen].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
}

function sampleHairline(landmarks) {
    const video = document.getElementById("golden-video");
    if (!hairSegmenter || !video?.videoWidth) return;
    const sw = Math.min(HAIR_SAMPLE_WIDTH, video.videoWidth);
    const sh = Math.round(sw * video.videoHeight / video.videoWidth);
    hairCanvas ??= document.createElement("canvas");
    if (hairCanvas.width !== sw || hairCanvas.height !== sh) { hairCanvas.width = sw; hairCanvas.height = sh; }
    hairCanvas.getContext("2d").drawImage(video, 0, 0, sw, sh);
    let conf = null;
    try {
        hairSegmenter.segment(hairCanvas, (res) => {
            const masks = res.confidenceMasks;
            const mask = masks?.[masks.length - 1];          // hair_segmenter: [background, hair]
            if (mask && mask.width === sw && mask.height === sh) conf = new Float32Array(mask.getAsFloat32Array());
        });
    } catch (error) {
        console.warn("hair segmentation failed", error);
        return;
    }
    if (!conf) return;
    liftSamples.push(measureHairlineLift({ conf, width: sw, height: sh, landmarks }));
    if (liftSamples.length > HAIR_SAMPLES) liftSamples.shift();
}
const START_LABEL = '<i class="fa-solid fa-camera"></i>เริ่มวัดสัดส่วน';
const AGAIN_LABEL = '<i class="fa-solid fa-rotate-right"></i>วัดใหม่';

function setButtonEnabled(id, enabled) {
    const button = document.getElementById(id);
    if (!button) return;
    button.disabled = !enabled;
    button.classList.toggle("opacity-50", !enabled);
    button.classList.toggle("cursor-not-allowed", !enabled);
}

/** Capture / save / share follow whether there is a steady result (live) or a captured one (frozen). */
function setGoldenSaveEnabled(enabled) {
    setButtonEnabled("golden-capture-btn", enabled);
    setButtonEnabled("golden-save-btn", enabled && !saved);
    setButtonEnabled("golden-share-btn", enabled);
    setScoresLive(enabled || frozen);
}

// While the result isn't steady (face lost, turned, still collecting) the old numbers are dimmed so
// they don't read as the current measurement.
function setScoresLive(live) {
    document.getElementById("golden-results")?.classList.toggle("is-stale", !live && hasScores);
}

let hasScores = false;
const SCORE_TEXT = {
    "golden-overall-score": "--", "golden-third-1": "--%", "golden-third-2": "--%", "golden-third-3": "--%",
    "golden-ratio-value": "--", "golden-symmetry-value": "--%", "golden-fifths-value": "--%",
    "golden-eyes-value": "--", "golden-mouth-value": "--", "golden-hairline-note": "",
};
const SCORE_BARS = ["golden-bar-1", "golden-bar-2", "golden-bar-3", "golden-bar-ratio", "golden-bar-symmetry",
    "golden-bar-fifths", "golden-bar-eyes", "golden-bar-mouth"];

/** Back to the empty state, so a new measurement never starts out showing the previous person's numbers. */
function resetScoreUI() {
    hasScores = false;
    for (const [id, text] of Object.entries(SCORE_TEXT)) {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    }
    for (const id of SCORE_BARS) {
        const el = document.getElementById(id);
        if (el) el.style.width = "0%";
    }
    document.getElementById("golden-score-ring")?.style.setProperty("--pct", 0);
    const label = document.getElementById("golden-overall-label");
    if (label) label.textContent = "รอข้อมูลจากกล้อง";
    document.getElementById("golden-results")?.classList.remove("is-stale");
}

/** Which toolbar buttons are visible: idle (start), live (capture/save/share/stop), frozen (again/save/share). */
function showToolbar(mode) {
    const show = { idle: ["golden-open-btn"],
        live: ["golden-capture-btn", "golden-save-btn", "golden-share-btn", "golden-stop-btn"],
        frozen: ["golden-open-btn", "golden-save-btn", "golden-share-btn"] }[mode];
    for (const id of ["golden-open-btn", "golden-capture-btn", "golden-save-btn", "golden-share-btn", "golden-stop-btn"]) {
        document.getElementById(id)?.classList.toggle("hidden", !show.includes(id));
    }
    document.getElementById("golden-open-btn").innerHTML = mode === "frozen" ? AGAIN_LABEL : START_LABEL;
}

function overallLabel(score) {
    return score >= 85 ? "สัดส่วนใกล้เคียงอัตราส่วนทองคำมาก"
        : score >= 65 ? "สัดส่วนอยู่ในเกณฑ์ดี" : "มีความแตกต่างจากอัตราส่วนทองคำอยู่บ้าง";
}

export async function startGoldenSession() {
    const openBtn = document.getElementById("golden-open-btn");
    const loading = document.getElementById("golden-loading");
    const placeholder = document.getElementById("golden-placeholder");
    const video = document.getElementById("golden-video");
    const canvas = document.getElementById("golden-canvas");

    if (goldenSession) { goldenSession.stop(); goldenSession = null; }
    frozen = false;
    saved = false;
    goldenFrameCount = 0;
    lastMetrics = null;
    resetMeasurement();
    resetScoreUI();
    liftSamples = [];
    loadHairSegmenter();              // in the background; until it's ready the hairline is estimated
    setSaveButtonSaved(false);
    // a frozen photo from the last round stays on the canvas until the camera is running again
    video.classList.add("hidden");
    loading.classList.remove("hidden");
    openBtn.disabled = true;
    openBtn.classList.add("opacity-60", "cursor-not-allowed");

    goldenSession = new FaceARSession({ video, onFrame: onGoldenFrame });

    try {
        await goldenSession.start();
        placeholder.classList.add("hidden");
        canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
        video.classList.remove("hidden");
        canvas.classList.remove("hidden");
        showToolbar("live");
        setGoldenSaveEnabled(false);
        showToast("เปิดกล้องแล้ว หันหน้าตรงค้างไว้สักครู่", "success");
    } catch (err) {
        console.error(err);
        goldenSession = null;
        stopGoldenSession();
        showToast(err.message || "ไม่สามารถเข้าใช้งานกล้องได้ กรุณาให้สิทธิ์การเข้าถึงกล้องแล้วลองใหม่", "error");
    } finally {
        loading.classList.add("hidden");
        openBtn.disabled = false;
        openBtn.classList.remove("opacity-60", "cursor-not-allowed");
    }
}

export function stopGoldenSession() {
    if (goldenSession) { goldenSession.stop(); goldenSession = null; }
    frozen = false;
    saved = false;
    setSaveButtonSaved(false);
    lastMetrics = null;
    goldenFrameCount = 0;
    resetMeasurement();
    resetScoreUI();
    liftSamples = [];
    setGoldenSaveEnabled(false);
    const els = ["golden-video", "golden-canvas"].map((id) => document.getElementById(id));
    els.forEach((el) => el && el.classList.add("hidden"));
    document.getElementById("golden-placeholder").classList.remove("hidden");
    showToolbar("idle");
    document.getElementById("golden-face-hint").classList.add("hidden");
}

function onGoldenFrame(landmarks, w, h) {
    if (frozen) return;
    const canvas = document.getElementById("golden-canvas");
    const hint = document.getElementById("golden-face-hint");
    if (!canvas) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d");

    if (!landmarks) {
        ctx.clearRect(0, 0, w, h);
        setHint(hint, HINT_NO_FACE);
        lastMetrics = null;
        resetMeasurement();
        setGoldenSaveEnabled(false);
        return;
    }
    const hairlineLift = currentHairlineLift();
    ArRenderer.drawGoldenMesh(ctx, landmarks, w, h,
        { ...goldenGuides(landmarks, w, h, hairlineLift), hairlineEstimated: hairlineLift === null });

    goldenFrameCount++;
    if (goldenFrameCount % HAIR_EVERY === 3) sampleHairline(landmarks);

    // pose gate: only frontal frames go into the smoothing window
    if (goldenFrameCount % SMOOTH_EVERY === 0) {
        const points = toPixel3D(landmarks, w, h);
        const gate = checkPose(points, w, { mirrored: true });
        if (!gate.ok) {
            setHint(hint, POSE_MESSAGES[gate.issue]);
            lastMetrics = null;
            resetMeasurement();
            setGoldenSaveEnabled(false);
            return;
        }
        goldenSmoother.push(points);
        setHint(hint, goldenSmoother.full ? null : `กำลังเก็บข้อมูล ${goldenSmoother.count}/${goldenSmoother.size}`);
    }
    // Throttle the score UI update — smooth enough to feel live without thrashing layout.
    if (goldenFrameCount % 6 !== 0 || !goldenSmoother.full) return;
    try {
        const smoothed = goldenSmoother.value().map((p) => ({ x: p.x / w, y: p.y / h, z: p.z / w }));
        const frameMetrics = GoldenRatioCalc.compute(smoothed, w, h, { hairlineLift });
        if (compareLogOn()) logCompare(smoothed, w, h, hairlineLift);
        if (!frameMetrics.quality.isUsable) {
            lastMetrics = null;
            goldenStabilizer.reset();
            setGoldenSaveEnabled(false);
            return;
        }
        const metrics = goldenStabilizer.push(frameMetrics);
        updateGoldenScoreUI(metrics);
        lastMetrics = metrics.stable ? metrics : null;
        setGoldenSaveEnabled(metrics.stable);
    } catch (e) {
        console.error("Golden ratio calculation failed:", e);
        lastMetrics = null;
        resetMeasurement();
        setGoldenSaveEnabled(false);
    }
}

function updateGoldenScoreUI(m) {
    hasScores = true;
    document.getElementById("golden-overall-score").innerText = Math.round(m.overall);
    document.getElementById("golden-score-ring")?.style.setProperty("--pct", clamp(m.overall, 0, 100));
    document.getElementById("golden-overall-label").innerText = overallLabel(m.overall);

    const thirdIds = ["golden-third-1", "golden-third-2", "golden-third-3"];
    const barIds = ["golden-bar-1", "golden-bar-2", "golden-bar-3"];
    m.thirds.forEach((pct, i) => {
        document.getElementById(thirdIds[i]).innerText = pct.toFixed(1) + "%";
        document.getElementById(barIds[i]).style.width = clamp(pct, 0, 100) + "%";
    });

    document.getElementById("golden-ratio-value").innerHTML = `${m.ratio.toFixed(2)} : 1 <span class="text-slate-400">(1.618)</span>`;
    document.getElementById("golden-bar-ratio").style.width = clamp(m.ratioScore, 0, 100) + "%";
    document.getElementById("golden-symmetry-value").innerText = Math.round(m.symmetryScore) + "%";
    document.getElementById("golden-bar-symmetry").style.width = clamp(m.symmetryScore, 0, 100) + "%";

    const note = document.getElementById("golden-hairline-note");
    if (note) {
        note.innerHTML = m.hairlineEstimated
            ? '<i class="fa-solid fa-circle-info"></i> ไม่เห็นไรผมชัด (เช่น มีหน้าม้า) หน้าผากเป็นค่าประมาณ'
            : '<i class="fa-solid fa-check"></i> วัดหน้าผากจากไรผมจริงในภาพ';
    }
    const set = (id, text, bar, pct) => {
        const el = document.getElementById(id);
        if (el) el.innerHTML = text;
        const b = document.getElementById(bar);
        if (b) b.style.width = clamp(pct ?? 0, 0, 100) + "%";
    };
    set("golden-fifths-value", `${Math.round(m.fifthsScore)}%`, "golden-bar-fifths", m.fifthsScore);
    set("golden-eyes-value", m.eyeSpacing === null ? "--"
        : `${m.eyeSpacing.toFixed(2)} : 1 <span class="text-slate-400">(1.00)</span>`,
        "golden-bar-eyes", m.eyeSpacing === null ? 0 : clamp(100 - Math.abs(m.eyeSpacing - 1) * 120, 0, 100));
    set("golden-mouth-value", m.mouthNose === null ? "--"
        : `${m.mouthNose.toFixed(2)} : 1 <span class="text-slate-400">(1.618)</span>`,
        "golden-bar-mouth", m.mouthNoseScore);
}

function setSaveButtonSaved(saved) {
    const btn = document.getElementById("golden-save-btn");
    if (!btn) return;
    btn.innerHTML = saved ? '<i class="fa-solid fa-check"></i>บันทึกแล้ว' : '<i class="fa-regular fa-bookmark"></i>บันทึกผล';
}

/**
 * "ถ่ายรูป": stops the live analysis and keeps this moment on screen. The camera frame is baked
 * under the mesh, the camera is switched off, and the scores stay as they were, so they can be
 * saved or shared. "วัดใหม่" (the start button) begins a fresh measurement.
 */
function freezeGoldenResult() {
    const video = document.getElementById("golden-video");
    const canvas = document.getElementById("golden-canvas");
    if (video?.videoWidth && canvas?.width) {
        const ctx = canvas.getContext("2d");
        ctx.save();
        ctx.globalCompositeOperation = "destination-over";      // frame goes under the mesh
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        ctx.restore();
    }
    frozen = true;
    if (goldenSession) { goldenSession.stop(); goldenSession = null; }
    video?.classList.add("hidden");
    document.getElementById("golden-face-hint")?.classList.add("hidden");
    showToolbar("frozen");
    setGoldenSaveEnabled(true);
}

export function captureGoldenResult() {
    if (frozen) return;
    if (!lastMetrics?.stable) {
        showToast("ผลยังไม่นิ่ง กรุณาหันหน้าตรงและอยู่นิ่งสักครู่", "error");
        return;
    }
    freezeGoldenResult();
    showToast("ถ่ายรูปแล้ว บันทึกหรือแชร์ผลนี้ได้ หรือกด \"วัดใหม่\"", "success");
}

/** Persists the most recently computed Golden Ratio metrics snapshot to the backend. */
export async function saveGoldenRatioResult() {
    if (appState.currentRole === "guest") {
        showToast("ต้องเข้าสู่ระบบเป็นสมาชิกก่อนจึงจะบันทึกผลวิเคราะห์ได้", "error");
        return;
    }
    if (saved) return;
    if (!lastMetrics?.stable) {
        showToast("ผลยังไม่นิ่ง กรุณาหันหน้าตรงและอยู่นิ่งสักครู่", "error");
        return;
    }
    if (!frozen) freezeGoldenResult();          // save what is on screen now, not a later frame
    setButtonEnabled("golden-save-btn", false);  // no double submit while the request is in flight
    try {
        await apiClient.saveGoldenRatio({
            forehead_pct: lastMetrics.thirds[0],
            midface_pct: lastMetrics.thirds[1],
            lower_pct: lastMetrics.thirds[2],
            length_width_ratio: lastMetrics.ratio,
            ratio_score: lastMetrics.ratioScore,
            symmetry_score: lastMetrics.symmetryScore,
            fifths_score: lastMetrics.fifthsScore,
            mouth_nose_score: lastMetrics.mouthNoseScore,      // null when the mouth wasn't measurable
            overall_score: lastMetrics.overall,
        });
        saved = true;
        setSaveButtonSaved(true);
        showToast("บันทึกผลแล้ว กด \"วัดใหม่\" เมื่อต้องการวัดอีกครั้ง", "success");
    } catch (err) {
        setButtonEnabled("golden-save-btn", frozen);
        console.error(err);
        showToast(err.message || "บันทึกผลวิเคราะห์ไม่สำเร็จ กรุณาลองใหม่อีกครั้ง", "error");
    }
}

let sharing = false;

/** Shares the current (stable) golden-ratio result as an image card: camera frame + mesh + scores. */
export async function shareGoldenRatioResult() {
    if (!lastMetrics?.stable) {
        showToast("ผลยังไม่นิ่ง กรุณาหันหน้าตรงและอยู่นิ่งสักครู่", "error");
        return;
    }
    if (sharing) return;
    sharing = true;
    const m = lastMetrics;
    const score = Math.round(m.overall);
    try {
        const blob = await buildShareCard({
            title: "วัดสัดส่วนใบหน้ากับอัตราส่วนทองคำ",
            headline: `${score} / 100`,
            sub: overallLabel(m.overall),
            // frozen: the frame is already baked into the mesh canvas
            layers: frozen
                ? [document.getElementById("golden-canvas")]
                : [document.getElementById("golden-video"), document.getElementById("golden-canvas")],
            mirror: true,
            rows: [
                { label: "หน้าผาก", value: `${m.thirds[0].toFixed(1)}%`, pct: m.thirds[0] },
                { label: "คิ้ว–ปลายจมูก", value: `${m.thirds[1].toFixed(1)}%`, pct: m.thirds[1] },
                { label: "ปลายจมูก–คาง", value: `${m.thirds[2].toFixed(1)}%`, pct: m.thirds[2] },
                { label: "ยาว : กว้าง (ทองคำ 1.618)", value: `${m.ratio.toFixed(2)} : 1`, pct: m.ratioScore },
                { label: "สมมาตรซ้าย–ขวา", value: `${Math.round(m.symmetryScore)}%`, pct: m.symmetryScore },
                { label: "แบ่ง 5 ส่วนแนวนอน", value: `${Math.round(m.fifthsScore)}%`, pct: m.fifthsScore },
                ...(m.mouthNose === null ? [] : [{ label: "ปาก : จมูก (ทองคำ 1.618)", value: `${m.mouthNose.toFixed(2)} : 1`, pct: m.mouthNoseScore }]),
            ],
        });
        const how = await shareCard({
            blob,
            filename: `ushape-golden-ratio-${score}.png`,
            title: "uShape · สัดส่วนใบหน้า",
            text: `สัดส่วนใบหน้าของฉันได้ ${score}/100 เมื่อเทียบกับอัตราส่วนทองคำ (uShape)`,
        });
        if (how === "downloaded") showToast("บันทึกรูปผลวัดสัดส่วนแล้ว และคัดลอกข้อความพร้อมลิงก์ไว้ให้", "success");
    } catch (err) {
        console.error(err);
        showToast("สร้างรูปสำหรับแชร์ไม่สำเร็จ กรุณาลองใหม่", "error");
    } finally {
        sharing = false;
    }
}
