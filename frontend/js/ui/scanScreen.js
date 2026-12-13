import { appState } from "../state.js";
import { showToast } from "./toast.js";
import { navigateTo } from "./navigation.js";
import { applyRolePermissions } from "./auth.js";
import { apiClient } from "../apiClient.js";
import { updateFavBadge } from "./favoritesScreen.js";
import { faceData } from "../data.js";
import { renderResultHairRecs } from "./hairScreen.js";
import { buildShareCard, shareCard } from "../shareUtils.js";
import { canStorePhotos } from "./consent.js";
import { checkPhoto, describeProportions } from "../photoQuality.js";
import { FaceARSession } from "../cameraUtils.js";
import { toPixel3D, checkPose, faceRatios, PoseHold, POSE_MESSAGES, FACE_POINTS } from "../faceGeometry.js";
import { LandmarkSmoother } from "../landmarkSmoother.js";
import { LIVE_DETECT_FPS, SMOOTHING } from "../faceConfig.js";
import { explainShape } from "../shapeExplain.js";
import { askDialog } from "./dialog.js";
import { photoKey, favoritePhotoKey, rememberFavoritePhoto, forgetFavoritePhoto } from "../favoritePhotoKeys.js";

/** Brings the photo frame into view when it's off-screen (e.g. on phones, below the buttons). */
function revealPreviewFrame() {
    const frame = document.querySelector(".home-frame");
    if (!frame) return;
    const r = frame.getBoundingClientRect();
    if (r.top < 0 || r.bottom > window.innerHeight) frame.scrollIntoView({ behavior: "smooth", block: "center" });
}

// ---------- Image size ----------
// Phone photos are 3-12 MB, which is slow to send on mobile data. The model only looks at a
// 320 px face crop; 1920 px on the long side keeps the photo sharp for hair try-on and history
// while staying well under the server's size limits (~1 MB JPEG).
const MAX_UPLOAD_SIDE = 1920;

/** Draws an image source onto a canvas no larger than MAX_UPLOAD_SIDE and returns a JPEG data URL. */
function toUploadDataUrl(source, width, height, { mirror = false } = {}) {
    const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(width, height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const ctx = canvas.getContext("2d");
    if (mirror) { ctx.translate(canvas.width, 0); ctx.scale(-1, 1); }   // same as the mirrored preview
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", .9);
}

/** File -> downscaled JPEG data URL (the browser applies the photo's EXIF rotation when decoding). */
function fileToUploadDataUrl(file) {
    return new Promise((resolve, reject) => {
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => {
            URL.revokeObjectURL(url);
            try { resolve(toUploadDataUrl(img, img.naturalWidth, img.naturalHeight)); } catch (err) { reject(err); }
        };
        img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("unreadable image")); };
        img.src = url;
    });
}

// ---------- Upload ----------
export async function handleFileUpload(e) {
    const input = e.target;
    const file = input.files[0];
    input.value = ""; // let the same file be picked again
    if (!file) return;
    stopCamera();
    try {
        appState.selectedImg = await fileToUploadDataUrl(file);
        appState.scanMeasurements = null;
    } catch {
        showToast("เปิดรูปนี้ไม่ได้ กรุณาใช้ไฟล์ JPG หรือ PNG", "error");
        return;
    }
    document.getElementById("preview-placeholder").classList.add("hidden");
    document.getElementById("preview-container").classList.remove("hidden");
    document.getElementById("main-preview").src = appState.selectedImg;
    revealPreviewFrame();
    runPhotoCheck(appState.selectedImg);
}

// ---------- Photo check (in the browser, before anything is sent) ----------
let photoCheck = null;          // { img, promise, result }

function showPhotoCheck(state, html) {
    const box = document.getElementById("photo-check");
    if (!box) return;
    box.className = `photo-check${state ? ` is-${state}` : ""}`;
    box.classList.toggle("hidden", !html);
    box.innerHTML = html || "";
}

function runPhotoCheck(img) {
    showPhotoCheck("", '<i class="fa-solid fa-spinner fa-spin"></i>กำลังตรวจรูป…');
    const promise = checkPhoto(img).then((result) => {
        if (photoCheck?.img !== img) return result;          // a newer photo was picked meanwhile
        photoCheck.result = result;
        if (!result) showPhotoCheck("", "");                  // checker unavailable: say nothing
        else if (result.ok) showPhotoCheck("ok", '<i class="fa-solid fa-circle-check"></i>รูปนี้พร้อมวิเคราะห์');
        else {
            const items = result.issues.map((i) => `<li>${i.text}</li>`).join("");
            showPhotoCheck(result.blocking ? "bad" : "warn",
                `<i class="fa-solid fa-triangle-exclamation"></i>${result.blocking ? "ใช้รูปนี้ไม่ได้" : "ผลอาจคลาดเคลื่อน"}<ul>${items}</ul>`);
        }
        return result;
    });
    photoCheck = { img, promise, result: undefined };
}

/** Waits briefly for the check of the current photo (it normally finished while the user chose options). */
async function currentPhotoCheck() {
    if (!photoCheck || photoCheck.img !== appState.selectedImg) return null;
    if (photoCheck.result !== undefined) return photoCheck.result;
    return Promise.race([photoCheck.promise, new Promise((r) => setTimeout(() => r(null), 4000))]);
}

// ---------- Live camera with pose gate ----------
// The camera runs MediaPipe at LIVE_DETECT_FPS: capture is allowed once the face has been frontal
// for POSE_GATE.holdMs and SMOOTHING.frames frontal frames were collected. The frame sent to the
// model is the most frontal one (smallest |yaw| + |pitch|) of the current frontal stretch, as a
// full frame: the server crops the face exactly like the training data (face_crop.py).
const RATIO_POINTS = Object.values(FACE_POINTS);
let camera = null;        // { session, gated, hold, smoother, best, bestCanvas, ready }

function setGuide(text, state = "") {
    const el = document.getElementById("camera-guide-text");
    if (el && el.dataset.text !== text) {
        el.dataset.text = text;
        el.innerHTML = `<i class="fa-solid ${state === "ready" ? "fa-circle-check" : "fa-face-smile"}"></i>`;
        el.append(text);
    }
    document.getElementById("camera-guide")?.classList.toggle("is-ready", state === "ready");
}

function setCaptureEnabled(on) {
    const btn = document.getElementById("btn-capture");
    if (btn) btn.disabled = !on;
}

function onScanFrame(landmarks, w, h) {
    const c = camera;
    if (!c?.gated) return;
    const now = performance.now();
    if (!landmarks) {
        c.hold.reset(); c.best = null; c.ready = false;
        setCaptureEnabled(false);
        return setGuide(POSE_MESSAGES.none);
    }
    const points = toPixel3D(landmarks, w, h);
    const gate = checkPose(points, w, { mirrored: true });
    const hold = c.hold.update(gate.ok, now);
    if (!gate.ok) {
        c.best = null; c.ready = false;
        setCaptureEnabled(false);
        return setGuide(POSE_MESSAGES[gate.issue]);
    }
    c.smoother.push(points);
    const score = Math.abs(gate.pose.yaw) + Math.abs(gate.pose.pitch);
    if (!c.best || score < c.best.score) {
        // keep a copy of the most frontal frame (mirrored, like the preview the user sees)
        const cv = c.bestCanvas;
        if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
        const ctx = cv.getContext("2d");
        ctx.setTransform(-1, 0, 0, 1, w, 0);
        ctx.drawImage(document.getElementById("camera-video"), 0, 0, w, h);
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        c.best = { score, pose: gate.pose, w, h };
    }
    c.ready = hold.ready && c.smoother.full;
    setCaptureEnabled(c.ready);
    if (!hold.ready) setGuide(POSE_MESSAGES.hold);
    else if (!c.smoother.full) setGuide(`กำลังเก็บข้อมูล ${c.smoother.count}/${c.smoother.size}`);
    else setGuide(POSE_MESSAGES.ready, "ready");
}

function showCameraUi() {
    document.getElementById("preview-placeholder").classList.add("hidden");
    document.getElementById("preview-container").classList.add("hidden");
    document.getElementById("camera-video").classList.remove("hidden");
    document.getElementById("camera-guide").classList.remove("hidden");
    document.getElementById("camera-controls").classList.remove("hidden");
    revealPreviewFrame();
}

export async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showToast("เบราว์เซอร์นี้ไม่รองรับการเปิดกล้อง", "error");
        return;
    }
    stopCamera();
    const video = document.getElementById("camera-video");
    const c = camera = {
        session: null, gated: true, hold: new PoseHold(), smoother: new LandmarkSmoother(SMOOTHING.frames),
        best: null, bestCanvas: document.createElement("canvas"), ready: false,
    };
    setCaptureEnabled(false);
    setGuide("กำลังเปิดกล้อง…");
    showCameraUi();
    try {
        c.session = new FaceARSession({ video, onFrame: onScanFrame, maxFps: LIVE_DETECT_FPS });
        await c.session.start();
        if (camera !== c) return c.session.stop();
        appState.cameraStream = video.srcObject;
        setGuide(POSE_MESSAGES.none);
    } catch (err) {
        if (camera !== c) return;
        if (/สิทธิ์|ไม่พบอุปกรณ์/.test(err?.message || "")) {
            stopCamera();
            return showToast(err.message, "error");
        }
        // face detector unavailable (offline CDN, no WebGL): plain camera, no pose gate
        console.warn("scan camera: pose gate unavailable", err);
        c.gated = false;
        try {
            appState.cameraStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 1280 } },
            });
            video.srcObject = appState.cameraStream;
            setGuide("ให้หน้าอยู่ในวงรี มองตรง ไม่เอียงศีรษะ");
            setCaptureEnabled(true);
        } catch {
            stopCamera();
            showToast("ไม่สามารถเข้าถึงกล้องได้ กรุณาอนุญาตการใช้กล้องของเบราว์เซอร์", "error");
        }
    }
}

export function capturePhoto() {
    const c = camera;
    const video = document.getElementById("camera-video");
    if (c?.gated) {
        if (!c.ready || !c.best) return showToast("รอให้ขึ้นว่า \"พร้อมแล้ว\" ก่อนถ่าย", "error");
        appState.selectedImg = toUploadDataUrl(c.bestCanvas, c.best.w, c.best.h);
        const smoothed = c.smoother.value(RATIO_POINTS);
        appState.scanMeasurements = {
            img: appState.selectedImg, source: "camera", frames: c.smoother.count,
            ratios: faceRatios(smoothed), pose: roundPose(c.best.pose),
        };
    } else {
        appState.selectedImg = toUploadDataUrl(video, video.videoWidth || 480, video.videoHeight || 480, { mirror: true });
        appState.scanMeasurements = null;
    }
    stopCamera();
    document.getElementById("preview-container").classList.remove("hidden");
    document.getElementById("main-preview").src = appState.selectedImg;
    runPhotoCheck(appState.selectedImg);
}

export function stopCamera() {
    if (camera) { camera.session?.stop(); camera = null; }
    if (appState.cameraStream) {
        appState.cameraStream.getTracks().forEach((t) => t.stop());
        appState.cameraStream = null;
    }
    document.getElementById("camera-video").classList.add("hidden");
    document.getElementById("camera-guide")?.classList.add("hidden");
    document.getElementById("camera-controls").classList.add("hidden");
    if (!appState.selectedImg) document.getElementById("preview-placeholder").classList.remove("hidden");
}

const roundPose = (p) => p && { yaw: +p.yaw.toFixed(1), pitch: +p.pitch.toFixed(1), roll: +p.roll.toFixed(1) };

/** Measurements for the photo being analysed: camera (smoothed) if it came from the camera, else the photo check. */
function measurementsFor(img, check) {
    const m = appState.scanMeasurements;
    if (m?.img === img) return m;
    if (!check?.proportions) return null;
    return { img, source: "upload", frames: 1, ratios: check.proportions, pose: roundPose(check.pose) };
}

/** Sign-out / account switch: forget the photo and the last result, so the next person starts clean. */
export function clearScanState() {
    appState.selectedImg = null;
    appState.resultObj = null;
    appState.lastConfidence = null;
    appState.genderPref = null;
    appState.scanMeasurements = null;
    appState.lastMeasurements = null;
    appState.chosenHairStyle = null;
    const preview = document.getElementById("main-preview");
    if (preview) preview.removeAttribute("src");
    const resPhoto = document.getElementById("res-photo");
    if (resPhoto) resPhoto.removeAttribute("src");
    document.getElementById("preview-container")?.classList.add("hidden");
    document.getElementById("preview-placeholder")?.classList.remove("hidden");
    photoCheck = null;
    showPhotoCheck("", "");
    setGenderPref("", { remember: true });          // the next person on this device chooses again
}

// ---------- Gender for the recommendations (no default) ----------
const GENDER_PREF_KEY = "ushape.genderPref";

/** Sets the "ให้คำแนะนำทรงผมแบบ" choice ("male" | "female" | "" = not chosen yet). */
export function setGenderPref(gender, { remember = true } = {}) {
    const value = gender === "male" || gender === "female" ? gender : "";
    const input = document.getElementById("gender-pref");
    if (!input) return;
    const changed = input.value !== value;
    input.value = value;
    document.querySelectorAll(".gender-choice").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.gender === value)));
    document.querySelector(".gender-pref")?.classList.remove("needs-choice");
    if (remember) {
        try { value ? localStorage.setItem(GENDER_PREF_KEY, value) : localStorage.removeItem(GENDER_PREF_KEY); } catch { /* private mode */ }
    }
    if (changed) input.dispatchEvent(new Event("change", { bubbles: true }));
}

/** The last choice on this device (cleared on sign-out). */
export function restoreGenderPref() {
    let saved = "";
    try { saved = localStorage.getItem(GENDER_PREF_KEY) || ""; } catch { /* private mode */ }
    setGenderPref(saved, { remember: false });
}

// ---------- Model version picker ----------
// The server can hold more than one trained model (v6 ConvNeXt trained on a person-disjoint split =
// "Vision", the default; v3 ResNet50 = "Core"). GET /scans/models says which ones exist and for which genders;
// the choice is remembered per browser. A model that has no file for the chosen gender is shown
// disabled and the default model is used instead.
const MODEL_PREF_KEY = "ushape.scanModel";
const GENDER_TH = { male: "ผู้ชาย", female: "ผู้หญิง" };
const FALLBACK_MODELS = [
    { id: "v6", label: "Vision", badge: "แนะนำ", tech: "ConvNeXt",
      detail: "โมเดลหลักของ uShape ฝึกให้อ่านโครงหน้าของคนที่ไม่เคยเห็นมาก่อน รองรับทั้งผู้ชายและผู้หญิง", genders: ["female", "male"], default: true },
    { id: "v3", label: "Core", badge: "รุ่นแรก", tech: "ResNet50",
      detail: "โมเดลรุ่นแรกของ uShape เก็บไว้ให้ลองเทียบผลกับ Vision", genders: ["female", "male"], default: false },
];
// Shown until GET /scans/models answers (the server may still be starting up), so the
// picker never disappears; the server's list replaces it, and the result line says which model answered.
let scanModels = FALLBACK_MODELS;

function savedModel() {
    try { return localStorage.getItem(MODEL_PREF_KEY); } catch { return null; }
}

function chosenGender() {
    return document.getElementById("gender-pref")?.value || "";
}

function defaultModel() {
    return scanModels.find((m) => m.default) || scanModels[0];
}

function supports(model, gender) {
    return !gender || !Array.isArray(model.genders) || model.genders.includes(gender);
}

/** The model the next scan will really use: the user's choice if it covers the chosen gender, else the default. */
export function currentScanModel() {
    const wanted = scanModels.find((m) => m.id === (appState.scanModel || savedModel()));
    const gender = chosenGender();
    return (wanted && supports(wanted, gender) ? wanted : defaultModel()).id;
}

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
}

function renderModelPicker() {
    const wrap = document.getElementById("model-pref-wrap");
    const group = document.getElementById("model-pref");
    if (!wrap || !group) return;
    wrap.classList.toggle("hidden", scanModels.length < 2);       // one model: nothing to choose
    const selected = currentScanModel();
    const gender = chosenGender();
    group.innerHTML = "";
    for (const m of scanModels) {
        const usable = supports(m, gender);
        const card = el("button", "model-card");
        card.type = "button";
        card.dataset.model = m.id;
        card.setAttribute("role", "radio");
        card.setAttribute("aria-checked", String(m.id === selected));
        card.tabIndex = m.id === selected ? 0 : -1;
        if (!usable) card.setAttribute("aria-disabled", "true");

        const head = el("span", "model-card-head");
        head.append(el("span", "model-card-dot"), el("strong", "model-card-name", m.label));
        if (m.badge) head.append(el("span", `model-badge${m.default ? " is-default" : ""}`, m.badge));
        card.append(head);
        // Name + badge only (แนะนำ / รุ่นแรก); the long description and backbone name were dropped.
        if (!usable) {
            const fallback = defaultModel().label;
            card.append(el("span", "model-card-note", `ยังไม่รองรับ${GENDER_TH[gender] || "เพศนี้"} จะใช้โมเดล ${fallback} แทน`));
        }
        card.addEventListener("click", () => { if (usable) setScanModel(m.id); });
        group.appendChild(card);
    }
}

export function setScanModel(id) {
    if (!scanModels.some((m) => m.id === id)) return;
    appState.scanModel = id;
    try { localStorage.setItem(MODEL_PREF_KEY, id); } catch { /* private mode: keep in memory only */ }
    renderModelPicker();
}

export async function loadScanModels(attempt = 1) {
    renderModelPicker();                                   // fallback list right away
    try {
        const list = await apiClient.listModels();
        if (Array.isArray(list) && list.length) scanModels = list;
        renderModelPicker();
    } catch (err) {
        console.warn(`GET /scans/models failed (attempt ${attempt}), keeping the built-in list:`, err);
        if (attempt < 4) setTimeout(() => loadScanModels(attempt + 1), 15000);   // server may still be starting
    }
}

// arrow keys move between the usable options (radio-group behaviour)
document.addEventListener("keydown", (e) => {
    if (!e.target.closest?.("#model-pref") || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    const gender = chosenGender();
    const ids = scanModels.filter((m) => supports(m, gender)).map((m) => m.id);
    if (!ids.length) return;
    const i = Math.max(0, ids.indexOf(currentScanModel()));
    const next = ids[(i + (e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 1) + ids.length) % ids.length];
    setScanModel(next);
    document.querySelector(`#model-pref [data-model="${next}"]`)?.focus();
});
document.addEventListener("change", (e) => { if (e.target.id === "gender-pref") renderModelPicker(); });

function modelLabel(version) {
    return scanModels.find((m) => m.id === version)?.label || version || "";
}

// ---------- AI analysis (real backend call, full loading/success/error state handling) ----------
export async function runAI() {
    if (!appState.selectedImg) {
        showToast("กรุณาอัปโหลดรูปภาพ หรือถ่ายภาพจากกล้องก่อน", "error");
        return;
    }
    const gender = chosenGender();
    if (!gender) {
        const box = document.querySelector(".gender-pref");
        box?.classList.remove("needs-choice");
        void box?.offsetWidth;                                  // restart the nudge animation
        box?.classList.add("needs-choice");
        box?.scrollIntoView({ behavior: "smooth", block: "center" });
        showToast("เลือกก่อนว่าจะให้แนะนำทรงผมแบบผู้ชายหรือผู้หญิง", "error");
        return;
    }
    const spinner = document.getElementById("loading-spinner");
    spinner.classList.remove("hidden");
    const check = await currentPhotoCheck();
    if (check?.blocking) {
        spinner.classList.add("hidden");
        showToast(check.issues[0].text, "error");
        revealPreviewFrame();
        return;
    }
    const measurements = measurementsFor(appState.selectedImg, check);
    if (check && !check.poseOk && measurements?.source !== "camera") {
        spinner.classList.add("hidden");
        const poseIssue = check.issues.find((i) => ["turned", "nodding", "tilted", "small"].includes(i.id));
        const go = await askDialog({
            title: "มุมหน้าในรูปไม่ตรง",
            message: `${poseIssue?.text || "มุมหน้าไม่ตรง"} ผลอาจคลาดเคลื่อน ส่งรูปนี้วิเคราะห์ต่อหรือเปลี่ยนรูป?`,
            confirmText: "ส่งต่อ", cancelText: "เปลี่ยนรูป",
        });
        if (go === null) return revealPreviewFrame();
        spinner.classList.remove("hidden");
    }
    appState.lastMeasurements = measurements;
    try {
        const model = scanModels.length > 1 ? currentScanModel() : null;
        const prediction = await apiClient.predictFaceShape(appState.selectedImg, gender, model);
        // The backend owns the prediction (shape id + confidence); the rich style
        // recommendations (hair/glasses/jewelry tips) are presentation content that
        // lives in the front-end's local faceData table, keyed by the same shape id.
        const styleInfo = faceData.find((s) => s.id === prediction.face_shape) || faceData[0];
        appState.resultObj = styleInfo;
        appState.lastConfidence = prediction.confidence;
        appState.genderPref = gender;

        document.getElementById("res-photo").src = appState.selectedImg;
        document.getElementById("res-shape").innerText = prediction.face_shape_name;
        document.getElementById("res-confidence").innerText = prediction.confidence.toFixed(1) + "%";
        document.querySelector(".result-photo")?.style.setProperty("--pct", `${Math.max(0, Math.min(100, prediction.confidence))}%`);
        renderRunnerUp(prediction.ranking);
        renderWhy(measurements, prediction);
        appState.lastModelVersion = prediction.model_version || "";
        const resModel = document.getElementById("res-model");
        if (resModel) {
            resModel.classList.toggle("hidden", !prediction.model_version);
            document.getElementById("res-model-name").innerText = modelLabel(prediction.model_version);
        }
        document.getElementById("tip-hair").innerText = styleInfo.hair[gender];
        renderResultHairRecs(styleInfo.id, gender);
        document.getElementById("tip-glass").innerText = styleInfo.glass;
        document.getElementById("tip-jewelry").innerText = styleInfo.jewelry;
        document.getElementById("tip-beard").innerText = gender === "male" ? styleInfo.beard : styleInfo.makeup;
        document.getElementById("beard-label").innerHTML = gender === "male"
            ? '<span class="tile-icon"><i class="fa-solid fa-user-check"></i></span>หนวดเครา'
            : '<span class="tile-icon"><i class="fa-solid fa-spa"></i></span>การแต่งหน้า';

        updateFavoriteButtonState();
        applyRolePermissions();
        navigateTo("screen-result");
    } catch (err) {
        console.error("predictFaceShape failed:", err);
        showToast(err.message || "เกิดข้อผิดพลาดในการวิเคราะห์ กรุณาลองใหม่อีกครั้ง", "error");
    } finally {
        spinner.classList.add("hidden");
    }
}

/**
 * Face shapes overlap (an oval face can lean heart-shaped), so the result also names the
 * runner-up the model gave real weight to. ranking = every shape, most likely first.
 */
export const RUNNER_UP_MIN_CONFIDENCE = 10;

export function pickRunnerUp(ranking) {
    const second = Array.isArray(ranking) ? ranking[1] : null;
    return second && Number(second.confidence) >= RUNNER_UP_MIN_CONFIDENCE ? second : null;
}

function renderRunnerUp(ranking) {
    const el = document.getElementById("res-second");
    if (!el) return;
    const second = pickRunnerUp(ranking);
    appState.lastRunnerUp = second;
    el.classList.toggle("hidden", !second);
    if (!second) return;
    document.getElementById("res-second-name").innerText = second.face_shape_name;
    document.getElementById("res-second-confidence").innerText = `${Number(second.confidence).toFixed(1)}%`;
}

/** Below this the top two shapes are close: say so plainly on the result. */
export const LOW_CONFIDENCE = 55;

function renderWhy(measurements, prediction) {
    document.getElementById("res-low")?.classList.toggle("hidden", !(prediction.confidence < LOW_CONFIDENCE));
    const card = document.getElementById("res-why");
    const list = document.getElementById("res-why-list");
    if (!card || !list) return;
    const ratios = measurements?.ratios || null;
    const rows = describeProportions(ratios);
    card.classList.toggle("hidden", rows.length === 0);
    list.innerHTML = "";
    for (const r of rows) {
        const li = document.createElement("li");
        li.append(el("span", "", r.label), el("b", "", r.value.toFixed(2)), el("em", "", r.text));
        list.append(li);
    }
    // which measurements agree with the model's answer (the model's answer always stands)
    const { support, note } = explainShape(prediction.face_shape, ratios);
    const sup = document.getElementById("res-why-support");
    if (sup) {
        sup.innerHTML = "";
        support.forEach((t) => sup.append(el("li", "", t)));
        sup.classList.toggle("hidden", !support.length);
    }
    const noteEl = document.getElementById("res-why-shape-note");
    if (noteEl) { noteEl.textContent = note || ""; noteEl.classList.toggle("hidden", !note); }
    const meta = document.getElementById("res-why-meta");
    if (meta) {
        const p = measurements?.pose;
        const src = measurements?.source === "camera" ? `ค่ามัธยฐานจากกล้อง ${measurements.frames} เฟรม` : "วัดจากรูปที่อัปโหลด";
        meta.textContent = p ? `${src} · มุมหน้า หัน ${p.yaw}° ก้ม/เงย ${p.pitch}° เอียง ${p.roll}°` : src;
    }
}

let sharingResult = false;

/** Shares the face-shape result as an image card (photo + shape + confidence). */
export async function shareResult() {
    if (!appState.resultObj || sharingResult) return;
    sharingResult = true;
    const name = document.getElementById("res-shape").innerText || appState.resultObj.name;
    const confidence = document.getElementById("res-confidence").innerText;
    const model = appState.lastModelVersion ? ` · โมเดล ${modelLabel(appState.lastModelVersion)}` : "";
    const second = appState.lastRunnerUp;
    try {
        const blob = await buildShareCard({
            title: "รูปหน้าของฉันคือ",
            headline: name,
            sub: `ตรงกัน ${confidence}${model}`,
            photo: appState.selectedImg,
            rows: second ? [{ label: "ใกล้เคียงรองลงมา", value: `${second.face_shape_name} ${Number(second.confidence).toFixed(1)}%` }] : [],
        });
        const how = await shareCard({
            blob,
            filename: `ushape-${appState.resultObj.id}.png`,
            title: "uShape · รูปหน้าของฉัน",
            text: `รูปหน้าของฉันคือ ${name} (${confidence}) วิเคราะห์ด้วย uShape`,
        });
        if (how === "downloaded") showToast("บันทึกรูปผลวิเคราะห์แล้ว และคัดลอกข้อความพร้อมลิงก์ไว้ให้", "success");
    } catch (err) {
        console.error(err);
        showToast("สร้างรูปสำหรับแชร์ไม่สำเร็จ กรุณาลองใหม่", "error");
    } finally {
        sharingResult = false;
    }
}

function findMatchingFavorite() {
    const img = appState.selectedImg;
    return appState.favorites.find((f) => f.face_shape === appState.resultObj.id && (
        f.image_data_url ? f.image_data_url === img : favoritePhotoKey(f.id) === photoKey(img)   // saved without photo: compare fingerprints
    ));
}

function updateFavoriteButtonState() {
    const favBtn = document.getElementById("btn-favorite");
    const isFavorited = Boolean(findMatchingFavorite());
    favBtn.innerHTML = isFavorited ? '<i class="fa-solid fa-heart"></i>' : '<i class="fa-regular fa-heart"></i>';
    favBtn.classList.toggle("text-rose-500", isFavorited);
    favBtn.classList.toggle("text-slate-400", !isFavorited);
    favBtn.setAttribute("aria-pressed", String(isFavorited));
}

// ---------- Favorites toggle (result screen heart button) ----------
export async function toggleFavorite() {
    if (appState.currentRole === "guest") {
        showToast("ต้องเข้าสู่ระบบเป็นสมาชิกก่อนจึงจะบันทึกรายการโปรดได้", "error");
        return;
    }
    if (!appState.resultObj || !appState.selectedImg) return;

    const existing = findMatchingFavorite();
    try {
        if (existing) {
            await apiClient.deleteFavorite(existing.id);
            forgetFavoritePhoto(existing.id);
            appState.favorites = appState.favorites.filter((f) => f.id !== existing.id);
            showToast("นำออกจากรายการโปรดแล้ว", "info");
        } else {
            const created = await apiClient.createFavorite({
                face_shape: appState.resultObj.id,
                face_shape_name: appState.resultObj.name,
                confidence: document.getElementById("res-confidence").innerText,
                image_data_url: canStorePhotos() ? appState.selectedImg : null,   // PDPA: photo only with consent
            });
            if (!created.image_data_url) rememberFavoritePhoto(created.id, appState.selectedImg);
            appState.favorites.unshift(created);
            showToast("บันทึกเป็นรายการโปรดแล้ว", "success");
        }
        updateFavoriteButtonState();
        updateFavBadge();
    } catch (err) {
        console.error(err);
        showToast(err.message || "ทำรายการไม่สำเร็จ กรุณาลองใหม่อีกครั้ง", "error");
    }
}
