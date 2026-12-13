/**
 * 3D face geometry from MediaPipe Face Landmarker points (pure functions, no DOM).
 *
 * MediaPipe gives x and y as fractions of the image width / height and z on the same scale
 * as x. Everything here works on pixel coordinates: X = x·W, Y = y·H, Z = z·W, so a distance
 * means the same thing horizontally, vertically and in depth.
 */
import { POSE_GATE, PITCH_NEUTRAL_DEG } from "./faceConfig.js";

export const FACE_POINTS = Object.freeze({
    FOREHEAD: 10, CHIN: 152,
    CHEEK_L: 234, CHEEK_R: 454,
    EYE_L_OUTER: 33, EYE_R_OUTER: 263,
    FOREHEAD_L: 54, FOREHEAD_R: 284,
    JAW_L: 172, JAW_R: 397,
});
const P = FACE_POINTS;
const DEG = 180 / Math.PI;

/** Normalised landmarks -> [{x, y, z}] in pixels (z scaled by the width, like MediaPipe). */
export function toPixel3D(landmarks, W, H) {
    if (!Array.isArray(landmarks) && !ArrayBuffer.isView(landmarks)) throw new TypeError("landmarks must be an array");
    if (!(W > 0 && H > 0)) throw new RangeError("image size must be positive");
    return Array.from(landmarks, (p) => ({ x: p.x * W, y: p.y * H, z: (p.z || 0) * W }));
}

export function dist3D(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

export function dist2D(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Head pose in degrees from pixel 3D points.
 *   yaw   = atan2(Z454 − Z234, X454 − X234)   cheek to cheek
 *   pitch = atan2(Z152 − Z10,  Y152 − Y10)    forehead to chin (minus PITCH_NEUTRAL_DEG)
 *   roll  = atan2(Y263 − Y33,  X263 − X33)    outer eye corners
 * `mirrored`: the frame the points came from is shown flipped left-right, so yaw changes sign
 * to match what the user sees.
 */
export function headPose(points, { mirrored = false, pitchNeutralDeg = PITCH_NEUTRAL_DEG } = {}) {
    const cl = points[P.CHEEK_L], cr = points[P.CHEEK_R];
    const top = points[P.FOREHEAD], chin = points[P.CHIN];
    const el = points[P.EYE_L_OUTER], er = points[P.EYE_R_OUTER];
    let yaw = Math.atan2(cr.z - cl.z, cr.x - cl.x) * DEG;
    if (mirrored) yaw = -yaw;
    const pitch = Math.atan2(chin.z - top.z, chin.y - top.y) * DEG - pitchNeutralDeg;
    const roll = Math.atan2(er.y - el.y, er.x - el.x) * DEG;
    return { yaw, pitch, roll };
}

/** Cheek-to-cheek width (2D, in the image) as a fraction of the frame width. */
export function faceWidthFraction(points, W) {
    return dist2D(points[P.CHEEK_L], points[P.CHEEK_R]) / W;
}

/**
 * Pose gate for one frame. Returns { ok, pose, widthFrac, issue } where issue is the most
 * important thing to fix (null when ok): "small" | "yaw" | "pitch" | "roll".
 */
export function checkPose(points, W, { gate = POSE_GATE, mirrored = false } = {}) {
    const pose = headPose(points, { mirrored });
    const widthFrac = faceWidthFraction(points, W);
    let issue = null;
    if (widthFrac < gate.minFaceWidthFrac) issue = "small";
    else if (Math.abs(pose.yaw) > gate.maxYawDeg) issue = "yaw";
    else if (Math.abs(pose.pitch) > gate.maxPitchDeg) issue = "pitch";
    else if (Math.abs(pose.roll) > gate.maxRollDeg) issue = "roll";
    return { ok: issue === null, pose, widthFrac, issue };
}

/** Thai guidance for a pose-gate result. */
export const POSE_MESSAGES = Object.freeze({
    none: "ไม่เห็นใบหน้า ให้หน้าอยู่ในกรอบ",
    small: "ขยับเข้ามาใกล้อีกนิด",
    yaw: "หันหน้าตรงเข้าหากล้อง",
    pitch: "อย่าก้ม/เงย มองตรงระดับสายตา",
    roll: "เอียงศีรษะให้ตรง",
    hold: "ดีแล้ว อยู่นิ่ง ๆ สักครู่",
    ready: "พร้อมแล้ว",
});

/**
 * Face proportions from 3D distances (dist = dist3D) or image-plane ones (dist = dist2D, for
 * comparison). length = d(10,152), cheek = d(234,454), forehead = d(54,284), jaw = d(172,397).
 */
export function faceRatios(points, dist = dist3D) {
    const cheek = dist(points[P.CHEEK_L], points[P.CHEEK_R]);
    if (!(cheek > 0)) return null;
    return {
        lengthToWidth: dist(points[P.FOREHEAD], points[P.CHIN]) / cheek,
        foreheadToCheek: dist(points[P.FOREHEAD_L], points[P.FOREHEAD_R]) / cheek,
        jawToCheek: dist(points[P.JAW_L], points[P.JAW_R]) / cheek,
    };
}

/**
 * Hold-to-capture timer: passes once the gate has been ok continuously for holdMs.
 * update(ok, timeMs) -> { ready, progress 0..1 }.
 */
export class PoseHold {
    constructor(holdMs = POSE_GATE.holdMs) { this.holdMs = holdMs; this.since = null; }
    reset() { this.since = null; }
    update(ok, t) {
        if (!ok) { this.since = null; return { ready: false, progress: 0 }; }
        if (this.since === null) this.since = t;
        const progress = this.holdMs > 0 ? Math.min(1, (t - this.since) / this.holdMs) : 1;
        return { ready: progress >= 1, progress };
    }
}

/** Rotates pixel points about (cx, cy, cz) by yaw (about Y) then pitch (about X), in degrees. For tests and the 2D/3D table. */
export function rotatePoints(points, { yawDeg = 0, pitchDeg = 0, rollDeg = 0 } = {}, center = null) {
    const c = center || points.reduce((s, p) => ({ x: s.x + p.x / points.length, y: s.y + p.y / points.length, z: s.z + p.z / points.length }), { x: 0, y: 0, z: 0 });
    const ay = yawDeg / DEG, ap = pitchDeg / DEG, ar = rollDeg / DEG;
    return points.map((p) => {
        let x = p.x - c.x, y = p.y - c.y, z = p.z - c.z;
        [x, z] = [x * Math.cos(ay) + z * Math.sin(ay), -x * Math.sin(ay) + z * Math.cos(ay)];
        [y, z] = [y * Math.cos(ap) - z * Math.sin(ap), y * Math.sin(ap) + z * Math.cos(ap)];
        [x, y] = [x * Math.cos(ar) - y * Math.sin(ar), x * Math.sin(ar) + y * Math.cos(ar)];
        return { x: x + c.x, y: y + c.y, z: z + c.z };
    });
}
