/**
 * Every threshold used by the face-measurement features in one place
 * (pose gate, frame smoothing, proportion bands). Angles in degrees.
 */

/** Scan camera / upload: the face must be this close to frontal before it is analysed. */
export const POSE_GATE = Object.freeze({
    maxYawDeg: 12,          // turning left / right
    maxPitchDeg: 15,        // nodding up / down (after PITCH_NEUTRAL_DEG is removed)
    maxRollDeg: 10,         // tilting the head sideways
    minFaceWidthFrac: 0.25, // cheek-to-cheek (234–454) width as a fraction of the frame width
    minFaceWidthFracUpload: 0.12, // uploads are often half-body shots; the server crops the face itself
    holdMs: 500,            // must stay inside the limits this long before capture is allowed
});

/**
 * Raw pitch reading of a level, frontal face, removed before the gate is checked. A frontal
 * portrait photo read 0.5°, so no offset is applied; drawn (non-photo) face images read 8–17°
 * and were not used. Raise this if real frontal camera frames keep reading the same angle.
 */
export const PITCH_NEUTRAL_DEG = 0;

/** Live landmark detection on the scan camera (the AR try-on screens have their own loops). */
export const LIVE_DETECT_FPS = 15;

/** Landmark smoothing: median of the last N frames that passed the pose gate. */
export const SMOOTHING = Object.freeze({
    frames: 20,
});

/**
 * Proportion bands (3D distances). Each band: [low, high]; below low / above high gets the
 * "low" / "high" wording. Calibrated on frontal photos of the five face shapes.
 */
export const RATIO_BANDS = Object.freeze({
    lengthToWidth: [1.13, 1.22],     // d(10,152) / d(234,454)
    foreheadToCheek: [0.82, 0.93],   // d(54,284) / d(234,454)
    jawToCheek: [0.79, 0.86],        // d(172,397) / d(234,454)
});
