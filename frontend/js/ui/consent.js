// PDPA consent: a banner on the first visit, a settings dialog, and canStorePhotos()
// for the screens that save the face photo to the server (history, favorites).
// Guests: the answer lives in localStorage only. Signed-in users: every decision is
// also recorded on the server (POST /consent, append-only) and the server's latest
// answer wins on login, so the choice follows the account to other devices.
// The server enforces it too: without consent it drops the photo on save.
// Bump CONSENT_VERSION (here and in backend app/services/consent.py) when the wording changes.
import { showToast } from "./toast.js";
import { apiClient } from "../apiClient.js";

const CONSENT_KEY = "ushape.consent";
const CONSENT_VERSION = 1;
let lastFocus = null;

export function getConsent() {
    try {
        const c = JSON.parse(localStorage.getItem(CONSENT_KEY) || "null");
        return c && c.version === CONSENT_VERSION ? c : null;
    } catch {
        return null;
    }
}

/** True only after the user explicitly allowed keeping face photos with their account. */
export const canStorePhotos = () => getConsent()?.photos === true;

const $ = (id) => document.getElementById(id);

function storeLocal(photos, at = new Date().toISOString()) {
    try {
        localStorage.setItem(CONSENT_KEY, JSON.stringify({ version: CONSENT_VERSION, photos, at }));
    } catch { /* storage unavailable: ask again next visit */ }
    $("consent-banner")?.classList.add("hidden");
    syncConsentStatus();
}

async function saveConsent(photos) {
    storeLocal(photos);
    closeConsentSettings();
    if (apiClient.isAuthenticated()) {
        try {
            await apiClient.recordConsent(photos, CONSENT_VERSION);
        } catch (err) {
            console.error("[consent] server record failed", err);
            showToast("บันทึกความยินยอมเข้าบัญชีไม่สำเร็จ ระบบจะลองใหม่ตอนเข้าสู่ระบบครั้งถัดไป", "error");
            return;
        }
    }
    showToast(photos ? "ยินยอมให้เก็บรูปกับบัญชีแล้ว" : "บันทึกแล้ว: ไม่เก็บรูปใบหน้าไว้กับบัญชี", "success");
}

export const acceptAllConsent = () => saveConsent(true);
export const acceptNecessaryConsent = () => saveConsent(false);
export const saveConsentSettings = () => saveConsent(Boolean($("consent-photos")?.checked));

/**
 * Called after login / session restore. Server answer (current wording) wins; if the
 * server has none but this browser does (chosen as a guest, or an earlier failed save),
 * that choice is sent up so the account has a record.
 */
export async function syncConsentWithAccount() {
    try {
        const server = await apiClient.getConsent();
        if (server.photos !== null && server.version === CONSENT_VERSION) {
            storeLocal(server.photos, server.at);
            return;
        }
        const local = getConsent();
        if (local) {
            await apiClient.recordConsent(local.photos, CONSENT_VERSION);
        } else {
            $("consent-banner")?.classList.remove("hidden");   // never answered (or wording changed): ask
        }
    } catch (err) {
        console.error("[consent] sync failed", err);           // the server still refuses photos without consent
    }
}

/** On logout: the next person on this browser chooses for themselves. */
export function clearLocalConsent() {
    try { localStorage.removeItem(CONSENT_KEY); } catch { /* ignore */ }
    $("consent-banner")?.classList.remove("hidden");
    syncConsentStatus();
}

export function openConsentSettings() {
    lastFocus = document.activeElement;
    $("consent-photos").checked = canStorePhotos();
    $("consent-modal").classList.remove("hidden");
    $("consent-photos").focus();
}

export function closeConsentSettings() {
    const modal = $("consent-modal");
    if (!modal || modal.classList.contains("hidden")) return;
    modal.classList.add("hidden");
    lastFocus?.focus?.();
}

/** Shows the current choice on the profile screen. */
function syncConsentStatus() {
    const el = $("privacy-photo-status");
    if (!el) return;
    const c = getConsent();
    el.textContent = !c ? "ยังไม่ได้เลือก"
        : c.photos ? "ยินยอมให้เก็บรูปใบหน้า" : "ไม่เก็บรูปใบหน้า (บันทึกเฉพาะผล)";
}

export function initConsent() {
    if (!getConsent()) $("consent-banner")?.classList.remove("hidden");
    syncConsentStatus();
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeConsentSettings(); });
}
