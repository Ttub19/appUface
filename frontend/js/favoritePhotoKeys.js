// When a favorite is saved without its photo (no PDPA consent), the server has nothing
// to compare the current photo with, so the heart button could not tell it was already
// saved. We keep a short fingerprint of the photo per favorite id in this browser only
// (a hash, not the photo), and compare fingerprints instead. Stored per account.
import { appState } from "./state.js";

const storeKey = () => `ushape.favPhotoKeys.${appState.currentUser?.id || "anon"}`;
let lastSrc = null;
let lastKey = null;

/** FNV-1a 32-bit over the data URL + its length: cheap, stable, not reversible to the image. */
export function photoKey(src) {
    if (!src) return null;
    if (src === lastSrc) return lastKey;
    let h = 0x811c9dc5;
    for (let i = 0; i < src.length; i++) {
        h ^= src.charCodeAt(i);
        h = Math.imul(h, 0x01000193) >>> 0;
    }
    lastSrc = src;
    lastKey = `${h.toString(16)}-${src.length}`;
    return lastKey;
}

function load() {
    try { return JSON.parse(localStorage.getItem(storeKey()) || "{}") || {}; } catch { return {}; }
}

function store(map) {
    try { localStorage.setItem(storeKey(), JSON.stringify(map)); } catch { /* storage unavailable */ }
}

export const favoritePhotoKey = (id) => load()[id] || null;

export function rememberFavoritePhoto(id, src) {
    const key = photoKey(src);
    if (!id || !key) return;
    store({ ...load(), [id]: key });
}

export function forgetFavoritePhoto(id) {
    const map = load();
    if (id in map) { delete map[id]; store(map); }
}

/** Drop fingerprints of favorites that no longer exist on the server. */
export function pruneFavoritePhotos(ids) {
    const keep = new Set(ids.map(String));
    const map = load();
    const next = Object.fromEntries(Object.entries(map).filter(([id]) => keep.has(id)));
    if (Object.keys(next).length !== Object.keys(map).length) store(next);
}

