// Share cards: draws a result as a PNG and hands it to the phone's share sheet.
// Fallbacks: share text + link (no file sharing), then download the PNG and copy the text.

const CARD_W = 1080;
const CARD_H = 1350;

function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
}

function fontFamily() {
    return getComputedStyle(document.body).fontFamily || "sans-serif";
}

/** Public app link (GitHub Pages or the lab server), without query/hash. */
export function appLink() {
    return `${location.origin}${location.pathname}`;
}

function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
}

/** Draws `img` to cover the box (centre crop), clipped to rounded corners. */
function drawCover(ctx, img, x, y, w, h, r, { mirror = false } = {}) {
    const iw = img.videoWidth || img.naturalWidth || img.width;
    const ih = img.videoHeight || img.naturalHeight || img.height;
    if (!iw || !ih) return;
    const s = Math.max(w / iw, h / ih);
    const sw = w / s, sh = h / s;
    ctx.save();
    roundRect(ctx, x, y, w, h, r);
    ctx.clip();
    if (mirror) { ctx.translate(x * 2 + w, 0); ctx.scale(-1, 1); }
    // keep a little more of the top than the bottom: faces sit in the upper half of a portrait
    ctx.drawImage(img, (iw - sw) / 2, (ih - sh) * .4, sw, sh, x, y, w, h);
    ctx.restore();
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = src;
    });
}

/**
 * Builds a share card.
 * @param {object} o
 * @param {string} o.title       small heading, e.g. "รูปหน้าของฉัน"
 * @param {string} o.headline    big text, e.g. "หน้ารูปไข่ (Oval)"
 * @param {string} o.sub         line under the headline
 * @param {Array<{label:string,value:string,pct?:number}>} [o.rows] metric rows with optional bars (0-100)
 * @param {Array<CanvasImageSource>} [o.layers] images drawn on top of each other in the photo box
 * @param {boolean} [o.mirror]   mirror the photo layers (front camera)
 * @param {string} [o.photo]     image data URL for the photo box (used when no layers)
 * @returns {Promise<Blob>}
 */
export async function buildShareCard({ title, headline, sub, rows = [], layers = null, mirror = false, photo = null }) {
    const c = document.createElement("canvas");
    c.width = CARD_W;
    c.height = CARD_H;
    const ctx = c.getContext("2d");
    const font = fontFamily();
    const accent = cssVar("--accent", "#3E5C9A");
    const ink = cssVar("--ink", "#141E3C");
    const ink3 = cssVar("--ink-3", "#5F667A");
    const soft = cssVar("--accent-soft", "#E8EEF7");

    ctx.fillStyle = cssVar("--bg", "#F5F7FB");
    ctx.fillRect(0, 0, CARD_W, CARD_H);

    const pad = 64;
    const TEXT_H = 72 + 78 + 56 + 40;            // title, headline, sub, gap
    const FOOTER_H = 130;
    const rowsH = rows.reduce((sum, row) => sum + 58 + (typeof row.pct === "number" ? 14 : 0), 0);
    const photoH = Math.max(380, Math.min(760, CARD_H - pad - TEXT_H - rowsH - FOOTER_H));
    ctx.fillStyle = soft;
    roundRect(ctx, pad, pad, CARD_W - pad * 2, photoH, 40);
    ctx.fill();
    const srcs = layers?.length ? layers : photo ? [await loadImage(photo).catch(() => null)] : [];
    for (const layer of srcs.filter(Boolean)) drawCover(ctx, layer, pad, pad, CARD_W - pad * 2, photoH, 40, { mirror });

    let y = pad + photoH + 72;
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = ink3;
    ctx.font = `500 34px ${font}`;
    ctx.fillText(title, pad, y);
    y += 78;
    ctx.fillStyle = ink;
    ctx.font = `700 64px ${font}`;
    ctx.fillText(headline, pad, y, CARD_W - pad * 2);
    y += 56;
    ctx.fillStyle = accent;
    ctx.font = `500 36px ${font}`;
    ctx.fillText(sub, pad, y, CARD_W - pad * 2);
    y += 40;

    for (const row of rows) {
        y += 58;
        ctx.fillStyle = ink3;
        ctx.font = `400 32px ${font}`;
        ctx.fillText(row.label, pad, y);
        ctx.fillStyle = ink;
        ctx.font = `600 32px ${font}`;
        ctx.textAlign = "right";
        ctx.fillText(row.value, CARD_W - pad, y);
        ctx.textAlign = "left";
        if (typeof row.pct === "number") {
            const bw = CARD_W - pad * 2;
            ctx.fillStyle = soft;
            roundRect(ctx, pad, y + 14, bw, 10, 5);
            ctx.fill();
            ctx.fillStyle = accent;
            roundRect(ctx, pad, y + 14, Math.max(10, bw * Math.min(100, Math.max(0, row.pct)) / 100), 10, 5);
            ctx.fill();
            y += 14;
        }
    }

    ctx.fillStyle = ink3;
    ctx.font = `600 30px ${font}`;
    ctx.fillText("uShape", pad, CARD_H - 56);
    ctx.font = `400 26px ${font}`;
    ctx.textAlign = "right";
    ctx.fillText(location.host, CARD_W - pad, CARD_H - 56);
    ctx.textAlign = "left";

    return new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve(b) : reject(new Error("toBlob failed"))), "image/png"));
}

function download(blob, filename) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}

/**
 * Shares a card image with text. Returns what happened:
 * "shared" | "cancelled" | "downloaded" (image saved; text copied when possible).
 */
export async function shareCard({ blob, filename, title, text }) {
    const url = appLink();
    const file = blob ? new File([blob], filename, { type: "image/png" }) : null;
    try {
        if (file && navigator.canShare?.({ files: [file] })) {
            await navigator.share({ files: [file], title, text: `${text}\n${url}` });
            return "shared";
        }
        if (!blob && navigator.share) {
            await navigator.share({ title, text, url });
            return "shared";
        }
    } catch (err) {
        if (err?.name === "AbortError") return "cancelled";
        console.warn("Web Share failed, falling back to download:", err);
    }
    if (blob) download(blob, filename);
    try { await navigator.clipboard?.writeText(`${text}\n${url}`); } catch { /* clipboard blocked */ }
    return "downloaded";
}
