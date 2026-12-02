// In-app replacement for the browser's prompt()/confirm(): same look as the rest of the site,
// focus stays inside, Esc / backdrop click cancels, and quick-pick reasons save typing.
import { escapeHtml as e } from "../bookingUtils.js";

/**
 * @param {object} o
 * @param {string} o.title
 * @param {string} [o.message]
 * @param {{label:string, placeholder?:string, required?:boolean, quick?:string[], value?:string}} [o.input]
 * @param {string} [o.confirmText]
 * @param {string} [o.cancelText]
 * @param {boolean} [o.danger]
 * @returns {Promise<string|null>} the typed text ("" when there is no input), or null when cancelled
 */
export function askDialog({ title, message = "", input = null, confirmText = "ตกลง", cancelText = "ยกเลิก", danger = false }) {
    return new Promise((resolve) => {
        const d = document.createElement("dialog");
        d.className = "app-dialog";
        d.setAttribute("aria-labelledby", "app-dialog-title");
        d.innerHTML = `<form method="dialog" class="app-dialog-body">
            <h3 id="app-dialog-title">${e(title)}</h3>
            ${message ? `<p class="app-dialog-message">${e(message)}</p>` : ""}
            ${input ? `<label class="app-dialog-field"><span>${e(input.label)}${input.required ? "" : ' <em>(ไม่บังคับ)</em>'}</span>
                ${input.quick?.length ? `<div class="app-dialog-chips">${input.quick.map((q) => `<button type="button" data-quick="${e(q)}">${e(q)}</button>`).join("")}</div>` : ""}
                <textarea rows="3" maxlength="500" placeholder="${e(input.placeholder || "")}">${e(input.value || "")}</textarea>
                <small class="app-dialog-error" hidden>กรุณาระบุเหตุผล</small></label>` : ""}
            <div class="app-dialog-actions">
                <button type="button" class="app-dialog-cancel">${e(cancelText)}</button>
                <button type="submit" class="app-dialog-ok ${danger ? "is-danger" : ""}">${e(confirmText)}</button>
            </div></form>`;
        document.body.appendChild(d);
        const ta = d.querySelector("textarea"), err = d.querySelector(".app-dialog-error");
        let result = null;
        const finish = () => { d.close(); };
        d.querySelectorAll("[data-quick]").forEach((b) => b.addEventListener("click", () => {
            ta.value = b.dataset.quick; err.hidden = true; ta.focus();
        }));
        d.querySelector(".app-dialog-cancel").addEventListener("click", () => { result = null; finish(); });
        d.addEventListener("click", (ev) => { if (ev.target === d) { result = null; finish(); } });
        d.querySelector("form").addEventListener("submit", (ev) => {
            const v = ta ? ta.value.trim() : "";
            if (input?.required && !v) { ev.preventDefault(); err.hidden = false; ta.focus(); return; }
            result = v;
        });
        d.addEventListener("close", () => { d.remove(); resolve(result); });
        d.showModal();
        (ta || d.querySelector(".app-dialog-ok")).focus();
    });
}
