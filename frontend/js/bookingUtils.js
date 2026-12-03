const META={pending:["รอยืนยัน","warning"],confirmed:["ยืนยันแล้ว","success"],rejected:["ร้านปฏิเสธ","danger"],cancelled:["ยกเลิกแล้ว","neutral"],completed:["เสร็จสิ้น","info"]};
export const escapeHtml=v=>String(v??"").replace(/[&<>'"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"})[c]);
/** Only inline data:image URLs are shown as stored photos; anything else becomes an empty src. */
export const safeImageSrc=v=>/^data:image\/(png|jpe?g|webp|gif);base64,[A-Za-z0-9+/=]+$/.test(String(v??""))?String(v):"";
export function parseTags(v){const seen=new Set;return String(v??"").split(",").map(x=>x.trim()).filter(x=>{const k=x.toLowerCase();if(!x||seen.has(k))return false;seen.add(k);return true}).slice(0,20)}
export function statusMeta(v){const m=META[v]||[v||"ไม่ทราบสถานะ","neutral"];return{label:m[0],tone:m[1]}}
export function thaiDate(v){const d=new Date(v);return Number.isNaN(d.getTime())?"-":new Intl.DateTimeFormat("th-TH",{dateStyle:"medium",timeStyle:"short",timeZone:"Asia/Bangkok"}).format(d)}
export function mapUrls(lat,lng){lat=Number(lat);lng=Number(lng);if(!Number.isFinite(lat)||!Number.isFinite(lng)||Math.abs(lat)>90||Math.abs(lng)>180)return null;const o=["https:","","www.google.com"].join("/"),p=`${lat},${lng}`;return{embed:`${o}/maps?q=${encodeURIComponent(p)}&z=15&output=embed`,directions:`${o}/maps/dir/?api=1&destination=${encodeURIComponent(p)}`}}
export function localDate(days=1){const d=new Date;d.setDate(d.getDate()+days);return new Date(d-d.getTimezoneOffset()*60000).toISOString().slice(0,10)}
// Experience is picked from ranges; the API keeps a whole number of years, so each range sends its lower bound.
export const EXPERIENCE_OPTIONS=[[0,"น้อยกว่า 1 ปี"],[1,"1–2 ปี"],[3,"3–5 ปี"],[6,"6–10 ปี"],[10,"มากกว่า 10 ปี"]];
export const experienceSelect=(id,selected="")=>`<select id="${id}"><option value="" ${selected===""?"selected":""} disabled>เลือกช่วงประสบการณ์</option>${EXPERIENCE_OPTIONS.map(([v,l])=>`<option value="${v}" ${String(selected)===String(v)?"selected":""}>${l}</option>`).join("")}</select>`;
/** Reads "lat,lng" out of a pasted Google Maps link or plain "lat, lng" text. Short maps.app.goo.gl links carry no coordinates → null. */
export function parseMapLink(v){const t=decodeURIComponent(String(v??"").trim());const pats=[/!3d(-?\d+(?:\.\d+)?)!4d(-?\d+(?:\.\d+)?)/,/@(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)/,/[?&](?:q|query|ll|destination|center)=(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)/,/^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)$/];for(const r of pats){const m=t.match(r);if(m){const lat=Number(m[1]),lng=Number(m[2]);if(Math.abs(lat)<=90&&Math.abs(lng)<=180)return{latitude:lat,longitude:lng}}}return null}
export const inThailand=(lat,lng)=>Number(lat)>=5.5&&Number(lat)<=20.6&&Number(lng)>=97.3&&Number(lng)<=105.7;
