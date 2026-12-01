/**
 * Hairstyle catalogue for the real-time try-on.
 *
 * Every style is a photo-real hairpiece cut out of a generated product shot
 * (transparent WebP in assets/hair/real/). Each image carries its own
 * calibration, measured from the face opening in the picture:
 *   - `viewBox`: the image's pixel size (it is drawn 1:1 in its own pixels)
 *   - `anchor`: the hairline point that sits on MediaPipe landmark 10. For
 *     styles with bangs the real hairline is hidden, so it is placed a fixed
 *     distance above the bottom of the fringe.
 *   - `faceWidthPx`: width of the face opening at temple level = the width
 *     the visible face should fill.
 *
 * `faceShapes` uses the same ids as data.js / the backend classifier.
 * `categories` drive the picker's chips (see HAIR_CATEGORIES).
 * `depth` = how far the hair mass sits behind the forehead, as a fraction of
 * head width (used to counter-shift the asset when the head turns).
 */

/** Template the original vector styles were drawn on (kept for any SVG style added later). */
export const HAIR_ASSET_VIEWBOX = Object.freeze({ width: 400, height: 560 });

/**
 * Live-camera calibration (from a real try-on screenshot):
 * - Size: a face opening of N px should be drawn where the temple landmarks
 *   (127/356) are 0.92·N apart. (0.8 from the glasses fit was 15% too big for
 *   hair — the user had to drag the size slider to its 75% minimum.)
 * - Height: MediaPipe landmark 10 is on the mid-forehead, not at the real
 *   hairline: it sits 0.235 face-widths below it. Without this every style
 *   sat too low and bangs covered the eyes.
 */
export const HAIR_LANDMARK_WIDTH_RATIO = .92;
export const LANDMARK10_BELOW_HAIRLINE = .235;

export const HAIR_CATEGORIES = Object.freeze([
    { id: "all", label: "ทั้งหมด" },
    { id: "men", label: "ทรงผู้ชาย" },
    { id: "women", label: "ทรงผู้หญิง" },
    { id: "short", label: "ผมสั้น" },
    { id: "medium", label: "ผมประบ่า" },
    { id: "long", label: "ผมยาว" },
    { id: "bangs", label: "มีหน้าม้า" },
]);

const style = ({ calib, ...s }) => Object.freeze({
    depth: .4,
    ...s,
    src: `assets/hair/real/${s.id}.webp`,
    viewBox: Object.freeze({ width: calib[0], height: calib[1] }),
    // calib[3] is the hairline; the point that goes on landmark 10 is a bit lower
    anchor: Object.freeze({ x: calib[2], y: calib[3] + LANDMARK10_BELOW_HAIRLINE * calib[4] }),
    hairlineY: calib[3],
    faceWidthPx: calib[4],
    headWidth: calib[4] * HAIR_LANDMARK_WIDTH_RATIO,
});

// calib: [width, height, anchorX, anchorY, faceWidthPx] — from the cut-out pipeline
export const HAIR_STYLES = Object.freeze([
    // ---- men ----
    style({ id: "pompadour", name: "Pompadour", gender: "male", categories: ["men", "short"], calib: [491, 529, 244.5, 250, 364],
        faceShapes: ["oval", "square"], desc: "เปิดหน้าผาก เพิ่มวอลลุ่มด้านบน ช่วยบาลานซ์กรามเหลี่ยม" }),
    style({ id: "quiff", name: "Quiff", gender: "male", categories: ["men", "short"], calib: [495, 496, 251, 236, 360],
        faceShapes: ["round", "oval"], desc: "ยกผมด้านหน้าให้สูง ทำให้หน้ากลมดูยาวขึ้น" }),
    style({ id: "side-part", name: "Side Part", gender: "male", categories: ["men", "short"], depth: .35, calib: [489, 477, 242.5, 194, 364],
        faceShapes: ["heart", "oblong"], desc: "แสกข้างเรียบ ไม่เพิ่มความสูง เหมาะกับหน้ายาว/หน้าผากกว้าง" }),
    style({ id: "two-block", name: "Two Block", gender: "male", categories: ["men", "short", "bangs"], calib: [495, 405, 244.5, 221, 360],
        faceShapes: ["oval", "oblong", "heart"], desc: "ทรงเกาหลี ด้านบนยาวปรกหน้าผาก ด้านข้างสั้น" }),
    style({ id: "middle-part", name: "Middle Part", gender: "male", categories: ["men", "short"], calib: [508, 550, 254.8, 135.8, 329],
        faceShapes: ["oval", "square", "heart"], desc: "แสกกลางเปิดหน้าผากเป็นทรงม่าน ช่วยให้หน้าดูเรียว" }),
    style({ id: "comma-hair", name: "Comma Hair", gender: "male", categories: ["men", "short", "bangs"], calib: [482, 463, 241, 109.2, 339],
        faceShapes: ["round", "oval", "oblong"], desc: "หน้าม้าปัดข้างม้วนปลายเป็นรูปลูกน้ำ ตัดความกลมของหน้า" }),
    style({ id: "french-crop", name: "French Crop", gender: "male", categories: ["men", "short", "bangs"], calib: [451, 399, 225.5, 193.7, 358],
        faceShapes: ["oval", "square", "oblong"], desc: "หน้าม้าสั้นตัดตรง ด้านข้างไล่สั้น ดูแลง่าย" }),
    style({ id: "messy-fringe", name: "Messy Fringe", gender: "male", categories: ["men", "short", "bangs"], calib: [526, 548, 261, 214, 330],
        faceShapes: ["oval", "oblong", "heart"], desc: "ผมยุ่งเป็นธรรมชาติ หน้าม้ายาวปรกหน้าผาก ลุคสบาย ๆ" }),
    style({ id: "slick-back", name: "Slick Back", gender: "male", categories: ["men", "short"], calib: [494, 487, 246, 196, 368],
        faceShapes: ["oval", "round", "square"], desc: "เสยหลังเรียบเงา เปิดหน้าผาก ทำให้หน้าดูยาวขึ้น" }),
    style({ id: "buzz-cut", name: "Buzz Cut", gender: "male", categories: ["men", "short"], calib: [468, 425, 234.5, 171, 376.7],
        faceShapes: ["oval", "square"], desc: "สั้นเกรียนทั้งหัว โชว์โครงหน้าชัด" }),
    style({ id: "crew-cut", name: "Crew Cut", gender: "male", categories: ["men",  "short"], calib: [520,  403,  263.5,  198.5,  410.4],
        faceShapes: ["round",  "oval"], desc: "สั้นเรียบร้อย ด้านบนยาวกว่าด้านข้างเล็กน้อย ทำให้หน้ากลมดูยาวขึ้น" }),
    style({ id: "spiky-textured", name: "Spiky", gender: "male", categories: ["men",  "short"], calib: [520,  485,  261.6,  221.1,  362.7],
        faceShapes: ["round",  "oval"], desc: "ผมตั้งชี้เป็นช่อ เพิ่มความสูงด้านบน ตัดความกลมของหน้า" }),
    style({ id: "faux-hawk", name: "Faux Hawk", gender: "male", categories: ["men",  "short"], calib: [520,  658,  263.4,  275.3,  413.6],
        faceShapes: ["round",  "oval"], desc: "ข้างสั้น ตรงกลางยกสูงเป็นสัน ช่วยให้หน้าดูยาว" }),
    style({ id: "curly-top-fade", name: "Curly Top Fade", gender: "male", categories: ["men",  "short",  "bangs"], calib: [520,  714,  257.9,  212.5,  430.9],
        faceShapes: ["square",  "oval"], desc: "ลอนแน่นด้านบน ไถข้างสูง ลอนนุ่มช่วยลดความเหลี่ยม" }),
    style({ id: "textured-side-sweep", name: "Side Sweep", gender: "male", categories: ["men",  "short",  "bangs"], calib: [520,  605,  282.6,  166.1,  371.3],
        faceShapes: ["square",  "oval"], desc: "ผมปัดเฉียงข้างเดียว เส้นทแยงช่วยลดมุมกราม" }),
    style({ id: "surfer-long", name: "Surfer Long", gender: "male", categories: ["men",  "medium"], depth: .35, calib: [520,  600,  257.1,  100.8,  176.5],
        faceShapes: ["square",  "oval"], desc: "ผมยาวประบ่าลอนธรรมชาติ แสกกลาง ปิดมุมกราม" }),
    style({ id: "korean-down-perm", name: "Down Perm", gender: "male", categories: ["men",  "short",  "bangs"], calib: [520,  748,  256.8,  152.6,  385.9],
        faceShapes: ["oblong",  "oval"], desc: "ดาวน์เพิร์มสไตล์เกาหลี หน้าม้าปิดหน้าผาก ตัดความยาวหน้า" }),
    style({ id: "caesar-cut", name: "Caesar Cut", gender: "male", categories: ["men",  "short",  "bangs"], calib: [520,  638,  258.1,  123.1,  429.4],
        faceShapes: ["oblong",  "oval"], desc: "สั้นเสมอ หน้าม้าตัดตรงกลางหน้าผาก ทำให้หน้าสั้นลง" }),
    style({ id: "modern-mullet", name: "Modern Mullet", gender: "male", categories: ["men",  "medium",  "bangs"], depth: .35, calib: [520,  731,  261.8,  153.6,  366.5],
        faceShapes: ["oblong",  "oval"], desc: "หน้าม้าซอย ด้านหลังยาว เพิ่มมิติด้านข้าง" }),
    style({ id: "fringe-crop-low", name: "Fringe Crop", gender: "male", categories: ["men",  "short",  "bangs"], calib: [520,  596,  260.6,  179.4,  411.1],
        faceShapes: ["heart",  "oval"], desc: "หน้าม้ายาวปิดหน้าผาก ด้านบนไม่ฟู บาลานซ์หน้าผากกว้าง" }),
    style({ id: "medium-flow", name: "Medium Flow", gender: "male", categories: ["men",  "medium"], depth: .35, calib: [520,  574,  245.5,  134.4,  264.4],
        faceShapes: ["heart",  "oval"], desc: "ผมยาวถึงใต้หู ปลายตีออก เพิ่มน้ำหนักช่วงกราม" }),
    style({ id: "ivy-league", name: "Ivy League", gender: "male", categories: ["men",  "short"], calib: [520,  656,  261.6,  189.7,  388.1],
        faceShapes: ["oval"], desc: "ข้างสั้น ด้านบนแสกข้างยกนิดหน่อย ดูสุภาพ" }),
    style({ id: "undercut-long-top", name: "Undercut", gender: "male", categories: ["men",  "medium"], depth: .35, calib: [520,  596,  310.7,  162.8,  290.4],
        faceShapes: ["oval"], desc: "ไถข้างสั้นมาก ด้านบนยาวปล่อยตกข้าง ลุคชัดเจน" }),
    style({ id: "man-bun-top-knot", name: "Top Knot", gender: "male", categories: ["men",  "long"], depth: .35, calib: [520,  539,  260.3,  287.2,  418.5],
        faceShapes: ["oval"], desc: "มัดจุกด้านบน เก็บผมเรียบ เปิดหน้า" }),
    // ---- women ----
    style({ id: "long-layers", name: "Long Layers", gender: "female", categories: ["women", "long"], depth: .3, calib: [508, 1203, 261.5, 107, 207],
        faceShapes: ["oval", "heart"], desc: "ผมยาวไล่เลเยอร์กรอบหน้า เพิ่มน้ำหนักช่วงล่างให้หน้ารูปหัวใจ" }),
    style({ id: "long-wavy", name: "Long Wavy", gender: "female", categories: ["women", "long"], depth: .3, calib: [558, 1209, 291, 137, 234.2],
        faceShapes: ["square", "oblong", "oval"], desc: "ผมยาวลอนคลื่นแสกข้าง ช่วยลดความเหลี่ยมของกราม" }),
    style({ id: "long-curly", name: "Long Curly", gender: "female", categories: ["women", "long"], depth: .3, calib: [556, 1204, 286.5, 110, 207],
        faceShapes: ["oblong", "square", "heart"], desc: "ผมยาวลอนดัดแน่น เพิ่มวอลลุ่มด้านข้าง เหมาะกับหน้ายาว" }),
    style({ id: "long-curtain", name: "Long + Curtain Bangs", gender: "female", categories: ["women", "long", "bangs"], depth: .3, calib: [475, 1304, 237, 143.6, 243],
        faceShapes: ["oblong", "heart", "square"], desc: "ผมยาวตรงกับหน้าม้าแสกกลาง กรอบหน้าให้ดูเรียว" }),
    style({ id: "hime-cut", name: "Hime Cut", gender: "female", categories: ["women", "long", "bangs"], depth: .3, calib: [473, 1309, 237, 159, 225],
        faceShapes: ["round", "oblong", "oval"], desc: "หน้าม้าตรงกับผมข้างแก้มตัดเสมอ ช่วยให้แก้มดูเรียว" }),
    style({ id: "bangs-bob", name: "Bob + Bangs", gender: "female", categories: ["women", "medium", "bangs"], depth: .3, calib: [464, 576, 234, 148.2, 266],
        faceShapes: ["oblong", "square", "round"], desc: "บ๊อบระดับคางกับหน้าม้าตรง ตัดความยาวใบหน้า" }),
    style({ id: "lob-curtain", name: "Lob + Curtain Bangs", gender: "female", categories: ["women", "medium", "bangs"], depth: .3, calib: [536, 712, 271, 159.5, 256],
        faceShapes: ["round", "square", "heart"], desc: "ผมยาวประบ่ากับหน้าม้าแสกกลาง กรอบหน้าดูนุ่ม" }),
    style({ id: "shaggy-bob", name: "Shaggy Bob", gender: "female", categories: ["women", "medium", "bangs"], depth: .3, calib: [554, 555, 275, 123.5, 258],
        faceShapes: ["oval", "square", "round"], desc: "บ๊อบซอยเป็นชั้นกับหน้าม้าบางเบา ลุคสบาย ๆ" }),
    style({ id: "wolf-cut", name: "Wolf Cut", gender: "female", categories: ["women", "medium", "bangs"], depth: .3, calib: [503, 800, 246.5, 200.3, 258],
        faceShapes: ["oval", "square", "heart"], desc: "ไล่เลเยอร์ฟูด้านบน ปลายซอยแตก ลุคเท่สบาย ๆ" }),
    style({ id: "pixie-cut", name: "Pixie Cut", gender: "female", categories: ["women", "short", "bangs"], calib: [406, 397, 208, 175.4, 265],
        faceShapes: ["oval", "heart"], desc: "ผมสั้นพิกซี่ หน้าม้าปัดข้าง โชว์โครงหน้าและลำคอ" }),
    style({ id: "long-sleek-straight", name: "Long Sleek", gender: "female", categories: ["women",  "long"], depth: .3, calib: [520,  890,  259.8,  70.7,  169.0],
        faceShapes: ["round",  "oval"], desc: "ผมยาวตรงเงา แสกกลาง แนบข้างแก้ม ช่วยให้หน้าดูเรียว" }),
    style({ id: "high-volume-ponytail", name: "High Ponytail", gender: "female", categories: ["women",  "long"], depth: .3, calib: [520,  990,  264.4,  321.7,  306.9],
        faceShapes: ["round",  "oval"], desc: "หางม้าสูงพองด้านบน เปิดหน้า เพิ่มความยาวใบหน้า" }),
    style({ id: "curly-bob", name: "Curly Bob", gender: "female", categories: ["women",  "medium"], depth: .3, calib: [520,  543,  241.1,  113.7,  181.5],
        faceShapes: ["square",  "oval"], desc: "บ๊อบลอนฟู แสกข้าง ลอนนุ่มลดความเหลี่ยมของกราม" }),
    style({ id: "side-swept-waves", name: "Side-swept Waves", gender: "female", categories: ["women",  "long"], depth: .3, calib: [520,  952,  177.7,  115.5,  194.0],
        faceShapes: ["square",  "oval"], desc: "ผมยาวลอนใหญ่ปัดข้าง แสกลึก ลดความแข็งของโครงหน้า" }),
    style({ id: "jellyfish-cut", name: "Jellyfish Cut", gender: "female", categories: ["women",  "long",  "bangs"], depth: .3, calib: [520,  1190,  258.1,  127.5,  321.3],
        faceShapes: ["oblong",  "oval"], desc: "ชั้นบนบ๊อบสั้นกับผมยาวด้านล่าง หน้าม้าตรง ตัดความยาวหน้า" }),
    style({ id: "wavy-shoulder-bangs", name: "Wavy + Wispy Bangs", gender: "female", categories: ["women",  "medium",  "bangs"], depth: .3, calib: [520,  653,  261.7,  76.1,  226.7],
        faceShapes: ["oblong",  "oval"], desc: "ผมประบ่าลอนพองข้าง หน้าม้าซีทรู เพิ่มความกว้าง" }),
    style({ id: "butterfly-cut", name: "Butterfly Cut", gender: "female", categories: ["women",  "long",  "bangs"], depth: .3, calib: [520,  721,  260.7,  179.3,  196.9],
        faceShapes: ["heart",  "oval"], desc: "เลเยอร์กรอบหน้าจากโหนกแก้ม หน้าม้าม่าน พองช่วงล่าง" }),
    style({ id: "chin-bob-flipped", name: "Flipped Bob", gender: "female", categories: ["women",  "medium"], depth: .3, calib: [520,  523,  286.8,  95.9,  172.6],
        faceShapes: ["heart",  "oval"], desc: "บ๊อบระดับคางปลายงอนออก เพิ่มวอลลุ่มช่วงกราม" }),
    style({ id: "long-side-bangs", name: "Long + Side Bangs", gender: "female", categories: ["women",  "long",  "bangs"], depth: .3, calib: [520,  939,  267.4,  109.9,  266.9],
        faceShapes: ["heart",  "oval"], desc: "ผมยาวตรงกับหน้าม้าปัดข้าง ลดความกว้างหน้าผาก" }),
    style({ id: "blunt-bob", name: "Blunt Bob", gender: "female", categories: ["women",  "medium"], depth: .3, calib: [520,  768,  259.4,  104.6,  212.5],
        faceShapes: ["oval"], desc: "บ๊อบตัดตรงระดับคาง แสกกลาง เงาเรียบ" }),
    style({ id: "long-beach-waves", name: "Beach Waves", gender: "female", categories: ["women",  "long"], depth: .3, calib: [520,  808,  262.9,  87.9,  146.0],
        faceShapes: ["oval"], desc: "ผมยาวลอนสบาย ๆ แสกกลาง ดูเป็นธรรมชาติ" }),
]);

export function getHairStyle(id) {
    return HAIR_STYLES.find((s) => s.id === id) || HAIR_STYLES[0];
}

export function stylesForFaceShape(shape) {
    return shape && shape !== "all" ? HAIR_STYLES.filter((s) => s.faceShapes.includes(shape)) : [...HAIR_STYLES];
}

/**
 * Best styles for a face shape, best first: the order of a style's `faceShapes`
 * says how strongly it suits each shape (first = primary recommendation).
 * `gender` ("male"/"female") keeps to that gender's styles when any match.
 */
export function recommendHairStyles({ shape, gender = null, limit = 4 } = {}) {
    if (!shape || shape === "all") return [];
    const matches = HAIR_STYLES.filter((s) => s.faceShapes.includes(shape));
    const byGender = gender ? matches.filter((s) => s.gender === gender) : matches;
    const pool = byGender.length ? byGender : matches;
    return pool
        .map((s, order) => ({ s, rank: s.faceShapes.indexOf(shape), order }))
        .sort((a, b) => a.rank - b.rank || a.order - b.order)
        .slice(0, limit)
        .map(({ s }) => s);
}

/** Category chip that matches a gender preference ("male" -> "men"). */
export const genderCategory = (gender) => (gender === "male" ? "men" : gender === "female" ? "women" : "all");

/** Styles matching both the face-shape filter and the category chip ("all" = no filter). */
export function filterHairStyles({ shape = "all", category = "all" } = {}) {
    return stylesForFaceShape(shape).filter((s) => category === "all" || s.categories.includes(category));
}

const imageCache = new Map();

/** Loads (and caches) a style's image. Resolves to an HTMLImageElement ready for drawImage. */
export function loadHairImage(style) {
    if (!imageCache.has(style.id)) {
        const promise = new Promise((resolve, reject) => {
            const img = new Image();
            img.decoding = "async";
            img.onload = () => (img.decode ? img.decode().catch(() => {}) : Promise.resolve()).then(() => resolve(img));
            img.onerror = () => { imageCache.delete(style.id); reject(new Error(`โหลดภาพทรงผม ${style.name} ไม่สำเร็จ`)); };
            img.src = style.src;
        });
        imageCache.set(style.id, promise);
    }
    return imageCache.get(style.id);
}

/** Warms the cache for the given styles in the background so switching is instant. */
export function preloadHairImages(styles) {
    styles.forEach((s) => loadHairImage(s).catch(() => {}));
}
