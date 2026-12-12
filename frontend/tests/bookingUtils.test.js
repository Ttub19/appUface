import test from"node:test";import assert from"node:assert/strict";import{escapeHtml,mapUrls,parseTags,statusMeta}from"../js/bookingUtils.js";
test("escape",()=>assert.equal(escapeHtml("<b>'x'</b>"),"&lt;b&gt;&#39;x&#39;&lt;/b&gt;"));test("tags",()=>assert.deepEqual(parseTags("รองทรง, ทำสี,รองทรง"),["รองทรง","ทำสี"]));test("maps",()=>{assert.match(mapUrls(13.75,100.5).embed,/google\.com/);assert.equal(mapUrls(100,1),null)});test("status",()=>assert.equal(statusMeta("pending").label,"รอยืนยัน"));

import{parseMapLink,inThailand,experienceSelect}from"../js/bookingUtils.js";
test("map links",()=>{
  assert.deepEqual(parseMapLink("https://www.google.com/maps/place/X/@13.7563,100.5018,17z/data=!3d13.7564!4d100.5019"),{latitude:13.7564,longitude:100.5019});
  assert.deepEqual(parseMapLink("https://www.google.com/maps/@15.2287,104.8564,15z"),{latitude:15.2287,longitude:104.8564});
  assert.deepEqual(parseMapLink("https://maps.google.com/?q=15.24,104.84"),{latitude:15.24,longitude:104.84});
  assert.deepEqual(parseMapLink("15.24, 104.84"),{latitude:15.24,longitude:104.84});
  assert.equal(parseMapLink("https://maps.app.goo.gl/abc123"),null);
  assert.equal(inThailand(15.24,104.84),true);assert.equal(inThailand(3,-3),false);
  assert.match(experienceSelect("x"),/เลือกช่วงประสบการณ์/);
});

test("safeImageSrc keeps inline image data URLs and drops anything that could break out of src", async () => {
    const { safeImageSrc } = await import("../js/bookingUtils.js");
    assert.equal(safeImageSrc("data:image/jpeg;base64,/9j/AA=="), "data:image/jpeg;base64,/9j/AA==");
    assert.equal(safeImageSrc('x" onerror="alert(1)'), "");
    assert.equal(safeImageSrc("javascript:alert(1)"), "");
    assert.equal(safeImageSrc(null), "");
});

import { dayIndex, isOpenOn, todayHoursLine, addDays, shortThaiDate } from "../js/bookingUtils.js";
const WEEK = [0, 1, 2, 3, 4, 5, 6].map((d) => ({ day_of_week: d, is_closed: d === 6, open_time: "09:00:00", close_time: "18:00:00" }));
test("day index is Monday-based on calendar dates", () => {
    assert.equal(dayIndex("2026-12-14"), 0);   // Monday
    assert.equal(dayIndex("2026-12-13"), 6);   // Sunday
});
test("today's hours line", () => {
    assert.equal(todayHoursLine(WEEK, "2026-12-14"), "วันนี้เปิด 09:00–18:00");
    assert.equal(todayHoursLine(WEEK, "2026-12-13"), "วันนี้ปิด · เปิดอีกที พรุ่งนี้ 09:00");
    const onlyWed = WEEK.map((h) => ({ ...h, is_closed: h.day_of_week !== 2 }));
    assert.equal(todayHoursLine(onlyWed, "2026-12-14"), "วันนี้ปิด · เปิดอีกที พ. 09:00");
    assert.equal(todayHoursLine(WEEK.map((h) => ({ ...h, is_closed: true })), "2026-12-14"), "ร้านปิดทุกวัน");
    assert.equal(todayHoursLine([], "2026-12-14"), "");
});
test("open days, date arithmetic and short dates", () => {
    assert.equal(isOpenOn(WEEK, "2026-12-13"), false);
    assert.equal(isOpenOn(WEEK, "2026-12-14"), true);
    assert.equal(isOpenOn([], "2026-12-13"), true);
    assert.equal(addDays("2026-12-31", 1), "2027-01-01");
    assert.match(shortThaiDate("2026-12-18"), /^ศ\. 18 ธ\.ค\.$/);
});
