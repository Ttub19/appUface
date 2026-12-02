import test from"node:test";import assert from"node:assert/strict";import{approvedBarber,canCreateShop,canManageShops}from"../js/barberAccess.js";
test("pending cannot manage",()=>assert.equal(canManageShops({role:"member",barber_verification_status:"pending"}),false));
test("approved barber manages",()=>{const u={role:"barber",barber_verification_status:"approved"};assert.equal(approvedBarber(u),true);assert.equal(canCreateShop(u),true)});
test("admin manages but does not create",()=>{const u={role:"admin",barber_verification_status:"none"};assert.equal(canManageShops(u),true);assert.equal(canCreateShop(u),false)});

import { isShopOnlyRole, screenAllowedFor } from "../js/barberAccess.js";
test("barber accounts only reach shop, profile and help screens", () => {
    const barber = { role: "barber", barber_verification_status: "approved" };
    assert.equal(isShopOnlyRole(barber), true);
    for (const id of ["screen-booking", "screen-profile", "screen-feedback"]) assert.equal(screenAllowedFor(barber, id), true);
    for (const id of ["screen-main", "screen-result", "screen-hairstyle", "screen-glasses", "screen-golden", "screen-guide", "screen-history", "screen-favorites", "screen-admin"])
        assert.equal(screenAllowedFor(barber, id), false, id);
    for (const u of [null, { role: "member" }, { role: "member", barber_verification_status: "pending" }, { role: "admin" }]) {
        assert.equal(isShopOnlyRole(u), false);
        assert.equal(screenAllowedFor(u, "screen-hairstyle"), true);
    }
});
