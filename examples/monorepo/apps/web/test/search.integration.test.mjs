import test from "node:test";
import assert from "node:assert/strict";
import { search } from "../src/search.mjs";

test("search ignores case", () => assert.deepEqual(search([{ name: "Lamp" }, { name: "Desk" }], "lAm"), [{ name: "Lamp" }]));
