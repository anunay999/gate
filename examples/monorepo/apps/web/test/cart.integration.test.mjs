import test from "node:test";
import assert from "node:assert/strict";
import { total, catalog } from "../src/cart.mjs";

test("cart total of the catalog", () => assert.equal(total(catalog().map((i) => i.price)), 140.49));
