import test from "node:test";
import assert from "node:assert/strict";
import { add, round2 } from "./index.mjs";

test("add", () => assert.equal(add(2, 3), 5));
test("round2", () => assert.equal(round2(1.005 + 0.004), 1.01));
