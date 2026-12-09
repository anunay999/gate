import { readFileSync } from "node:fs";
import { add, round2 } from "../../../packages/math/index.mjs";

export const total = (prices) => round2(prices.reduce(add, 0));

// Read at run time: no import graph sees this file.
export const catalog = () => JSON.parse(readFileSync(new URL("../test/fixtures/catalog.json", import.meta.url), "utf8"));
