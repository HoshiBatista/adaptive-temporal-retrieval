import { expect, it } from "vitest";
import { cn, fmt, METHOD_INFO } from "./utils";

it("merges conflicting utility classes", () => {
  expect(cn("p-2", false, "p-4")).toBe("p-4");
});
it("formats measured scores and signed changes", () => {
  expect(fmt.score(0.347795)).toBe("0,3478");
  expect(fmt.delta(0.01881)).toBe("+0,0188");
  expect(fmt.delta(-0.02)).toBe("-0,0200");
  expect(fmt.ms(313)).toBe("313,0");
});
it("distinguishes global fusion from pure full CE", () => {
  expect(METHOD_INFO.global_fused.label).not.toBe(METHOD_INFO.full_ce.label);
});
