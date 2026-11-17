import { describe, expect, it } from "vitest";
import { MAX_PHOTO_BYTES, photoProblem, toBase64 } from "./api";

describe("photos", () => {
  it("takes a jpeg or png of at most 2 MB, and says why it takes nothing else", () => {
    expect(photoProblem({ type: "image/jpeg", size: 1000 })).toBeNull();
    expect(photoProblem({ type: "image/png", size: MAX_PHOTO_BYTES })).toBeNull();
    expect(photoProblem({ type: "image/heic", size: 1000 })).toBe("Only JPEG or PNG photos can be sent.");
    expect(photoProblem({ type: "application/pdf", size: 1000 })).toBe("Only JPEG or PNG photos can be sent.");
    expect(photoProblem({ type: "image/jpeg", size: MAX_PHOTO_BYTES + 1 })).toMatch(/too large/);
  });

  it("encodes a photo's bytes as base64, also past one chunk", () => {
    expect(toBase64(new Uint8Array([0xff, 0xd8, 0xff]))).toBe("/9j/");
    const big = new Uint8Array(0x8000 * 2 + 5).map((_, i) => i % 256);
    expect(atob(toBase64(big)).length).toBe(big.length);
    expect(atob(toBase64(big)).charCodeAt(0x8000 + 1)).toBe((0x8000 + 1) % 256);
  });
});
