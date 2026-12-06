import { describe, expect, it } from "vitest";
import { ApiError, MAX_PHOTO_BYTES, photoProblem, sendProblem, toBase64 } from "./api";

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

describe("a message that could not be sent", () => {
  it("says the service's own words when over its limits, and fixed words otherwise", () => {
    const limit = "I'm answering a lot of messages right now. Please try again in a moment.";
    expect(sendProblem(new ApiError(429, limit))).toBe(limit);
    expect(sendProblem(new ApiError(409, "still working on the previous message"))).toBe(
      "Still working on your last message. Try again in a moment.",
    );
    expect(sendProblem(new ApiError(422, "a message needs 1 to 2000 characters"))).toBe("Couldn't send that. Try again.");
    expect(sendProblem(new TypeError("Failed to fetch"))).toBe("Couldn't send that. Try again.");
  });
});
