import { describe, expect, it } from "vitest";
import { MSG_EXPIRED, MSG_REVOKED, closeOutcome } from "./closeReason";

describe("closeOutcome", () => {
  it("maps 4401 / session_expired to the expired message", () => {
    expect(closeOutcome(4401, "session_expired")).toEqual({
      kind: "expired", title: "Session expired", message: MSG_EXPIRED,
    });
  });

  it("maps 4403 / verification_failed to the failed message", () => {
    expect(closeOutcome(4403, "verification_failed")).toEqual({
      kind: "revoked", title: "Verification failed", message: MSG_REVOKED,
    });
  });

  it("recognises the reason alone, e.g. if a proxy rewrote the code", () => {
    expect(closeOutcome(1000, "verification_failed").kind).toBe("revoked");
    expect(closeOutcome(1000, "session_expired").kind).toBe("expired");
  });

  it("treats anything else as a transport failure to retry", () => {
    expect(closeOutcome(1006, "")).toBeNull();
    expect(closeOutcome(1000, "page closed")).toBeNull();
    expect(closeOutcome(1008, "rate_limit_exceeded")).toBeNull();
  });
});
