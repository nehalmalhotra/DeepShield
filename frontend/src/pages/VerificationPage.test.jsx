// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";

import VerificationPage from "./VerificationPage";

vi.mock("../components/NavBar", () => ({ default: () => null }));

const challenge = {
  session_id: "enrollment-session",
  prompt_count: 3,
  countdown_seconds: 3,
  skip_allowed: false,
  evidence_retention_seconds: 86400,
};

function jsonResponse(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => data,
  };
}

function renderPage(fetchMock) {
  localStorage.setItem("ds_token", "test-token");
  vi.stubGlobal("fetch", fetchMock);
  return render(
    <MemoryRouter>
      <VerificationPage />
    </MemoryRouter>,
  );
}

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("VerificationPage enrollment consent", () => {
  it("requests and shows the gaze challenge after consent succeeds", async () => {
    const fetchMock = vi.fn(async (url, options = {}) => {
      if (url === "/enroll/challenge") return jsonResponse(challenge);
      if (url === "/enroll/consent" && options.method === "POST") return jsonResponse({ ok: true });
      if (url.startsWith("/enroll/gaze-challenge?")) {
        return jsonResponse({ session_id: "gaze-session", dot_count: 3 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    const getUserMedia = vi.fn().mockRejectedValue(new Error("camera unavailable"));
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });
    vi.spyOn(console, "error").mockImplementation(() => {});

    renderPage(fetchMock);
    await screen.findByText("Consent for verification");
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    await screen.findByText("Follow the dot");
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringMatching(/^\/enroll\/gaze-challenge\?/),
        expect.objectContaining({ headers: expect.any(Object) }),
      );
    });
    const requestUrls = fetchMock.mock.calls.map(([url]) => url);
    const consentIndex = requestUrls.indexOf("/enroll/consent");
    const gazeChallengeIndex = requestUrls.findIndex(url => url.startsWith("/enroll/gaze-challenge?"));
    expect(consentIndex).toBeGreaterThan(-1);
    expect(gazeChallengeIndex).toBeGreaterThan(consentIndex);
    expect(screen.queryByText("Consent for verification")).toBeNull();
  });

  it("returns to consent with an error when the next step cannot load", async () => {
    const fetchMock = vi.fn(async (url, options = {}) => {
      if (url === "/enroll/challenge") return jsonResponse(challenge);
      if (url === "/enroll/consent" && options.method === "POST") return jsonResponse({ ok: true });
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ detail: "unavailable" }, 503);
      throw new Error(`Unexpected request: ${url}`);
    });
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn().mockRejectedValue(new Error("camera unavailable")) },
    });
    vi.spyOn(console, "error").mockImplementation(() => {});

    renderPage(fetchMock);
    await screen.findByText("Consent for verification");
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    expect((await screen.findByRole("alert")).textContent).toBe(
      "Could not start the gaze check. Please try again.",
    );
    expect(screen.getByRole("button", { name: "Continue" })).toBeTruthy();
  });
});
