// @vitest-environment jsdom
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import TestModeBanner from "./TestModeBanner";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function renderWithConfig(response) {
  const fetchMock = vi.fn(() => response);
  vi.stubGlobal("fetch", fetchMock);
  render(<TestModeBanner />);
  await act(async () => { await Promise.resolve(); await Promise.resolve(); });
  return fetchMock;
}

describe("TestModeBanner", () => {
  it("shows a TEST MODE banner when the backend reports liveness test mode", async () => {
    const fetchMock = await renderWithConfig(
      Promise.resolve({ ok: true, json: () => Promise.resolve({ liveness_test_mode: true }) }),
    );
    expect(fetchMock).toHaveBeenCalledWith("/config");
    expect(screen.getByTestId("test-mode-banner").textContent).toMatch(/^TEST MODE/);
  });

  it("shows a DEMO MODE warning when face-match test mode is enabled", async () => {
    await renderWithConfig(
      Promise.resolve({ ok: true, json: () => Promise.resolve({ face_match_test_mode: true }) }),
    );
    const banner = screen.getByTestId("test-mode-banner").textContent;
    expect(banner).toMatch(/^DEMO MODE/);
    expect(banner).toMatch(/face-match cutoff is relaxed/);
    expect(banner).toMatch(/Verification results are not valid/);
  });

  it("shows nothing when test mode is off", async () => {
    await renderWithConfig(
      Promise.resolve({ ok: true, json: () => Promise.resolve({ liveness_test_mode: false }) }),
    );
    expect(screen.queryByTestId("test-mode-banner")).toBeNull();
  });

  it("shows nothing when /config is unreachable", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    await renderWithConfig(Promise.reject(new Error("offline")));
    expect(screen.queryByTestId("test-mode-banner")).toBeNull();
  });
});
