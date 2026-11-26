// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import ProfilePage from "./ProfilePage";

const profileResponse = {
  identity_verification: {
    status: "incomplete",
    checks_passed: 2,
    checks_required: 3,
  },
  gaze_verification: {
    status: "required_for_each_call",
    required_dots: 2,
  },
  behavioral_baseline: {
    status: "provisional",
    eligible_sessions: 1,
    required_sessions: 3,
  },
};

describe("ProfilePage", () => {
  beforeEach(() => {
    localStorage.setItem("ds_name", "Example User");
    localStorage.setItem("ds_phone", "1234567890");
    localStorage.setItem("ds_token", "profile-token");
    localStorage.setItem("ds_user", "Example User");
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => profileResponse,
    });
  });

  afterEach(() => {
    cleanup();
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it("uses persisted identity status instead of the latest navigation prompt results", async () => {
    render(
      <MemoryRouter initialEntries={[{
        pathname: "/profile",
        state: { prompts: [{ prompt: "blink_smile", ok: true }] },
      }]}>
        <Routes>
          <Route path="/profile" element={<ProfilePage />} />
          <Route path="/login" element={<div>Login required</div>} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByText("Identity verification incomplete")).toBeTruthy();
    expect(screen.getByText("2 / 3 identity checks passed")).toBeTruthy();
    expect(screen.getByText("Behavioral baseline: Provisional")).toBeTruthy();
    expect(screen.getByText(/1 \/ 3 eligible sessions/)).toBeTruthy();
    expect(screen.getByText("Latest enrollment attempt")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Join a call" }).disabled).toBe(true);
    await waitFor(() => {
      expect(globalThis.fetch).toHaveBeenCalledWith(
        "/profile",
        expect.objectContaining({
          headers: { Authorization: "Bearer profile-token" },
        }),
      );
    });
  });

  it("allows development-only partial call access without marking identity verified", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        ...profileResponse,
        identity_verification: {
          status: "incomplete",
          checks_passed: 2,
          checks_required: 3,
          call_eligible: true,
          call_checks_required: 1,
          development_partial_access: true,
        },
      }),
    });

    render(
      <MemoryRouter initialEntries={["/profile"]}>
        <Routes>
          <Route path="/profile" element={<ProfilePage />} />
          <Route path="/login" element={<div>Login required</div>} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByText("Identity verification incomplete")).toBeTruthy();
    expect(screen.getByText("2 / 3 identity checks passed")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain(
      "Development-only call access is enabled after 1 of 3 checks",
    );
    expect(screen.getByRole("button", { name: "Join a call" }).disabled).toBe(false);
  });
});
