// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import SessionExpiryRedirect from "./SessionExpiryRedirect";
import LoginPage from "../pages/LoginPage";
import ProfilePage from "../pages/ProfilePage";
import VerificationPage from "../pages/VerificationPage";

vi.mock("./NavBar", () => ({ default: () => null }));
vi.mock("./GazeChallenge", () => ({ default: () => null }));

const unauthorized = () => Promise.resolve({
  ok: false,
  status: 401,
  json: async () => ({ detail: "token_expired" }),
});

function renderAt(path) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <SessionExpiryRedirect />
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/profile" element={<ProfilePage />} />
        <Route path="/verify" element={<VerificationPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("expired session", () => {
  let fetchMock;

  beforeEach(() => {
    localStorage.setItem("ds_name", "Example User");
    localStorage.setItem("ds_phone", "+911234567890");
    localStorage.setItem("ds_token", "expired-token");
    localStorage.setItem("ds_user", JSON.stringify({ phone: "+911234567890", name: "Example User" }));
    fetchMock = vi.fn(unauthorized);
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    cleanup();
    localStorage.clear();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  const expectLoggedOutOnLogin = async () => {
    expect((await screen.findByRole("alert")).textContent)
      .toBe("Session expired, please log in again");
    expect(screen.getByLabelText("Phone number")).toBeTruthy();
    expect(localStorage.getItem("ds_token")).toBeNull();
    expect(localStorage.getItem("ds_user")).toBeNull();
  };

  it("a 401 from /profile clears the token and lands on login without retrying", async () => {
    renderAt("/profile");

    await expectLoggedOutOnLogin();
    // Give any bounce (login -> profile -> fetch again) a chance to happen.
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe("/profile");
    expect(screen.getByRole("alert").textContent).toBe("Session expired, please log in again");
  });

  it("a 401 from /enroll/challenge (Redo verification) lands on login without retrying", async () => {
    renderAt("/verify");

    await expectLoggedOutOnLogin();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe("/enroll/challenge");
  });
});
