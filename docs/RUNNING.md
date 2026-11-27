# Running DeepShield on two laptops (Windows)

## Using LiveKit Cloud

LiveKit carries the call's audio and video. The quickest setup uses a hosted **LiveKit Cloud** project instead of running a LiveKit server on laptop A. Verification is the same in both setups; only where the media goes changes.

**1. Get the project's keys.** In the LiveKit Cloud console (<https://cloud.livekit.io>), open your project → *Settings* → *Keys* → create a key. Note three values: the project URL `wss://<project>.livekit.cloud`, the API key and the API secret. The secret is shown once.

**2. Put them in `backend\.env`** (create it from `backend\.env.example` if needed, as in section 4 below):

```
LIVEKIT_URL=wss://<project>.livekit.cloud
LIVEKIT_API_KEY=<API key from the console>
LIVEKIT_API_SECRET=<API secret from the console>
# Delete the LIVEKIT_API_URL line (or leave it empty). For a *.livekit.cloud
# URL the backend uses https://<project>.livekit.cloud on its own, to remove
# a member from the call when their verification goes red.
ALLOWED_ORIGINS=https://<LAN-IP>:5173,https://localhost:5173
```

The backend recognises a `*.livekit.cloud` URL as Cloud mode. It requires `wss://`. Restart the backend after editing `.env`. The browser gets the project URL and a short-lived room token from the backend; the API secret never leaves the backend.

**3. Keep the keys out of git.** `backend\.env` is gitignored (`.gitignore` ignores every `.env`; only `.env.example` is tracked), and `backend/tests/test_config.py` checks that. Confirm before committing:

```powershell
git check-ignore -v backend\.env      # must print the .gitignore rule
git status --short                     # backend\.env must not be listed
```

Never paste the secret into `.env.example`, `livekit\livekit.yaml.example`, docs or chat.

**4. What changes compared with the local setup below:**

| | Local LiveKit server (sections 3 and 6) | LiveKit Cloud |
|---|---|---|
| LiveKit server on A (section 3) | Required | **Skip section 3** |
| HTTPS / certificates (sections 1 and 2) | Frontend, backend, and LiveKit signalling through the frontend | **Only the frontend and the backend.** The browser reaches LiveKit Cloud directly on its public, already-trusted certificate |
| Firewall on A (section 6) | 5173, plus LiveKit TCP 7881 and UDP 50000-50100 | **Only 5173.** No LiveKit ports need opening: both browsers connect *out* to LiveKit Cloud |
| Internet access | Not needed (LAN only) | Needed on both laptops |
| `LIVEKIT_API_URL` | `http://127.0.0.1:7880` (optional) | Unset (derived) |

Everything else (sections 0, 1, 2, 4, 5, 7, 8) is unchanged. Section 6 needs only its first rule:

```powershell
New-NetFirewallRule -DisplayName "DeepShield frontend 5173" -Direction Inbound -Protocol TCP -LocalPort 5173 -Action Allow -Profile Private
```

If the call page says "Video could not connect" in Cloud mode, check that the URL, key and secret are from the same project and that the laptop can reach `https://<project>.livekit.cloud`.

---

## Using a local LiveKit server

One laptop (**A**, the host) runs everything: LiveKit, the backend and the frontend. The second laptop (**B**) only needs a browser. Both open the same address, `https://<A's LAN IP>:5173`.

Both laptops must be on the same network (same Wi-Fi or router). Use Chrome or Edge on both.

All commands are PowerShell, run from the repository root (`deepshield\`) unless a step says otherwise. Lines in `<angle brackets>` are values you fill in.

```
 Laptop B (browser only)                 Laptop A (host)
 ───────────────────────                 ─────────────────────────────────────────────
 https://<LAN-IP>:5173  ──────────────▶  Vite dev server  :5173  (HTTPS, mkcert cert)
                                           ├─ /auth /enroll /call ─▶ backend :8000 (HTTPS)
                                           └─ /livekit (wss) ───────▶ LiveKit  :7880 (signal)
 WebRTC media (audio/video) ──────────▶  LiveKit RTC ports  TCP 7881, UDP 50000-50100
```

---

## 0. Find laptop A's LAN IP

On **A**:

```powershell
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.PrefixOrigin -in 'Dhcp','Manual' -and $_.IPAddress -notlike '169.*' } | Select-Object InterfaceAlias, IPAddress
```

Pick the address of the Wi-Fi or Ethernet adapter (for example `192.168.1.20`), not a `vEthernet` / WSL / VPN one. It is `<LAN-IP>` below. If the router hands out a different address later, redo steps 1, 3 and 4 with the new one.

---

## 1. Certificates (once, on A)

Browsers only allow camera access on `https://` (or `localhost`), so laptop B needs a certificate it trusts.

```powershell
winget install FiloSottile.mkcert
# open a NEW PowerShell window so mkcert is on PATH, then from the repo root:
mkcert -install
New-Item -ItemType Directory -Force certs
mkcert -cert-file certs\deepshield.pem -key-file certs\deepshield-key.pem localhost 127.0.0.1 <LAN-IP>
```

`certs\` is gitignored. The frontend picks these two files up automatically, and the backend is started with them in step 4.

---

## 2. Trust the certificate on laptop B (once)

On **A**, find the mkcert root certificate:

```powershell
mkcert -CAROOT
```

Copy the `rootCA.pem` file from that folder to **B** (USB stick or a shared folder). **Copy only `rootCA.pem`, never `rootCA-key.pem`.**

On **B**, in PowerShell, from the folder where you put it:

```powershell
Import-Certificate -FilePath .\rootCA.pem -CertStoreLocation Cert:\CurrentUser\Root
```

Accept the Windows security prompt, then fully close and reopen Chrome or Edge. Firefox has its own certificate store, so use Chrome or Edge.

When you no longer need it, remove it from B: run `certmgr.msc`, open *Trusted Root Certification Authorities → Certificates*, and delete the `mkcert …` entry.

---

## 3. LiveKit server (on A)

LiveKit carries the audio and video. Verification runs without it: if LiveKit is down, the call page falls back to verifying from the camera alone, with no video between the laptops.

The deepshield-updates branch had no LiveKit setup in the repository (only `ws://127.0.0.1:7880` in a test), so these steps follow LiveKit's own documentation.

1. Download `livekit_1.13.11_windows_amd64.zip` from <https://github.com/livekit/livekit/releases/tag/v1.13.11> and extract it to `C:\livekit\`. It contains `livekit-server.exe`.
2. Create a secret:
   ```powershell
   backend\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
3. Create the config from the template:
   ```powershell
   Copy-Item livekit\livekit.yaml.example livekit\livekit.yaml
   notepad livekit\livekit.yaml
   ```
   Set `node_ip:` to `<LAN-IP>`, and replace `<random secret>` (after `deepshield:`) with the secret from step 2. `livekit\livekit.yaml` is gitignored.
4. Start it (leave this window open):
   ```powershell
   C:\livekit\livekit-server.exe --config livekit\livekit.yaml
   ```

The signal port (7880) does not need TLS. Browsers reach it as `wss://<LAN-IP>:5173/livekit` through the frontend's HTTPS server.

---

## 4. Backend (on A)

First time only:

```powershell
cd backend
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

In `backend\.env`, set:

```
LIVEKIT_URL=wss://<LAN-IP>:5173/livekit
LIVEKIT_API_KEY=deepshield
LIVEKIT_API_SECRET=<the same secret as in livekit\livekit.yaml>
ALLOWED_ORIGINS=https://<LAN-IP>:5173,https://localhost:5173
```

Leave `DEBUG_METRICS=0` and `LIVENESS_TEST_MODE=false`.

Start it (leave this window open; it is HTTPS, using the same certificate):

```powershell
cd backend
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --ssl-keyfile ..\certs\deepshield-key.pem --ssl-certfile ..\certs\deepshield.pem
```

The backend listens on 127.0.0.1 only: B never talks to it directly, everything goes through the frontend server. If MongoDB is not running, the backend logs `user store backend=in-memory` and **all enrollments are lost when it restarts**. Either install MongoDB Community Server, or enroll both people again after each restart.

---

## 5. Frontend (on A)

```powershell
cd frontend
npm ci
npm run dev
```

It prints `Local: https://localhost:5173/` and `Network: https://<LAN-IP>:5173/`. If it prints `http://` instead, the files from step 1 are missing.

---

## 6. Windows Firewall (once, on A, in an **Administrator** PowerShell)

```powershell
New-NetFirewallRule -DisplayName "DeepShield frontend 5173"  -Direction Inbound -Protocol TCP -LocalPort 5173        -Action Allow -Profile Private
New-NetFirewallRule -DisplayName "DeepShield LiveKit TCP 7881" -Direction Inbound -Protocol TCP -LocalPort 7881      -Action Allow -Profile Private
New-NetFirewallRule -DisplayName "DeepShield LiveKit UDP"    -Direction Inbound -Protocol UDP -LocalPort 50000-50100 -Action Allow -Profile Private
```

These rules apply only when the Wi-Fi is set to **Private**. Check under *Settings → Network & internet → Wi-Fi → (your network) → Network profile type*. Ports 8000 and 7880 do **not** need to be opened: only A's own frontend server uses them.

To remove the rules later:

```powershell
Get-NetFirewallRule -DisplayName "DeepShield*" | Remove-NetFirewallRule
```

---

## 7. Use it

| | Laptop A | Laptop B |
|---|---|---|
| Open | `https://<LAN-IP>:5173` (or `https://localhost:5173`) | `https://<LAN-IP>:5173` |
| Log in | Phone number + name; the OTP is printed in A's backend window as `[DEV ONLY] OTP: ...` | Same; the OTP still appears in **A's** backend window |
| Enroll (once per person) | Tick the consent box, follow the dot, do the 3 prompts | Same |
| Call | *Join call* → join check (below) → create a room → read out the 6-character code | *Join call* → join check → enter the code |

**The join check** has three parts, run one after another:

1. **Gaze:** follow the dot with your eyes (3 dots). The page does not show whether each dot passed.
2. **Face match:** hold still for a moment while frames are matched to your enrolled face.
3. **Hand check:** one random occlusion prompt, for example "Cover your LEFT eye with your hand." Press **Start** within the 20-second countdown, then for 8 seconds face the camera, do it, and take your hand away again.

If any part fails, the page only says **"Couldn't verify, try again"**. It never says which part. With the default `OCCLUSION_FAILURE_ACTION = "yellow_flag"`, a failed hand check still lets you in: your badge starts yellow and the other person sees **Re-check failed** on your tile. After 3 join attempts within 10 minutes, the page says "Too many attempts" and joining is blocked for 10 minutes. A join that passes all three parts resets the count.

Each video tile shows a badge for that person: green **Verified**, yellow **Being checked**, red **Failed**, grey **Unverified**. **Re-check** on the other person's tile asks the server to challenge them now, with a hand-check prompt whenever occlusion prompts are on. You only see their badge change.

---

## 8. Hand test (two laptops)

Run these after any change to verification. A = the person on laptop A, B = on laptop B. Watch A's backend window: refusal reasons are logged there as `Join refused for member <id>: <reason>` (the browser never shows them). To log evaluation data at the same time, set `CALIBRATION_LOG=1` and `CALIBRATION_TRIAL=<label>` in `backend\.env` and restart the backend before each labelled run (`docs/calibration-log.md`).

| # | Who / what | Do | Expect |
|---|---|---|---|
| 1 | A, genuine | *Join call*; follow the dots; hold still; do the hand prompt properly | Join screen ("Create room"). In the room A's badge is green |
| 2 | B, genuine | Same, then enter A's code | Both tiles green on both laptops |
| 3 | B, hand check skipped | Leave the call; join again, but do **not** press Start and let the countdown run out | B still gets in (default `yellow_flag`). B's own badge is yellow. On A, B's tile is yellow with **Re-check failed**. B's page shows no reason |
| 4 | A presses Re-check on B | Click **Re-check** on B's tile | B gets a **hand check** (an occlusion prompt, a different one from B's join prompt). B does it properly: both laptops show B green, flag gone |
| 5 | Wrong action | A re-checks B again (after 30 s); B does a different action (for example covers the mouth instead of the eye) | B stays yellow with **Re-check failed** (default). Nothing tells B why |
| 6 | Someone else (impostor) | Log in on B as A's phone number (A's OTP), and let person B do A's join check | "Couldn't verify, try again". A's backend logs `face_mismatch`, or `occlusion:face_mismatch` / `occlusion:no_face` under `"red"` |
| 7 | Attempt limit | Fail the join 3 times in a row (for example look away during the face match) | 4th attempt: "Too many attempts. Try again in 10 minutes." without starting the gaze check again. Clear it by restarting the backend |
| 8 | `"red"` mode | Set `OCCLUSION_FAILURE_ACTION = OCCLUSION_FAILURE_RED` in `backend\escalation.py`, restart, repeat step 3 | B is **not** let in: "Couldn't verify, try again". Set it back afterwards |
| 9 | Frame watchdog | In a call, switch B's tab to another tab for about 6 s, then back | Within ~4-5 s A sees B turn yellow. When B returns, a hand-check card is waiting; doing it returns B to green. **Note:** this counts as a yellow episode (3 in 5 minutes go red) |
| 10 | Close reasons | Leave B's call page open; restart the backend (all call tokens are lost) | B's page shows **Session expired** (close code 4401 with reason `session_expired`), not an endless "reconnecting" |
| 11 | Red | With `DEBUG_METRICS=1` in `backend\.env` (development only), tick *Send debug_score* in B's **Dev** panel and drag the slider below 0.6 | B's page shows **Verification failed** (4403 `verification_failed`); B is removed from the video |

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| B shows "Your connection isn't private" | Step 2 not done, or the browser was not restarted afterwards, or the certificate was made without `<LAN-IP>` (redo step 1) |
| Camera blocked on B | The page is not on `https://`, or the certificate is not trusted |
| "Video isn't configured on this server" | `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` missing in `backend\.env`, or still placeholders; restart the backend after editing |
| "Video could not connect" | LiveKit not running (step 3), or the key/secret in `.env` and `livekit.yaml` differ |
| Both connect but no remote video/audio | Media ports blocked: firewall rules (step 6), network not *Private*, or `node_ip` is not A's current LAN IP |
| Page loads but login fails | Backend not running, or started without the `--ssl-*` options while the certificates exist |

## Tests

```powershell
cd backend;  .venv\Scripts\python.exe -m pytest -q
cd frontend; npm test; npm run lint; npm run build
```

Run `npm test` from PowerShell or cmd. From Git Bash (`/d/...` paths) vitest can load the same test module twice and fail with "failed to find the current suite".
