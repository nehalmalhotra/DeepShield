import { useState } from "react";

import GazeChallenge from "../components/GazeChallenge";

/*
 * Development-only gaze calibration run (/dev/gaze-calibration).
 *
 * 32 dots, 8 each straight up, down, left and right, in a shuffled order
 * chosen by the server. Each starts with the usual 500 ms centre fixation dot
 * and is logged like a normal attempt, tagged calibration=true. Analyse with:
 *   python scripts/analyze_gaze_vertical.py --calibration-only
 *
 * The server offers it only with APP_ENV=development and
 * GAZE_VERTICAL_MODE=shadow; the route exists only in development builds.
 */
const UNAVAILABLE =
  "Calibration is available only when the backend runs with APP_ENV=development "
  + "and GAZE_VERTICAL_MODE=shadow, and you are logged in.";

export default function GazeCalibrationPage() {
  const [state, setState] = useState("intro"); // intro | running | done | unavailable
  const [run, setRun] = useState(0);
  const [error, setError] = useState("");

  const start = () => {
    setError("");
    setRun(n => n + 1);
    setState("running");
  };

  return (
    <main style={{ maxWidth: 760, margin: "0 auto", padding: "24px 16px" }}>
      <h1 style={{ fontSize: 22, marginBottom: 8 }}>Gaze calibration (development)</h1>
      <p style={{ marginBottom: 16, lineHeight: 1.5 }}>
        32 dots: 8 each straight up, down, left and right, shuffled. Each one
        starts on the centre dot for half a second. Keep your head still and
        follow each dot with your eyes only. Press Ready once; the rest run by
        themselves (about two minutes).
      </p>

      {state === "intro" && (
        <button type="button" onClick={start}>Start calibration</button>
      )}

      {state === "running" && (
        <GazeChallenge
          key={run}
          calibration
          dotCount={32}
          onPass={() => setState("done")}
          onFail={(reason) => {
            if (reason === "no_session") {
              setState("unavailable");
            } else {
              setError(`Stopped: ${reason}`);
              setState("intro");
            }
          }}
        />
      )}

      {state === "done" && (
        <>
          <p style={{ marginBottom: 12 }}>
            Done: all 32 dots were logged with calibration=true. Run{" "}
            <code>python scripts/analyze_gaze_vertical.py --calibration-only</code>{" "}
            in backend/.
          </p>
          <button type="button" onClick={start}>Run again</button>
        </>
      )}

      {state === "unavailable" && <p role="alert">{UNAVAILABLE}</p>}
      {error && <p role="alert">{error}</p>}
    </main>
  );
}
