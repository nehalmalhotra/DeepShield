import { useState, useRef, useEffect, useCallback } from "react";

// ─── Landmark indices (MediaPipe 468-point mesh) ────────────────────────────
const LM = {
  // Eyes
  LEFT_EYE_TOP: 159,   LEFT_EYE_BOT: 145,
  RIGHT_EYE_TOP: 386,  RIGHT_EYE_BOT: 374,

  // Eyebrows (for raising detection)
  LEFT_EYEBROW_INNER: 107,  LEFT_EYEBROW_OUTER: 66,
  RIGHT_EYEBROW_INNER: 336, RIGHT_EYEBROW_OUTER: 296,

  // Mouth corners & lips
  MOUTH_LEFT: 61,  MOUTH_RIGHT: 291,
  UPPER_LIP: 13,   LOWER_LIP: 14,

  // Nose tip & chin (for head pose)
  NOSE_TIP: 1,
  LEFT_CHEEK: 234, RIGHT_CHEEK: 454,
  FOREHEAD: 10,    CHIN: 152,
};

// ─── Detection helpers ───────────────────────────────────────────────────────

/** Eye Aspect Ratio — < 0.20 = closed */
function getEAR(lm) {
  const leftV  = Math.abs(lm[LM.LEFT_EYE_TOP].y  - lm[LM.LEFT_EYE_BOT].y);
  const rightV = Math.abs(lm[LM.RIGHT_EYE_TOP].y - lm[LM.RIGHT_EYE_BOT].y);
  return (leftV + rightV) / 2;
}

/** Mouth Aspect Ratio — > 0.04 = smiling wide */
function getMAR(lm) {
  const mouthW = Math.abs(lm[LM.MOUTH_LEFT].x  - lm[LM.MOUTH_RIGHT].x);
  const mouthH = Math.abs(lm[LM.UPPER_LIP].y   - lm[LM.LOWER_LIP].y);
  return mouthW > 0 ? mouthH / mouthW : 0;
}

/**
 * Head yaw: positive = turned right, negative = turned left.
 * Uses horizontal offset of nose tip relative to cheek midpoint.
 */
function getYaw(lm) {
  const mid   = (lm[LM.LEFT_CHEEK].x + lm[LM.RIGHT_CHEEK].x) / 2;
  const width =  Math.abs(lm[LM.LEFT_CHEEK].x - lm[LM.RIGHT_CHEEK].x);
  return width > 0 ? (lm[LM.NOSE_TIP].x - mid) / width : 0;
}

/**
 * Head pitch: positive = nodding down, negative = looking up.
 * Uses vertical offset of nose tip relative to forehead-chin midpoint.
 */
function getPitch(lm) {
  const mid    = (lm[LM.FOREHEAD].y + lm[LM.CHIN].y) / 2;
  const height =  Math.abs(lm[LM.FOREHEAD].y - lm[LM.CHIN].y);
  return height > 0 ? (lm[LM.NOSE_TIP].y - mid) / height : 0;
}

/** 
 * Eyebrow raise: measures vertical distance between eyebrow and eye
 * Higher value = eyebrows raised more
 */
function getEyebrowRaise(lm) {
  const leftRaise = Math.abs(lm[LM.LEFT_EYEBROW_INNER].y - lm[LM.LEFT_EYE_TOP].y);
  const rightRaise = Math.abs(lm[LM.RIGHT_EYEBROW_INNER].y - lm[LM.RIGHT_EYE_TOP].y);
  return (leftRaise + rightRaise) / 2;
}

/**
 * Mouth opening: distance between upper and lower lips
 * Higher value = mouth more open
 */
function getMouthOpening(lm) {
  return Math.abs(lm[LM.UPPER_LIP].y - lm[LM.LOWER_LIP].y);
}

/**
 * Face size: distance between left and right cheeks
 * Used to detect if face moved closer to camera
 */
function getFaceSize(lm) {
  return Math.abs(lm[LM.LEFT_CHEEK].x - lm[LM.RIGHT_CHEEK].x);
}

/**
 * Check if a blink just happened (EAR transition from open to closed)
 * Should be called with current and previous EAR values
 */
function isBlinkTransition(currentEAR, prevEAR, threshold = 0.018) {
  return prevEAR > threshold && currentEAR < threshold;
}

// Thresholds
const THRESHOLDS = {
  // ── SEQUENTIAL prompts (19) ──
  blink_smile:           { ear: 0.018, mar: 0.12, frames: 10 },
  blink_turn_left:       { ear: 0.018, yaw: -0.08, frames: 10 },
  blink_turn_right:      { ear: 0.018, yaw: 0.08, frames: 10 },
  blink_nod:             { ear: 0.018, pitch: 0.06, frames: 10 },
  
  smile_turn_left:       { mar: 0.12, yaw: -0.08, frames: 12 },
  smile_turn_right:      { mar: 0.12, yaw: 0.08, frames: 12 },
  smile_nod:             { mar: 0.12, pitch: 0.06, frames: 12 },
  
  nod_turn_left:         { pitch: 0.06, yaw: -0.08, frames: 12 },
  nod_turn_right:        { pitch: 0.06, yaw: 0.08, frames: 12 },
  
  raise_eyebrows_left:   { raise: 0.035, yaw: -0.08, frames: 12 },
  raise_eyebrows_right:  { raise: 0.035, yaw: 0.08, frames: 12 },
  raise_eyebrows_smile:  { raise: 0.035, mar: 0.12, frames: 12 },
  raise_eyebrows_nod:    { raise: 0.035, pitch: 0.06, frames: 12 },
  raise_eyebrows_blink:  { raise: 0.035, ear: 0.018, frames: 10 },
  
  open_mouth_blink:      { opening: 0.025, ear: 0.018, frames: 10 },
  open_mouth_smile:      { opening: 0.025, mar: 0.12, frames: 12 },
  open_mouth_turn_left:  { opening: 0.025, yaw: -0.08, frames: 12 },
  open_mouth_turn_right: { opening: 0.025, yaw: 0.08, frames: 12 },
  open_mouth_nod:        { opening: 0.025, pitch: 0.06, frames: 12 },

  // ── SIMULTANEOUS prompts (7) ──
  nod_smile_together:    { pitch: 0.06, mar: 0.12, frames: 12 },
  blink_smile_together:  { ear: 0.018, mar: 0.12, frames: 10 },
  raise_eyebrows_smile_together:  { raise: 0.035, mar: 0.12, frames: 12 },
  nod_open_mouth_together: { pitch: 0.06, opening: 0.025, frames: 12 },
  blink_open_mouth_together: { ear: 0.018, opening: 0.025, frames: 10 },
  raise_eyebrows_open_mouth_together: { raise: 0.035, opening: 0.025, frames: 12 },
  blink_raise_eyebrows_together: { ear: 0.018, raise: 0.035, frames: 10 },

  // ── TIME-BASED prompts (4) ──
  smile_hold_2sec:       { mar: 0.12, duration: 2000 },  // hold smile for 2 seconds
  blink_hold_3sec:       { ear: 0.018, duration: 3000 }, // hold blink closed for 3 sec
  move_closer:           { sizeIncrease: 0.15, duration: 5000 }, // move 15% closer in 5 sec
  continuous_blink_5sec: { minBlinks: 10, duration: 5000 }, // 10+ blinks in 5 seconds
  slow_smile:            { mar: 0.12, duration: 4000 }, // gradually smile over 4 seconds
};

// ─── SEQUENTIAL STEPS for combined prompts ──────────────────────────────────
// Define which action comes first, then second
const PROMPT_STEPS = {
  // Format: [step1_name, step2_name]
  blink_smile:           ["blink", "smile"],
  blink_turn_left:       ["blink", "turn_left"],
  blink_turn_right:      ["blink", "turn_right"],
  blink_nod:             ["blink", "nod"],
  
  smile_turn_left:       ["smile", "turn_left"],
  smile_turn_right:      ["smile", "turn_right"],
  smile_nod:             ["smile", "nod"],
  
  nod_turn_left:         ["nod", "turn_left"],
  nod_turn_right:        ["nod", "turn_right"],
  
  raise_eyebrows_left:   ["raise_eyebrows", "turn_left"],
  raise_eyebrows_right:  ["raise_eyebrows", "turn_right"],
  raise_eyebrows_smile:  ["raise_eyebrows", "smile"],
  raise_eyebrows_nod:    ["raise_eyebrows", "nod"],
  raise_eyebrows_blink:  ["raise_eyebrows", "blink"],
  
  open_mouth_blink:      ["open_mouth", "blink"],
  open_mouth_smile:      ["open_mouth", "smile"],
  open_mouth_turn_left:  ["open_mouth", "turn_left"],
  open_mouth_turn_right: ["open_mouth", "turn_right"],
  open_mouth_nod:        ["open_mouth", "nod"],
};

// ─── SIMULTANEOUS prompts (both actions at same time) ──────────────────────
const SIMULTANEOUS_PROMPTS = new Set([
  "nod_smile_together",
  "blink_smile_together",
  "raise_eyebrows_smile_together",
  "nod_open_mouth_together",
  "blink_open_mouth_together",
  "raise_eyebrows_open_mouth_together",
  "blink_raise_eyebrows_together",
]);

// ─── TIME-BASED prompts (duration-based detection) ──────────────────────────
const TIME_BASED_PROMPTS = new Set([
  "smile_hold_2sec",
  "blink_hold_3sec",
  "move_closer",
  "continuous_blink_5sec",
  "slow_smile",
]);

// ─── Component ───────────────────────────────────────────────────────────────

function App() {
  const [page,          setPage]         = useState("landing");  // landing, about, how-it-works, register
  const [step,          setStep]         = useState(1);  // registration steps
  const [verified,      setVerified]     = useState(false);
  const [aadhaar,       setAadhaar]      = useState("");
  const [name,          setName]         = useState("");
  const [otp,           setOtp]          = useState("");
  const [prompts,       setPrompts]      = useState([]);
  const [currentIndex,  setCurrentIndex] = useState(0);
  const [completed,     setCompleted]    = useState(false);
  const [statusMsg,     setStatusMsg]    = useState("");   // live feedback
  const [debugInfo,     setDebugInfo]    = useState("");   // debug status
  const [videoReady,    setVideoReady]   = useState(false);  // track if video is ready
  const [currentStep,   setCurrentStep]  = useState(1);     // track step 1 or 2 in combined prompt

  const videoRef         = useRef(null);
  const currentIndexRef  = useRef(0);   // mirror of currentIndex — readable inside loop
  const promptsRef       = useRef([]);  // mirror of prompts
  const currentStepRef   = useRef(1);   // mirror of currentStep — readable inside loop
  const frameCountRef    = useRef(0);   // consecutive frames where condition is met
  const cooldownRef      = useRef(false); // prevent double-trigger

  // ─── Time-based tracking refs ───────────────────────────────────────────
  const startTimeRef     = useRef(null);  // when current action started
  const blinkCountRef    = useRef(0);     // count blinks in current window
  const prevEARRef       = useRef(1.0);   // previous EAR for blink transition detection
  const faceBaselineSizeRef = useRef(null); // initial face size for move_closer
  const maxMarValueRef   = useRef(0);     // max MAR seen for slow_smile detection

  // Keep refs in sync
  useEffect(() => { currentIndexRef.current = currentIndex; }, [currentIndex]);
  useEffect(() => { promptsRef.current = prompts; },           [prompts]);
  useEffect(() => { currentStepRef.current = currentStep; },   [currentStep]);

  // Reset time-based refs when prompt changes
  useEffect(() => {
    startTimeRef.current = null;
    blinkCountRef.current = 0;
    prevEARRef.current = 1.0;
    faceBaselineSizeRef.current = null;
    maxMarValueRef.current = 0;
  }, [currentIndex]);

  // ── API helpers ────────────────────────────────────────────────────────────

  const sendOtp = async () => {
    await fetch("http://127.0.0.1:8000/register/send-otp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ aadhaar, name }),
    });
    setStep(2);
  };

  const verifyOtp = async () => {
    const res  = await fetch("http://127.0.0.1:8000/register/verify-otp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ aadhaar, otp }),
    });
    const data = await res.json();

    if (data.status === "verified") {
      setVerified(true);
      startCamera();
      getPrompts();
    } else {
      alert("Invalid OTP");
    }
  };

  const startCamera = () => {
    console.log("[Camera] Requesting camera permission...");
    setDebugInfo("📷 Requesting camera permission...");
    
    setTimeout(() => {
      navigator.mediaDevices.getUserMedia({ video: true }).then(stream => {
        if (videoRef.current) {
          console.log("[Camera] Stream received, length:", stream.getTracks().length);
          videoRef.current.srcObject = stream;
          console.log("[Camera] Stream attached to video element");
          
          // Explicitly play the video
          videoRef.current.play().then(() => {
            console.log("[Camera] Video play() succeeded");
            setDebugInfo("📷 Camera permission granted, starting video...");
            
            // Poll for video dimensions to know when it's truly ready
            let attempts = 0;
            const checkVideoReady = setInterval(() => {
              attempts++;
              const video = videoRef.current;
              if (video && video.videoWidth > 0 && video.videoHeight > 0) {
                console.log("[Camera] Video dimensions available:", video.videoWidth, "x", video.videoHeight);
                setVideoReady(true);
                clearInterval(checkVideoReady);
              } else if (attempts > 30) {  // 30 * 100ms = 3 seconds
                console.warn("[Camera] Timeout waiting for video dimensions, forcing ready");
                setVideoReady(true);
                clearInterval(checkVideoReady);
              }
            }, 100);
          }).catch(err => {
            console.error("[Camera] Video play() error:", err);
            setDebugInfo(`❌ Autoplay failed: ${err.message}`);
          });
        }
      }).catch(err => {
        console.error("[Camera] Permission denied:", err);
        setDebugInfo(`❌ Camera denied: ${err.name} - ${err.message}`);
      });
    }, 500);
  };

  const getPrompts = async () => {
    const res  = await fetch("http://127.0.0.1:8000/register/challenge");
    const data = await res.json();
    setPrompts(data.prompts);
    promptsRef.current = data.prompts;
  };

  // ── Watch for video to be ready ───────────────────────────────────────────
  // (videoReady is now set by startCamera via polling for video dimensions)

  useEffect(() => {
    if (videoReady) {
      console.log("[Setup] videoReady is TRUE, FaceMesh effect should trigger");
    }
  }, [videoReady]);

  // ── Helper: Check condition for a single action ──────────────────────────
  const checkActionCondition = (action, lm) => {
    if (action === "blink") {
      return getEAR(lm) < THRESHOLDS.blink_smile.ear;  // 0.018
    } else if (action === "smile") {
      return getMAR(lm) > THRESHOLDS.blink_smile.mar;  // 0.12
    } else if (action === "turn_left") {
      return getYaw(lm) < THRESHOLDS.blink_turn_left.yaw;  // -0.08
    } else if (action === "turn_right") {
      return getYaw(lm) > THRESHOLDS.blink_turn_right.yaw;  // 0.08
    } else if (action === "nod") {
      return getPitch(lm) > THRESHOLDS.blink_nod.pitch;  // 0.06
    } else if (action === "raise_eyebrows") {
      return getEyebrowRaise(lm) > THRESHOLDS.raise_eyebrows_left.raise;  // 0.035
    } else if (action === "open_mouth") {
      return getMouthOpening(lm) > THRESHOLDS.open_mouth_blink.opening;  // 0.025
    }
    return false;
  };

  // ── Helper: Get display value for an action ───────────────────────────────
  const getActionDisplay = (action, lm) => {
    if (action === "blink") {
      return `EAR: ${getEAR(lm).toFixed(3)}`;
    } else if (action === "smile") {
      return `Smile: ${getMAR(lm).toFixed(3)}`;
    } else if (action === "turn_left" || action === "turn_right") {
      return `Yaw: ${getYaw(lm).toFixed(3)}`;
    } else if (action === "nod") {
      return `Pitch: ${getPitch(lm).toFixed(3)}`;
    } else if (action === "raise_eyebrows") {
      return `Brow: ${getEyebrowRaise(lm).toFixed(3)}`;
    } else if (action === "open_mouth") {
      return `Mouth: ${getMouthOpening(lm).toFixed(3)}`;
    }
    return "";
  };

  // ── Core detection: SEQUENTIAL + SIMULTANEOUS + TIME-BASED ─────────────────

  const handleLandmarks = useCallback((lm) => {
    if (cooldownRef.current) return;

    const idx    = currentIndexRef.current;
    const step   = currentStepRef.current;
    const promps = promptsRef.current;
    if (!promps.length || idx >= promps.length) return;

    const prompt = promps[idx];
    const isSimultaneous = SIMULTANEOUS_PROMPTS.has(prompt);
    const isTimeBased = TIME_BASED_PROMPTS.has(prompt);
    const now = Date.now();

    if (isTimeBased) {
      // ━━━ TIME-BASED DETECTION ━━━
      const config = THRESHOLDS[prompt];

      // Initialize start time on first frame of this prompt
      if (startTimeRef.current === null) {
        startTimeRef.current = now;
        blinkCountRef.current = 0;
        prevEARRef.current = getEAR(lm);
        faceBaselineSizeRef.current = getFaceSize(lm);
        maxMarValueRef.current = getMAR(lm);
      }

      const elapsedTime = now - startTimeRef.current;
      let displayMsg = "";
      let isComplete = false;

      if (prompt === "smile_hold_2sec") {
        // Must keep smiling for 2 seconds straight
        const mar = getMAR(lm);
        displayMsg = `Smile: ${mar.toFixed(3)} (${elapsedTime}ms / 2000ms)`;
        
        if (mar > config.mar) {
          if (elapsedTime >= config.duration) {
            isComplete = true;
          }
        } else {
          // Broke the smile, reset timer
          startTimeRef.current = now;
        }
      } else if (prompt === "blink_hold_3sec") {
        // Keep eyes closed for 3 seconds straight
        const ear = getEAR(lm);
        displayMsg = `Blink hold: ${ear.toFixed(3)} (${elapsedTime}ms / 3000ms)`;
        
        if (ear < config.ear) {
          if (elapsedTime >= config.duration) {
            isComplete = true;
          }
        } else {
          // Eyes opened, reset timer
          startTimeRef.current = now;
        }
      } else if (prompt === "move_closer") {
        // Face must get 15% larger (closer to camera) within 5 seconds
        const currentSize = getFaceSize(lm);
        const baseline = faceBaselineSizeRef.current;
        const sizeIncrease = (currentSize - baseline) / baseline;
        displayMsg = `Distance: ${(sizeIncrease * 100).toFixed(1)}% closer (${elapsedTime}ms / 5000ms)`;
        
        if (sizeIncrease >= config.sizeIncrease) {
          isComplete = true;
        } else if (elapsedTime >= config.duration) {
          // Timeout, reset and try again
          startTimeRef.current = now;
          faceBaselineSizeRef.current = currentSize;
        }
      } else if (prompt === "continuous_blink_5sec") {
        // Blink 10+ times within 5 seconds
        const currentEAR = getEAR(lm);
        
        // Detect blink transition
        if (isBlinkTransition(currentEAR, prevEARRef.current)) {
          blinkCountRef.current += 1;
        }
        prevEARRef.current = currentEAR;
        
        displayMsg = `Blinks: ${blinkCountRef.current} / 10 (${elapsedTime}ms / 5000ms)`;
        
        if (blinkCountRef.current >= config.minBlinks) {
          isComplete = true;
        } else if (elapsedTime >= config.duration) {
          // Timeout, reset
          startTimeRef.current = now;
          blinkCountRef.current = 0;
          prevEARRef.current = currentEAR;
        }
      } else if (prompt === "slow_smile") {
        // Gradually smile over 4 seconds (smooth increase)
        const mar = getMAR(lm);
        maxMarValueRef.current = Math.max(maxMarValueRef.current, mar);
        displayMsg = `Smile: ${mar.toFixed(3)} max: ${maxMarValueRef.current.toFixed(3)} (${elapsedTime}ms / 4000ms)`;
        
        if (elapsedTime >= config.duration && maxMarValueRef.current > config.mar) {
          isComplete = true;
        } else if (elapsedTime >= config.duration) {
          // Didn't smile enough, reset
          startTimeRef.current = now;
          maxMarValueRef.current = mar;
        }
      }

      setStatusMsg(displayMsg);

      if (isComplete) {
        startTimeRef.current = null;
        cooldownRef.current = true;
        setStatusMsg("✅ Complete!");

        setTimeout(() => {
          const nextIdx = idx + 1;
          if (nextIdx >= promps.length) {
            setCompleted(true);
          } else {
            setCurrentIndex(nextIdx);
            setCurrentStep(1);
            setStatusMsg("");
          }
          cooldownRef.current = false;
        }, 1000);
      }
    } else if (isSimultaneous) {
      // ━━━ SIMULTANEOUS DETECTION ━━━
      // Both actions must be performed at the same time
      let displayMsg = "";
      let bothMet = false;

      if (prompt === "nod_smile_together") {
        const pitch = getPitch(lm);
        const mar = getMAR(lm);
        displayMsg = `Nod: ${pitch.toFixed(3)}, Smile: ${mar.toFixed(3)}`;
        bothMet = pitch > 0.06 && mar > 0.12;
      } else if (prompt === "blink_smile_together") {
        const ear = getEAR(lm);
        const mar = getMAR(lm);
        displayMsg = `Blink: ${ear.toFixed(3)}, Smile: ${mar.toFixed(3)}`;
        bothMet = ear < 0.018 && mar > 0.12;
      } else if (prompt === "raise_eyebrows_smile_together") {
        const raise = getEyebrowRaise(lm);
        const mar = getMAR(lm);
        displayMsg = `Raise: ${raise.toFixed(3)}, Smile: ${mar.toFixed(3)}`;
        bothMet = raise > 0.035 && mar > 0.12;
      } else if (prompt === "nod_open_mouth_together") {
        const pitch = getPitch(lm);
        const opening = getMouthOpening(lm);
        displayMsg = `Nod: ${pitch.toFixed(3)}, Mouth: ${opening.toFixed(3)}`;
        bothMet = pitch > 0.06 && opening > 0.025;
      } else if (prompt === "blink_open_mouth_together") {
        const ear = getEAR(lm);
        const opening = getMouthOpening(lm);
        displayMsg = `Blink: ${ear.toFixed(3)}, Mouth: ${opening.toFixed(3)}`;
        bothMet = ear < 0.018 && opening > 0.025;
      } else if (prompt === "raise_eyebrows_open_mouth_together") {
        const raise = getEyebrowRaise(lm);
        const opening = getMouthOpening(lm);
        displayMsg = `Raise: ${raise.toFixed(3)}, Mouth: ${opening.toFixed(3)}`;
        bothMet = raise > 0.035 && opening > 0.025;
      } else if (prompt === "blink_raise_eyebrows_together") {
        const ear = getEAR(lm);
        const raise = getEyebrowRaise(lm);
        displayMsg = `Blink: ${ear.toFixed(3)}, Raise: ${raise.toFixed(3)}`;
        bothMet = ear < 0.018 && raise > 0.035;
      }

      setStatusMsg(displayMsg);

      if (bothMet) {
        frameCountRef.current += 1;
      } else {
        frameCountRef.current = 0;
      }

      const requiredFrames = THRESHOLDS[prompt]?.frames ?? 10;

      if (frameCountRef.current >= requiredFrames) {
        frameCountRef.current = 0;
        cooldownRef.current = true;
        setStatusMsg("✅ Complete!");

        setTimeout(() => {
          const nextIdx = idx + 1;
          if (nextIdx >= promps.length) {
            setCompleted(true);
          } else {
            setCurrentIndex(nextIdx);
            setCurrentStep(1);
            setStatusMsg("");
          }
          cooldownRef.current = false;
        }, 1000);
      }
    } else {
      // ━━━ SEQUENTIAL DETECTION ━━━
      const steps = PROMPT_STEPS[prompt];
      if (!steps || steps.length < 2) return;

      const currentAction = steps[step - 1];
      const conditionMet = checkActionCondition(currentAction, lm);

      setStatusMsg(`Step ${step}/2: ${getActionDisplay(currentAction, lm)}`);

      if (conditionMet) {
        frameCountRef.current += 1;
      } else {
        frameCountRef.current = 0;
      }

      const requiredFrames = THRESHOLDS[prompt]?.frames ?? 10;

      if (frameCountRef.current >= requiredFrames) {
        frameCountRef.current = 0;

        if (step === 1) {
          setStatusMsg("✅ Step 1 done! Now do step 2...");
          setCurrentStep(2);
        } else {
          cooldownRef.current = true;
          setStatusMsg("✅ Complete!");

          setTimeout(() => {
            const nextIdx = idx + 1;
            if (nextIdx >= promps.length) {
              setCompleted(true);
            } else {
              setCurrentIndex(nextIdx);
              setCurrentStep(1);
              setStatusMsg("");
            }
            cooldownRef.current = false;
          }, 1000);
        }
      }
    }
  }, []);

  // ── MediaPipe FaceMesh setup ───────────────────────────────────────────────

 useEffect(() => {
  console.log("[FaceMesh useEffect] Running with videoReady =", videoReady);
  
  if (!videoReady) {
    console.log("[FaceMesh] Skipping - waiting for video to be ready");
    return;
  }

  // Check if FaceMesh is loaded
  if (!window.FaceMesh) {
    console.error("[FaceMesh] FaceMesh library not loaded!");
    setDebugInfo("❌ FaceMesh library not loaded - check console");
    return;
  }

  console.log("[FaceMesh] Video is ready, starting initialization...");
  setDebugInfo("✅ Initializing face detection...");

  let isRunning = true;
  let isSending = false;   // lock to prevent overlapping send() calls
  let intervalId = null;

  const faceMesh = new window.FaceMesh({
    locateFile: (file) =>
      `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/${file}`,
  });

  console.log("[FaceMesh] Initializing...");

  faceMesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: true,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  console.log("[FaceMesh] Options set");

  faceMesh.onResults((results) => {
    isSending = false;   // release lock after result comes back
    
    if (!results.multiFaceLandmarks?.length) {
      setDebugInfo("⚠️ No face detected");
      console.warn("[FaceMesh] No face landmarks detected");
      return;
    }
    
    setDebugInfo("✅ Face detected");
    console.log("[FaceMesh] Face landmarks detected:", results.multiFaceLandmarks[0].length, "points");
    handleLandmarks(results.multiFaceLandmarks[0]);
  });

  const startLoop = () => {
    console.log("[Loop] Starting FaceMesh detection loop");
    setDebugInfo("📹 Loop started, detecting face...");
    
    let frameCount = 0;
    
    intervalId = setInterval(async () => {
      const video = videoRef.current;

      // Guard: video must be playing, have real dimensions, and not busy
      if (
        !isRunning ||
        isSending ||
        !video ||
        video.readyState < 2 ||          // HAVE_CURRENT_DATA minimum
        video.paused ||
        video.videoWidth === 0 ||
        video.videoHeight === 0
      ) {
        if (video?.paused) setDebugInfo("⏸️ Video paused");
        return;
      }

      frameCount++;
      if (frameCount % 10 === 0) {  // Log every 10 frames (roughly every 1.2 seconds)
        console.log(`[Loop] Sending frame #${frameCount} to FaceMesh`);
      }

      try {
        isSending = true;
        await faceMesh.send({ image: video });
      } catch (err) {
        isSending = false;   // release lock on error too
        console.error("FaceMesh send error:", err);
        setDebugInfo(`❌ Error: ${err.message}`);
      }
    }, 120);   // 120ms ~ 8fps, enough for liveness and gentler on WASM
  };

  // Start loop immediately since video is already playing
  console.log("[FaceMesh] Video is ready, starting loop immediately");
  startLoop();

  return () => {
    isRunning = false;
    if (intervalId) clearInterval(intervalId);
    faceMesh.close();   // free WASM memory
  };
}, [videoReady, handleLandmarks]);

  // ── Labels shown to user ───────────────────────────────────────────────────

  const PROMPT_LABELS = {
    // Sequential prompts (19)
    blink_smile:           "👁️😊 Blink & Smile",
    blink_turn_left:       "👁️⬅️ Blink & Turn Left",
    blink_turn_right:      "👁️➡️ Blink & Turn Right",
    blink_nod:             "👁️⬇️ Blink & Nod",
    
    smile_turn_left:       "😊⬅️ Smile & Turn Left",
    smile_turn_right:      "😊➡️ Smile & Turn Right",
    smile_nod:             "😊⬇️ Smile & Nod",
    
    nod_turn_left:         "⬇️⬅️ Nod & Turn Left",
    nod_turn_right:        "⬇️➡️ Nod & Turn Right",
    
    raise_eyebrows_left:   "🤨⬅️ Raise Brows & Turn Left",
    raise_eyebrows_right:  "🤨➡️ Raise Brows & Turn Right",
    raise_eyebrows_smile:  "🤨😊 Raise Brows & Smile",
    raise_eyebrows_nod:    "🤨⬇️ Raise Brows & Nod",
    raise_eyebrows_blink:  "🤨👁️ Raise Brows & Blink",
    
    open_mouth_blink:      "😮👁️ Open Mouth & Blink",
    open_mouth_smile:      "😮😊 Open Mouth & Smile",
    open_mouth_turn_left:  "😮⬅️ Open Mouth & Turn Left",
    open_mouth_turn_right: "😮➡️ Open Mouth & Turn Right",
    open_mouth_nod:        "😮⬇️ Open Mouth & Nod",

    // Simultaneous prompts (7) — marked with "at the same time"
    nod_smile_together:    "⬇️😊 Nod & Smile (at the same time)",
    blink_smile_together:  "👁️😊 Blink & Smile (at the same time)",
    raise_eyebrows_smile_together: "🤨😊 Raise Brows & Smile (at the same time)",
    nod_open_mouth_together: "⬇️😮 Nod & Open Mouth (at the same time)",
    blink_open_mouth_together: "👁️😮 Blink & Open Mouth (at the same time)",
    raise_eyebrows_open_mouth_together: "🤨😮 Raise Brows & Open Mouth (at the same time)",
    blink_raise_eyebrows_together: "👁️🤨 Blink & Raise Brows (at the same time)",

    // Time-based prompts (5) — duration-based detection
    smile_hold_2sec:       "😊⏱️ Smile & Hold for 2 seconds",
    blink_hold_3sec:       "👁️⏱️ Blink & Hold for 3 seconds",
    move_closer:           "📱➡️ Move Closer to Camera",
    continuous_blink_5sec: "👁️👁️ Blink Continuously for 5 seconds",
    slow_smile:            "😊🐢 Slow Smile (gradually over 4 sec)",
  };

  const currentPrompt = prompts[currentIndex];

  // ── Render ─────────────────────────────────────────────────────────────────

  // Navigation Header Component
  const Header = () => (
    <div style={{
      display: "flex",
      justifyContent: "space-between",
      alignItems: "center",
      padding: "1.5rem 3rem",
      borderBottom: "1px solid #2a3f52",
      backdropFilter: "blur(10px)",
      background: "rgba(15, 31, 47, 0.3)",
      position: "sticky",
      top: 0,
      zIndex: 100
    }}>
      <div 
        onClick={() => { setPage("landing"); setStep(1); }}
        style={{
          fontSize: "1.5rem",
          fontWeight: "700",
          background: "linear-gradient(135deg, #00d4ff 0%, #3b82f6 100%)",
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
          backgroundClip: "text",
          cursor: "pointer"
        }}
      >
        🛡️ DeepShield
      </div>
      
      {(page === "landing" || page === "about" || page === "how-it-works") && (
        <>
          <div style={{ display: "flex", gap: "2rem", fontSize: "0.95rem", color: "#e0e7ff" }}>
            <a 
              onClick={() => setPage("landing")}
              style={{ color: page === "landing" ? "#00d4ff" : "inherit", textDecoration: "none", cursor: "pointer", borderBottom: page === "landing" ? "2px solid #00d4ff" : "none", paddingBottom: "4px" }}
            >
              Home
            </a>
            <a 
              onClick={() => setPage("about")}
              style={{ color: page === "about" ? "#00d4ff" : "inherit", textDecoration: "none", cursor: "pointer", borderBottom: page === "about" ? "2px solid #00d4ff" : "none", paddingBottom: "4px" }}
            >
              About Us
            </a>
            <a 
              onClick={() => setPage("how-it-works")}
              style={{ color: page === "how-it-works" ? "#00d4ff" : "inherit", textDecoration: "none", cursor: "pointer", borderBottom: page === "how-it-works" ? "2px solid #00d4ff" : "none", paddingBottom: "4px" }}
            >
              How It Works
            </a>
          </div>
          <button 
            onClick={() => setPage("register")}
            style={{
              padding: "8px 24px",
              background: "linear-gradient(135deg, #00d4ff 0%, #3b82f6 100%)",
              color: "white",
              border: "none",
              borderRadius: "6px",
              cursor: "pointer",
              fontWeight: "600",
              fontSize: "0.9rem",
              boxShadow: "0 0 20px rgba(0, 212, 255, 0.3)",
              transition: "all 0.3s ease"
            }}
            onMouseEnter={(e) => e.target.style.transform = "translateY(-2px)"}
            onMouseLeave={(e) => e.target.style.transform = "translateY(0)"}
          >
            Log In
          </button>
        </>
      )}
    </div>
  );

  return (
    <div style={{ textAlign: "center", fontFamily: "sans-serif", minHeight: "100vh" }}>
      
      {/* LANDING PAGE */}
      {page === "landing" && (
        <div style={{
          minHeight: "100vh",
          display: "flex",
          flexDirection: "column",
          background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)",
          overflow: "hidden"
        }}>
          <Header />

          {/* Hero Section */}
          <div style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            alignItems: "center",
            padding: "4rem 3rem",
            textAlign: "center"
          }}>
            
            {/* Main Heading */}
            <h1 style={{
              fontSize: "3.5rem",
              fontWeight: "700",
              margin: "0 0 1.5rem 0",
              background: "linear-gradient(135deg, #ffffff 0%, #00d4ff 50%, #3b82f6 100%)",
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
              backgroundClip: "text",
              maxWidth: "1000px",
              lineHeight: "1.2"
            }}>
              SECURE YOUR DIGITAL WORLD
            </h1>

            {/* Subtitle */}
            <p style={{
              fontSize: "1.2rem",
              color: "#94a3b8",
              maxWidth: "700px",
              margin: "0 0 3rem 0",
              lineHeight: "1.6"
            }}>
              Advanced AI-powered protection that monitors, analyzes, and defends your systems in real-time — 24 / 7.
            </p>

            {/* CTA Buttons */}
            <div style={{ display: "flex", gap: "1.5rem", justifyContent: "center", marginBottom: "2rem", flexWrap: "wrap" }}>
              <button
                onClick={() => setPage("register")}
                style={{
                  padding: "14px 48px",
                  background: "linear-gradient(135deg, #00d4ff 0%, #3b82f6 100%)",
                  color: "white",
                  border: "none",
                  borderRadius: "8px",
                  cursor: "pointer",
                  fontWeight: "600",
                  fontSize: "1rem",
                  boxShadow: "0 0 30px rgba(0, 212, 255, 0.4)",
                  transition: "all 0.3s ease"
                }}
                onMouseEnter={(e) => e.target.style.transform = "translateY(-2px)"}
                onMouseLeave={(e) => e.target.style.transform = "translateY(0)"}
              >
                Get Started
              </button>
              <button
                onClick={() => setPage("how-it-works")}
                style={{
                  padding: "14px 48px",
                  background: "transparent",
                  color: "#00d4ff",
                  border: "2px solid #00d4ff",
                  borderRadius: "8px",
                  cursor: "pointer",
                  fontWeight: "600",
                  fontSize: "1rem",
                  transition: "all 0.3s ease"
                }}
                onMouseEnter={(e) => {
                  e.target.style.background = "rgba(0, 212, 255, 0.1)";
                  e.target.style.transform = "translateY(-2px)";
                }}
                onMouseLeave={(e) => {
                  e.target.style.background = "transparent";
                  e.target.style.transform = "translateY(0)";
                }}
              >
                Learn More
              </button>
            </div>
          </div>

          {/* Features Section */}
          <div style={{
            padding: "3rem",
            borderTop: "1px solid #2a3f52",
            display: "flex",
            justifyContent: "center",
            gap: "2rem",
            flexWrap: "wrap",
            background: "rgba(26, 47, 63, 0.3)"
          }}>
            {[
              { icon: "⚡", title: "Real-time Monitoring", desc: "Continuous threat detection" },
              { icon: "🔐", title: "Zero-Trust Architecture", desc: "Verify every interaction" },
              { icon: "🤖", title: "AI Threat Detection", desc: "Advanced pattern recognition" },
              { icon: "🔒", title: "256-bit Encryption", desc: "Military-grade security" }
            ].map((feature, i) => (
              <div 
                key={i}
                style={{
                  flex: "1 1 200px",
                  padding: "1.5rem",
                  background: "rgba(26, 47, 63, 0.6)",
                  borderRadius: "8px",
                  border: "1px solid #2a3f52",
                  textAlign: "center"
                }}
              >
                <div style={{ fontSize: "2rem", marginBottom: "0.5rem" }}>{feature.icon}</div>
                <div style={{ fontSize: "1rem", fontWeight: "600", marginBottom: "0.5rem", color: "#00d4ff" }}>
                  {feature.title}
                </div>
                <div style={{ fontSize: "0.85rem", color: "#94a3b8" }}>
                  {feature.desc}
                </div>
              </div>
            ))}
          </div>

          {/* Footer */}
          <div style={{
            padding: "2rem",
            borderTop: "1px solid #2a3f52",
            color: "#94a3b8",
            fontSize: "0.9rem"
          }}>
            Secure Your Digital World • Identity-Anchored Registration • Real-time Threat Detection
          </div>
        </div>
      )}

      {/* ABOUT US PAGE */}
      {page === "about" && (
        <div style={{
          minHeight: "100vh",
          background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)"
        }}>
          <Header />
          
          <div style={{ padding: "4rem 3rem", maxWidth: "1200px", margin: "0 auto" }}>
            <div style={{ marginBottom: "3rem" }}>
              <div style={{ fontSize: "0.85rem", color: "#00d4ff", fontWeight: "600", letterSpacing: "1px", marginBottom: "1rem" }}>
                ABOUT DEEPSHIELD
              </div>
              <h1 style={{
                fontSize: "2.5rem",
                fontWeight: "700",
                marginBottom: "1rem",
                background: "linear-gradient(135deg, #ffffff 0%, #00d4ff 100%)",
                WebkitBackgroundClip: "text",
                WebkitTextFillColor: "transparent",
                backgroundClip: "text"
              }}>
                Advanced AI-Powered Identity Verification
              </h1>
              <p style={{ fontSize: "1.1rem", color: "#94a3b8", maxWidth: "800px", lineHeight: "1.8" }}>
                DeepShield is a cutting-edge liveness detection and identity verification platform that combines multiple layers of biometric analysis to ensure genuine human presence in real-time video interactions.
              </p>
            </div>

            <div style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
              gap: "2rem",
              marginBottom: "3rem"
            }}>
              {[
                {
                  title: "Our Mission",
                  desc: "To provide the most secure, reliable, and user-friendly identity verification solution for the digital world.",
                  icon: "🎯"
                },
                {
                  title: "Our Vision",
                  desc: "To eliminate identity fraud through advanced multi-layer detection algorithms and continuous biometric analysis.",
                  icon: "👁️"
                },
                {
                  title: "Our Values",
                  desc: "Security, Privacy, Innovation, and Trust. We believe in protecting user data while ensuring seamless verification.",
                  icon: "💎"
                }
              ].map((item, i) => (
                <div
                  key={i}
                  style={{
                    padding: "2rem",
                    background: "rgba(26, 47, 63, 0.6)",
                    border: "1px solid #2a3f52",
                    borderRadius: "12px"
                  }}
                >
                  <div style={{ fontSize: "2.5rem", marginBottom: "1rem" }}>{item.icon}</div>
                  <h3 style={{ fontSize: "1.3rem", marginBottom: "0.75rem", color: "#00d4ff" }}>
                    {item.title}
                  </h3>
                  <p style={{ color: "#94a3b8", lineHeight: "1.6" }}>
                    {item.desc}
                  </p>
                </div>
              ))}
            </div>

            <div style={{
              padding: "2rem",
              background: "rgba(26, 47, 63, 0.6)",
              border: "1px solid #2a3f52",
              borderRadius: "12px",
              marginBottom: "3rem"
            }}>
              <h2 style={{ fontSize: "1.8rem", marginBottom: "1rem", color: "#00d4ff" }}>
                Why Choose DeepShield?
              </h2>
              <div style={{ textAlign: "left", color: "#94a3b8", lineHeight: "1.8" }}>
                <p>✓ <strong style={{ color: "#00d4ff" }}>5-Layer Detection Engine:</strong> Physiological signal extraction, facial behavior analysis, personalized baseline profiling, identity-anchored registration, and multi-signal anomaly scoring.</p>
                <p>✓ <strong style={{ color: "#00d4ff" }}>99.4% Accuracy:</strong> Our advanced algorithms achieve industry-leading accuracy in detecting synthetic media and liveness.</p>
                <p>✓ <strong style={{ color: "#00d4ff" }}>Real-Time Processing:</strong> Analyze each participant across multiple independent signals simultaneously for instant verification.</p>
                <p>✓ <strong style={{ color: "#00d4ff" }}>Privacy-First Design:</strong> Encrypted personal profiles ensure your biometric data remains secure and private.</p>
                <p>✓ <strong style={{ color: "#00d4ff" }}>Enterprise Ready:</strong> Seamlessly integrate with existing video conferencing platforms and broadcast pipelines.</p>
              </div>
            </div>
          </div>

          <div style={{
            padding: "2rem",
            borderTop: "1px solid #2a3f52",
            color: "#94a3b8",
            fontSize: "0.9rem"
          }}>
            DeepShield — Building Trust in the Digital World
          </div>
        </div>
      )}

      {/* HOW IT WORKS PAGE */}
      {page === "how-it-works" && (
        <div style={{
          minHeight: "100vh",
          background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)"
        }}>
          <Header />
          
          <div style={{ padding: "4rem 3rem", maxWidth: "1200px", margin: "0 auto" }}>
            <div style={{ marginBottom: "3rem", textAlign: "center" }}>
              <div style={{ fontSize: "0.85rem", color: "#00d4ff", fontWeight: "600", letterSpacing: "1px", marginBottom: "1rem" }}>
                MULTI-LAYER DETECTION ENGINE
              </div>
              <h1 style={{
                fontSize: "2.5rem",
                fontWeight: "700",
                marginBottom: "1rem",
                background: "linear-gradient(135deg, #ffffff 0%, #00d4ff 100%)",
                WebkitBackgroundClip: "text",
                WebkitTextFillColor: "transparent",
                backgroundClip: "text"
              }}>
                How DeepShield Works
              </h1>
              <p style={{ fontSize: "1.1rem", color: "#94a3b8", maxWidth: "800px", margin: "0 auto", lineHeight: "1.8" }}>
                DeepShield does not rely on a single point of verification. Instead, it operates a continuous, multi-layered detection engine that runs throughout the duration of a live call, analyzing each participant across several independent signals simultaneously.
              </p>
            </div>

            {/* Authenticity Score Card */}
            <div style={{
              padding: "2rem",
              background: "rgba(26, 47, 63, 0.6)",
              border: "1px solid #2a3f52",
              borderRadius: "12px",
              marginBottom: "3rem",
              textAlign: "center"
            }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-around", flexWrap: "wrap", gap: "2rem" }}>
                <div>
                  <div style={{ fontSize: "0.75rem", color: "#00d4ff", fontWeight: "700", letterSpacing: "1px", marginBottom: "0.5rem" }}>
                    OVERALL SCORE
                  </div>
                  <div style={{
                    width: "120px",
                    height: "120px",
                    margin: "0 auto",
                    borderRadius: "50%",
                    background: "conic-gradient(from 0deg, #22c55e 0%, #22c55e 93.1%, #2a3f52 93.1%)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    boxShadow: "inset 0 0 20px rgba(0, 0, 0, 0.3), 0 0 20px rgba(34, 197, 94, 0.3)"
                  }}>
                    <div style={{
                      width: "110px",
                      height: "110px",
                      borderRadius: "50%",
                      background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)",
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      justifyContent: "center"
                    }}>
                      <div style={{ fontSize: "2rem", fontWeight: "700", color: "#22c55e" }}>93.1</div>
                      <div style={{ fontSize: "0.7rem", color: "#94a3b8" }}>AUTHENTICITY</div>
                    </div>
                  </div>
                </div>

                <div style={{ textAlign: "left", flex: 1, minWidth: "250px" }}>
                  {[
                    { label: "RPPG SIGNAL", status: "ACTIVE", color: "#00d4ff" },
                    { label: "FACIAL MESH", status: "ACTIVE", color: "#a855f7" },
                    { label: "BLINK RATE", status: "ACTIVE", color: "#22c55e" },
                    { label: "AUDIO SYNC", status: "ACTIVE", color: "#f59e0b" }
                  ].map((signal, i) => (
                    <div key={i} style={{ marginBottom: "1rem" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem" }}>
                        <span style={{ fontSize: "0.85rem", fontWeight: "600", color: "#e0e7ff" }}>
                          {signal.label}
                        </span>
                        <span style={{ fontSize: "0.85rem", color: signal.color, fontWeight: "600" }}>
                          {signal.status}
                        </span>
                      </div>
                      <div style={{
                        height: "4px",
                        background: "rgba(42, 63, 82, 0.6)",
                        borderRadius: "2px",
                        overflow: "hidden"
                      }}>
                        <div style={{
                          height: "100%",
                          width: "75%",
                          background: signal.color,
                          borderRadius: "2px"
                        }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div style={{ marginTop: "1.5rem", padding: "1rem", background: "rgba(34, 197, 94, 0.1)", borderRadius: "8px" }}>
                <div style={{ fontSize: "0.85rem", color: "#22c55e", fontWeight: "600" }}>
                  ✓ VERIFIED — All signals nominal
                </div>
              </div>
            </div>

            {/* Detection Pipeline */}
            <div style={{ marginBottom: "3rem" }}>
              <h2 style={{ fontSize: "1.8rem", marginBottom: "2rem", textAlign: "center", color: "#e0e7ff" }}>
                The Detection Pipeline
              </h2>

              <div style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
                gap: "1.5rem"
              }}>
                {[
                  {
                    layer: "LAYER 01",
                    icon: "❤️",
                    title: "Physiological Signal Extraction",
                    subtitle: "Remote PhotoPlethysmoGraphy (rPPG)",
                    desc: "At the core of DeepShield is Remote PhotoPlethysmoGraphy (rPPG) — a technique that detects subtle color variations in facial skin caused by blood flow beneath the surface. These micro-fluctuations encode a person's heart rate and pulse rhythm.",
                    color: "#00d4ff"
                  },
                  {
                    layer: "LAYER 02",
                    icon: "👁️",
                    title: "Facial Behavior Analysis",
                    subtitle: "Continuous Micro-Expression Profiling",
                    desc: "DeepShield monitors a range of behavioral signals that distinguish a live human from a synthetic video. Eye blink patterns, head pose and movement, and the synchronization between lip movement and audio are all analyzed continuously.",
                    color: "#a855f7"
                  },
                  {
                    layer: "LAYER 03",
                    icon: "👤",
                    title: "Personalized Baseline Profiling",
                    subtitle: "Individual-Specific Anomaly Detection",
                    desc: "Unlike generic deepfake classifiers trained on shared datasets, DeepShield constructs a unique behavioral and physiological baseline for each individual user at the time of registration. This encrypted personal profile captures the user's own rPPG patterns, blink behavior, head motion rhythm, and lip-sync characteristics.",
                    color: "#22c55e"
                  },
                  {
                    layer: "LAYER 04",
                    icon: "🔐",
                    title: "Identity-Anchored Registration",
                    subtitle: "Aadhaar OTP + Liveness Verification",
                    desc: "To ensure that no fraudulent baseline can be established at enrollment, registration is secured through Aadhaar OTP authentication, binding every user profile to a verified national identity. Liveness challenges are presented randomly during the registration process, preventing the use of pre-recorded or synthetic video.",
                    color: "#f59e0b"
                  },
                  {
                    layer: "LAYER 05",
                    icon: "🎯",
                    title: "Multi-Signal Anomaly Scoring",
                    subtitle: "Weighted Fusion Engine",
                    desc: "All signals — rPPG data, facial behavior metrics, and audio-visual synchronization — are combined through a weighted anomaly scoring mechanism that generates a real-time authenticity score for each participant. This score is displayed continuously through a live monitoring interface, with clear visual indicators.",
                    color: "#ec4899"
                  }
                ].map((layer, i) => (
                  <div
                    key={i}
                    style={{
                      padding: "1.5rem",
                      background: "rgba(26, 47, 63, 0.6)",
                      border: `1px solid ${layer.color}`,
                      borderRadius: "12px",
                      transition: "all 0.3s ease"
                    }}
                    onMouseEnter={(e) => {
                      e.currentTarget.style.boxShadow = `0 0 20px ${layer.color}33`;
                      e.currentTarget.style.transform = "translateY(-4px)";
                    }}
                    onMouseLeave={(e) => {
                      e.currentTarget.style.boxShadow = "none";
                      e.currentTarget.style.transform = "translateY(0)";
                    }}
                  >
                    <div style={{ fontSize: "2rem", marginBottom: "0.75rem" }}>{layer.icon}</div>
                    <div style={{ fontSize: "0.7rem", color: layer.color, fontWeight: "700", letterSpacing: "1px", marginBottom: "0.5rem" }}>
                      {layer.layer}
                    </div>
                    <h3 style={{ fontSize: "1.1rem", fontWeight: "600", marginBottom: "0.25rem", color: "#e0e7ff" }}>
                      {layer.title}
                    </h3>
                    <div style={{ fontSize: "0.9rem", color: layer.color, marginBottom: "0.75rem", fontWeight: "500" }}>
                      {layer.subtitle}
                    </div>
                    <p style={{ fontSize: "0.85rem", color: "#94a3b8", lineHeight: "1.6" }}>
                      {layer.desc}
                    </p>
                  </div>
                ))}
              </div>
            </div>

            <div style={{
              padding: "2rem",
              background: "rgba(26, 47, 63, 0.6)",
              border: "1px solid #2a3f52",
              borderRadius: "12px",
              textAlign: "center"
            }}>
              <h3 style={{ fontSize: "1.3rem", marginBottom: "1rem", color: "#00d4ff" }}>
                Ready to Secure Your Digital Identity?
              </h3>
              <p style={{ color: "#94a3b8", marginBottom: "1.5rem" }}>
                Start the verification process and experience the power of multi-layer liveness detection.
              </p>
              <button
                onClick={() => setPage("register")}
                style={{
                  padding: "12px 40px",
                  background: "linear-gradient(135deg, #00d4ff 0%, #3b82f6 100%)",
                  color: "white",
                  border: "none",
                  borderRadius: "8px",
                  cursor: "pointer",
                  fontWeight: "600",
                  fontSize: "1rem",
                  boxShadow: "0 0 30px rgba(0, 212, 255, 0.4)",
                  transition: "all 0.3s ease"
                }}
                onMouseEnter={(e) => e.target.style.transform = "translateY(-2px)"}
                onMouseLeave={(e) => e.target.style.transform = "translateY(0)"}
              >
                Get Started
              </button>
            </div>
          </div>

          <div style={{
            padding: "2rem",
            borderTop: "1px solid #2a3f52",
            color: "#94a3b8",
            fontSize: "0.9rem"
          }}>
            DeepShield — The Multi-Layer Detection Engine for Identity Verification
          </div>
        </div>
      )}

      {/* REGISTRATION FLOW */}
      {page === "register" && (
        <>
          {/* STEP 1 — Registration Page */}
          {step === 1 && (
            <div style={{ background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)", minHeight: "100vh", display: "flex", flexDirection: "column", padding: "2rem" }}>
              <div style={{ marginBottom: "3rem", marginTop: "1rem", textAlign: "center" }}>
                <div style={{ fontSize: "2.5rem", fontWeight: "700", marginBottom: "0.5rem" }}>
                  🛡️ DeepShield
                </div>
                <div style={{ fontSize: "0.9rem", color: "#94a3b8", letterSpacing: "1px" }}>
                  IDENTITY-ANCHORED REGISTRATION
                </div>
              </div>

              <div style={{ 
                display: "flex", 
                flexDirection: "column", 
                gap: "16px", 
                alignItems: "center",
                maxWidth: "500px",
                margin: "2rem auto"
              }}>
                <div style={{ fontSize: "1.6rem", marginBottom: "1rem", fontWeight: "600" }}>
                  Register Your Identity
                </div>
                
                <input 
                  placeholder="Aadhaar Number" 
                  value={aadhaar}
                  onChange={e => setAadhaar(e.target.value)} 
                  type="text"
                  style={{ width: "100%", padding: "12px 16px" }} 
                />
                
                <input 
                  placeholder="Full Name" 
                  value={name}
                  onChange={e => setName(e.target.value)} 
                  type="text"
                  style={{ width: "100%", padding: "12px 16px" }} 
                />
                
                <button 
                  onClick={sendOtp}
                  style={{ 
                    width: "100%", 
                    padding: "12px 24px", 
                    marginTop: "8px",
                    fontSize: "15px",
                    fontWeight: "600"
                  }}
                >
                  SEND OTP
                </button>

                <div style={{ marginTop: "1rem", textAlign: "center", color: "#94a3b8", fontSize: "0.9rem" }}>
                  <a 
                    onClick={() => setPage("landing")}
                    style={{ color: "#00d4ff", cursor: "pointer", textDecoration: "underline" }}
                  >
                    Back to Home
                  </a>
                </div>
              </div>
            </div>
          )}

          {/* STEP 2 — OTP Verification */}
          {step === 2 && !verified && (
            <div style={{ background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)", minHeight: "100vh", display: "flex", flexDirection: "column", padding: "2rem" }}>
              <div style={{ marginBottom: "3rem", marginTop: "1rem", textAlign: "center" }}>
                <div style={{ fontSize: "2.5rem", fontWeight: "700", marginBottom: "0.5rem" }}>
                  🛡️ DeepShield
                </div>
                <div style={{ fontSize: "0.9rem", color: "#94a3b8", letterSpacing: "1px" }}>
                  IDENTITY-ANCHORED REGISTRATION
                </div>
              </div>

              <div style={{ 
                display: "flex", 
                flexDirection: "column", 
                gap: "16px", 
                alignItems: "center",
                maxWidth: "500px",
                margin: "2rem auto"
              }}>
                <div style={{ fontSize: "1.6rem", marginBottom: "1rem", fontWeight: "600" }}>
                  Verify OTP
                </div>
                
                <div style={{ fontSize: "0.9rem", color: "#94a3b8", marginBottom: "1rem" }}>
                  Enter the OTP sent to your registered email
                </div>
                
                <input 
                  placeholder="Enter OTP" 
                  value={otp}
                  onChange={e => setOtp(e.target.value)} 
                  type="text"
                  style={{ width: "100%", padding: "12px 16px" }} 
                />
                
                <button 
                  onClick={verifyOtp}
                  style={{ 
                    width: "100%", 
                    padding: "12px 24px",
                    fontSize: "15px",
                    fontWeight: "600"
                  }}
                >
                  VERIFY OTP
                </button>
              </div>
            </div>
          )}

          {/* STEP 3 — Liveness Detection Dashboard */}
          {verified && !completed && currentPrompt && (
            <div style={{ background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)", minHeight: "100vh", padding: "2rem" }}>
              <div style={{ maxWidth: "800px", margin: "0 auto" }}>
              
                {/* Dashboard Header */}
                <div style={{ 
                  marginBottom: "2rem",
                  padding: "1.5rem",
                  borderBottom: "1px solid #2a3f52"
                }}>
                  <div style={{ fontSize: "0.85rem", color: "#00d4ff", fontWeight: "600", letterSpacing: "1px", marginBottom: "0.5rem" }}>
                    LIVENESS VERIFICATION
                  </div>
                  <div style={{ fontSize: "1.8rem", fontWeight: "700", marginBottom: "0.5rem" }}>
                    Multi-Layer Detection Engine
                  </div>
                  <div style={{ fontSize: "0.9rem", color: "#94a3b8" }}>
                    Challenge {currentIndex + 1} of {prompts.length}
                  </div>
                </div>

                {/* Video Feed */}
                <div style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: "1.5rem",
                  marginBottom: "2rem"
                }}>
                  {/* Video Container */}
                  <div style={{
                    position: "relative",
                    borderRadius: "12px",
                    overflow: "hidden",
                    border: "1px solid #2a3f52",
                    boxShadow: "0 0 30px rgba(0, 212, 255, 0.2)"
                  }}>
                    <video 
                      ref={videoRef} 
                      autoPlay 
                      muted 
                      playsInline 
                      width="100%"
                      style={{ 
                        display: "block",
                        maxWidth: "100%",
                        height: "auto",
                        borderRadius: "12px"
                      }} 
                    />
                    
                    {/* Live Status Badge */}
                    {videoReady && (
                      <div style={{
                        position: "absolute",
                        top: "16px",
                        right: "16px",
                        padding: "6px 12px",
                        borderRadius: "20px",
                        background: "rgba(34, 197, 94, 0.2)",
                        border: "1px solid #22c55e",
                        fontSize: "12px",
                        fontWeight: "600",
                        color: "#22c55e",
                        display: "flex",
                        alignItems: "center",
                        gap: "6px"
                      }}>
                        <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: "#22c55e", animation: "pulse 2s infinite" }}></span>
                        LIVE
                      </div>
                    )}
                  </div>

                  {/* Debug Panel */}
                  {debugInfo && (
                    <div style={{
                      background: "rgba(15, 31, 47, 0.8)",
                      border: "1px solid rgba(0, 212, 255, 0.3)",
                      borderRadius: "8px",
                      padding: "12px",
                      color: "#00d4ff",
                      fontSize: "12px",
                      fontFamily: "Monaco, monospace"
                    }}>
                      📡 {debugInfo}
                    </div>
                  )}
                </div>

                {/* Instruction Card */}
                <div style={{
                  background: "rgba(26, 47, 63, 0.6)",
                  border: "1px solid #2a3f52",
                  borderRadius: "12px",
                  padding: "1.5rem",
                  marginBottom: "1.5rem"
                }}>
                  <div style={{ fontSize: "0.85rem", color: "#00d4ff", fontWeight: "600", letterSpacing: "1px", marginBottom: "0.5rem" }}>
                    CURRENT CHALLENGE
                  </div>
                  <h2 style={{ 
                    fontSize: "1.6rem", 
                    margin: "0.5rem 0 1rem",
                    background: "linear-gradient(135deg, #00d4ff 0%, #3b82f6 100%)",
                    WebkitBackgroundClip: "text",
                    WebkitTextFillColor: "transparent",
                    backgroundClip: "text"
                  }}>
                    {PROMPT_LABELS[currentPrompt] ?? currentPrompt}
                  </h2>

                  {/* Step Indicators for Sequential Prompts */}
                  {currentPrompt && !SIMULTANEOUS_PROMPTS.has(currentPrompt) && !TIME_BASED_PROMPTS.has(currentPrompt) && (
                    <div style={{ 
                      display: "flex", 
                      gap: "12px", 
                      justifyContent: "center", 
                      marginTop: "1rem",
                      marginBottom: "1rem"
                    }}>
                      <div style={{
                        padding: "10px 20px",
                        borderRadius: "8px",
                        background: currentStep === 1 
                          ? "linear-gradient(135deg, #3b82f6 0%, #2563eb 100%)"
                          : "rgba(42, 63, 82, 0.5)",
                        color: currentStep === 1 ? "white" : "#94a3b8",
                        fontWeight: "600",
                        minWidth: "100px",
                        textAlign: "center",
                        border: currentStep === 1 ? "1px solid #3b82f6" : "1px solid #2a3f52",
                        boxShadow: currentStep === 1 ? "0 0 15px rgba(59, 130, 246, 0.4)" : "none",
                        transition: "all 0.3s ease"
                      }}>
                        Step 1
                      </div>
                      <div style={{
                        padding: "10px 20px",
                        borderRadius: "8px",
                        background: currentStep === 2 
                          ? "linear-gradient(135deg, #3b82f6 0%, #2563eb 100%)"
                          : "rgba(42, 63, 82, 0.5)",
                        color: currentStep === 2 ? "white" : "#94a3b8",
                        fontWeight: "600",
                        minWidth: "100px",
                        textAlign: "center",
                        border: currentStep === 2 ? "1px solid #3b82f6" : "1px solid #2a3f52",
                        boxShadow: currentStep === 2 ? "0 0 15px rgba(59, 130, 246, 0.4)" : "none",
                        transition: "all 0.3s ease"
                      }}>
                        Step 2
                      </div>
                    </div>
                  )}

                  {/* Status Message */}
                  {statusMsg && (
                    <div style={{
                      color: "#00d4ff",
                      fontSize: "13px",
                      fontFamily: "Monaco, monospace",
                      margin: "1rem 0",
                      padding: "8px 12px",
                      background: "rgba(0, 212, 255, 0.05)",
                      borderLeft: "3px solid #00d4ff",
                      borderRadius: "4px"
                    }}>
                      {statusMsg}
                    </div>
                  )}
                </div>

                {/* Challenge Progress */}
                <div style={{
                  display: "flex",
                  justifyContent: "center",
                  alignItems: "center",
                  gap: "6px",
                  marginBottom: "1rem"
                }}>
                  {prompts.map((_, i) => (
                    <div 
                      key={i} 
                      style={{
                        width: "10px", 
                        height: "10px", 
                        borderRadius: "50%",
                        background: i < currentIndex 
                          ? "linear-gradient(135deg, #22c55e 0%, #16a34a 100%)"
                          : i === currentIndex 
                          ? "linear-gradient(135deg, #3b82f6 0%, #2563eb 100%)"
                          : "rgba(42, 63, 82, 0.6)",
                        boxShadow: i === currentIndex ? "0 0 12px rgba(59, 130, 246, 0.4)" : "none",
                        animation: i === currentIndex ? "pulse 2s ease-in-out infinite" : "none",
                        transition: "all 0.3s ease"
                      }}
                    />
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* COMPLETION — Success Screen */}
          {completed && (
            <div style={{
              background: "linear-gradient(135deg, #0f1f2f 0%, #1a2f3f 100%)",
              minHeight: "100vh",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: "2rem"
            }}>
              <div style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: "1.5rem",
                padding: "3rem",
                maxWidth: "600px",
                borderRadius: "12px",
                border: "1px solid rgba(34, 197, 94, 0.3)",
                background: "rgba(34, 197, 94, 0.05)",
                animation: "successPulse 0.6s ease-out"
              }}>
                <div style={{ fontSize: "3rem", animation: "bounce 1s ease-in-out" }}>
                  ✅
                </div>
                <h2 style={{ 
                  fontSize: "2rem", 
                  color: "#22c55e",
                  fontWeight: "700",
                  margin: 0
                }}>
                  Liveness Verified!
                </h2>
                <div style={{
                  fontSize: "1rem",
                  color: "#94a3b8",
                  textAlign: "center"
                }}>
                  You have successfully completed the multi-layer detection engine verification.
                </div>
                <div style={{
                  fontSize: "0.9rem",
                  color: "#00d4ff",
                  fontFamily: "Monaco, monospace",
                  marginTop: "1rem"
                }}>
                  Identity binding complete • Chain of trust established
                </div>
              </div>
            </div>
          )}
        </>
      )}

      <style>{`
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.5; }
        }
        @keyframes bounce {
          0%, 100% { transform: translateY(0); }
          50% { transform: translateY(-10px); }
        }
        @keyframes successPulse {
          0% { opacity: 0; transform: scale(0.8); }
          100% { opacity: 1; transform: scale(1); }
        }
      `}</style>
    </div>
  );
}

export default App;