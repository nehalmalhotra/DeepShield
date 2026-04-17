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
  const [step,          setStep]         = useState(1);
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

  return (
    <div style={{ textAlign: "center", fontFamily: "sans-serif", padding: "2rem" }}>
      <h1>DeepShield Registration</h1>

      {/* STEP 1 — Identity */}
      {step === 1 && (
        <div style={{ display: "flex", flexDirection: "column", gap: "8px", alignItems: "center" }}>
          <input placeholder="Enter Aadhaar" value={aadhaar}
            onChange={e => setAadhaar(e.target.value)} style={{ padding: "8px", width: "240px" }} />
          <input placeholder="Enter Name" value={name}
            onChange={e => setName(e.target.value)} style={{ padding: "8px", width: "240px" }} />
          <button onClick={sendOtp} style={{ padding: "8px 24px", marginTop: "8px" }}>
            Send OTP
          </button>
        </div>
      )}

      {/* STEP 2 — OTP */}
      {step === 2 && !verified && (
        <div style={{ display: "flex", flexDirection: "column", gap: "8px", alignItems: "center" }}>
          <input placeholder="Enter OTP" value={otp}
            onChange={e => setOtp(e.target.value)} style={{ padding: "8px", width: "240px" }} />
          <button onClick={verifyOtp} style={{ padding: "8px 24px" }}>Verify OTP</button>
        </div>
      )}

      {/* STEP 3 — Liveness challenges */}
      {verified && !completed && currentPrompt && (
        <div>
          <video ref={videoRef} autoPlay muted playsInline width="400"
            style={{ borderRadius: "8px", border: "2px solid #ccc" }} />

          {/* Debug panel */}
          {debugInfo && (
            <p style={{ fontSize: "12px", color: "#666", fontFamily: "monospace", margin: "8px 0", padding: "8px", backgroundColor: "#f0f0f0", borderRadius: "4px" }}>
              DEBUG: {debugInfo}
            </p>
          )}

          {/* Progress */}
          <p style={{ color: "#888", fontSize: "14px" }}>
            Challenge {currentIndex + 1} of {prompts.length}
          </p>

          {/* Instruction */}
          <h2 style={{ fontSize: "1.4rem", margin: "0.5rem 0" }}>
            {PROMPT_LABELS[currentPrompt] ?? currentPrompt}
          </h2>

          {/* Step indicator — only for sequential prompts */}
          {currentPrompt && !SIMULTANEOUS_PROMPTS.has(currentPrompt) && !TIME_BASED_PROMPTS.has(currentPrompt) && (
            <div style={{ display: "flex", gap: "12px", justifyContent: "center", marginBottom: "12px" }}>
              <div style={{
                padding: "8px 16px",
                borderRadius: "6px",
                backgroundColor: currentStep === 1 ? "#3b82f6" : "#e5e7eb",
                color: currentStep === 1 ? "white" : "#666",
                fontWeight: "bold",
                minWidth: "80px",
                textAlign: "center"
              }}>
                Step 1
              </div>
              <div style={{
                padding: "8px 16px",
                borderRadius: "6px",
                backgroundColor: currentStep === 2 ? "#3b82f6" : "#e5e7eb",
                color: currentStep === 2 ? "white" : "#666",
                fontWeight: "bold",
                minWidth: "80px",
                textAlign: "center"
              }}>
                Step 2
              </div>
            </div>
          )}

          {/* Live debug feedback — remove in production */}
          {statusMsg && (
            <p style={{ fontSize: "13px", color: "#555", fontFamily: "monospace" }}>
              {statusMsg}
            </p>
          )}

          {/* Progress dots */}
          <div style={{ display: "flex", gap: "8px", justifyContent: "center", marginTop: "12px" }}>
            {prompts.map((_, i) => (
              <div key={i} style={{
                width: "12px", height: "12px", borderRadius: "50%",
                background: i < currentIndex ? "#22c55e"
                           : i === currentIndex ? "#3b82f6" : "#d1d5db",
              }} />
            ))}
          </div>
        </div>
      )}

      {/* DONE */}
      {completed && (
        <h2 style={{ color: "green", fontSize: "1.8rem" }}>
          ✅ Liveness Verified!
        </h2>
      )}
    </div>
  );
}

export default App;