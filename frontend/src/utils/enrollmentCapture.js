const MAX_CAPTURE_WIDTH = 640;

export function getEnrollmentCaptureSize(sourceWidth, sourceHeight) {
  const width = Number.isFinite(sourceWidth) && sourceWidth > 0 ? sourceWidth : 640;
  const height = Number.isFinite(sourceHeight) && sourceHeight > 0 ? sourceHeight : 480;
  const scale = Math.min(1, MAX_CAPTURE_WIDTH / width);
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

export function reusesAttemptAfterResponse(status) {
  return status === 413 || status === 422;
}
