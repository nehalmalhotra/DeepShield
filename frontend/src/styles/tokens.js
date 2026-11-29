// JS mirror of src/styles/theme.css for inline styles. Keep the two in sync.

export const colors = {
  bg: "#0B0F14",
  surface: "#121821",
  elevated: "#1A2230",
  border: "#263042",
  borderStrong: "#33405A",
  text: "#E6EAF0",
  muted: "#8B95A7",
  faint: "#5D6778",
  accent: "#3B82F6",
  accentHover: "#5594F8",
  accentSoft: "rgba(59, 130, 246, 0.15)",
  success: "#22C55E",
  successSoft: "rgba(34, 197, 94, 0.15)",
  warning: "#F59E0B",
  warningSoft: "rgba(245, 158, 11, 0.15)",
  danger: "#EF4444",
  dangerSoft: "rgba(239, 68, 68, 0.15)",
};

export const fonts = {
  sans: '"Inter", system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
  mono: 'ui-monospace, "SF Mono", "Cascadia Mono", Consolas, "Liberation Mono", monospace',
};

export const fontSizes = [12, 14, 16, 20, 24, 32, 40];
export const space = [4, 8, 12, 16, 24, 32, 48, 64];
export const radii = { sm: 8, md: 12, lg: 16, full: 999 };
export const shadow = "0 8px 24px rgba(0, 0, 0, 0.35)";
