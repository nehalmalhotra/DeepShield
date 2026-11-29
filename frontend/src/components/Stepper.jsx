import { CheckIcon } from "./icons";

/**
 * Horizontal progress stepper (presentation only). `current` is the index
 * of the active step; steps before it show a tick. Pass current >= length
 * to show every step as done. Styles: .stepper in the page stylesheet.
 */
export default function Stepper({ steps, current }) {
  return (
    <ol className="stepper" aria-label="Progress">
      {steps.map((label, i) => {
        const state = i < current ? "done" : i === current ? "current" : "";
        return (
          <li key={label} className={state} aria-current={i === current ? "step" : undefined}>
            <span className="num" aria-hidden="true">
              {i < current ? <CheckIcon size={14} strokeWidth={2.5} /> : i + 1}
            </span>
            <span className="label">{label}</span>
          </li>
        );
      })}
    </ol>
  );
}
