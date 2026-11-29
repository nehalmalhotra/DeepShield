import PropTypes from "prop-types";
import {
  TRUST_SIGNALS,
  percent,
  scoreTone,
  trustBadge,
  unavailableText,
} from "../utils/verificationStatus";
import { CloseIcon, ShieldIcon } from "./icons";

/*
 * Trust Dashboard: one card per room member (you first), from the
 * server-computed monitoring_update.trust_dashboard. Shows scores only; the
 * badge and the overall score are decided by the server.
 */

export const trustDashboardStyles = `
  .td-panel { width: 340px; flex-shrink: 0; display: flex; flex-direction: column; min-height: 0;
              border-left: 1px solid var(--ds-border); background: var(--ds-surface); }
  .td-panel[hidden] { display: none; }
  .td-head { display: flex; align-items: center; justify-content: space-between;
             padding: var(--sp-4) var(--sp-4) var(--sp-2); }
  .td-head h2 { margin: 0; font-size: var(--fs-16); font-weight: 600;
                display: flex; align-items: center; gap: var(--sp-2); }
  .td-head h2 svg { color: var(--ds-accent); }
  .td-list { flex: 1; min-height: 0; overflow-y: auto; list-style: none; margin: 0;
             padding: var(--sp-2) var(--sp-4) var(--sp-3); display: flex; flex-direction: column; gap: var(--sp-3); }
  .td-card { padding: var(--sp-4); border-radius: var(--r-md); background: var(--ds-elevated); }
  .td-card-top { display: flex; align-items: center; justify-content: space-between; gap: var(--sp-2); }
  .td-name { min-width: 0; font-size: var(--fs-14); font-weight: 600; color: var(--ds-text);
             overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .td-you { color: var(--ds-muted); font-weight: 400; }
  .td-card .pill { flex-shrink: 0; }
  .td-overall { display: flex; align-items: baseline; gap: 6px; margin-top: var(--sp-3); }
  .td-overall-value { font-size: var(--fs-32); font-weight: 600; line-height: 1;
                      font-variant-numeric: tabular-nums; color: var(--ds-text); min-width: 3ch; }
  .td-overall-value.is-empty { color: var(--ds-faint); }
  .td-overall-caption { font-size: var(--fs-12); color: var(--ds-muted); }

  .td-bar { position: relative; height: 8px; margin-top: var(--sp-2); border-radius: var(--r-full);
            background: var(--ds-border); overflow: hidden; }
  .td-bar.thin { height: 4px; margin-top: 6px; }
  .td-bar-fill { position: absolute; inset: 0 auto 0 0; border-radius: inherit;
                 background: var(--ds-faint); transition: width 600ms ease, background-color 300ms ease; }
  .td-bar-fill[data-tone="green"] { background: var(--ds-success); }
  .td-bar-fill[data-tone="yellow"] { background: var(--ds-warning); }
  .td-bar-fill[data-tone="red"] { background: var(--ds-danger); }

  .td-signals { list-style: none; margin: var(--sp-4) 0 0; padding: 0;
                display: flex; flex-direction: column; gap: var(--sp-3); }
  .td-signal-row { display: flex; align-items: baseline; justify-content: space-between; gap: var(--sp-2); }
  .td-signal-name { font-size: 13px; color: var(--ds-text); }
  .td-signal-weight { margin-left: 6px; font-size: 11px; color: var(--ds-faint); }
  .td-signal-value { font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums;
                     color: var(--ds-text); white-space: nowrap; }
  .td-signal-value.is-empty { font-weight: 400; color: var(--ds-muted); }

  .td-legend { margin: 0; padding: var(--sp-3) var(--sp-4) var(--sp-4); border-top: 1px solid var(--ds-border);
               font-size: 11px; line-height: 1.6; color: var(--ds-muted); }
  .td-legend b { font-weight: 600; }
  .td-legend .g { color: var(--ds-success); }
  .td-legend .y { color: var(--ds-warning); }
  .td-legend .r { color: var(--ds-danger); }
  .td-empty { padding: var(--sp-3) 0; color: var(--ds-muted); font-size: var(--fs-14); }

  @media (max-width: 900px) {
    .td-panel { position: fixed; top: calc(56px + var(--banner-offset)); right: 0; bottom: 0;
                width: min(340px, 100%); z-index: 31; box-shadow: var(--shadow); }
  }
  @media (prefers-reduced-motion: reduce) {
    .td-bar-fill { transition: none; }
  }
`;

function ScoreBar({ score, tone, thin = false, label }) {
  const value = percent(score);
  return (
    <div
      className={`td-bar ${thin ? "thin" : ""}`}
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={value ?? undefined}
      aria-valuetext={value === null ? "No score" : `${value}%`}
    >
      <div className="td-bar-fill" data-tone={tone} style={{ width: `${value ?? 0}%` }} />
    </div>
  );
}

ScoreBar.propTypes = {
  score: PropTypes.number,
  tone: PropTypes.string.isRequired,
  thin: PropTypes.bool,
  label: PropTypes.string.isRequired,
};

export function TrustCard({ member, summary, isSelf }) {
  const dashboard = summary?.trust_dashboard;
  const badge = trustBadge(summary, member);
  const overall = percent(dashboard?.overall);
  const name = member.name || "Unknown";
  return (
    <li className="td-card" data-testid={`trust-card-${member.member_id}`}>
      <div className="td-card-top">
        <span className="td-name">
          {name}
          {isSelf && <span className="td-you"> (you)</span>}
        </span>
        <span
          className={`pill ${badge.pill}`}
          data-badge={badge.key}
          data-testid={`trust-badge-${member.member_id}`}
        >
          {badge.label}
        </span>
      </div>
      <div className="td-overall">
        <span
          className={`td-overall-value ${overall === null ? "is-empty" : ""}`}
          data-testid={`trust-overall-${member.member_id}`}
        >
          {overall === null ? "—" : overall}
        </span>
        <span className="td-overall-caption">
          {overall === null ? "Overall trust" : "/ 100 overall trust"}
        </span>
      </div>
      <ScoreBar
        score={dashboard?.overall}
        tone={badge.key}
        label={`${name} overall trust`}
      />
      <ul className="td-signals">
        {TRUST_SIGNALS.map(({ key, label }) => {
          const signal = dashboard?.signals?.[key];
          const score = signal?.available ? signal.score : null;
          const value = percent(score);
          const weight = percent(signal?.weight);
          return (
            <li key={key} data-testid={`trust-signal-${member.member_id}-${key}`}>
              <div className="td-signal-row">
                <span className="td-signal-name">
                  {label}
                  {weight !== null && <span className="td-signal-weight">weight {weight}%</span>}
                </span>
                <span className={`td-signal-value ${value === null ? "is-empty" : ""}`}>
                  {value === null ? unavailableText(key, summary) : `${value}%`}
                </span>
              </div>
              <ScoreBar score={score} tone={scoreTone(score)} thin label={`${name} ${label}`} />
            </li>
          );
        })}
      </ul>
    </li>
  );
}

TrustCard.propTypes = {
  member: PropTypes.shape({
    member_id: PropTypes.string.isRequired,
    name: PropTypes.string,
  }).isRequired,
  summary: PropTypes.object,
  isSelf: PropTypes.bool,
};

export default function TrustDashboard({ members, monitoring, selfMemberId, open = true, onClose }) {
  const ordered = [
    ...members.filter(member => member.member_id === selfMemberId),
    ...members.filter(member => member.member_id !== selfMemberId),
  ];
  return (
    <aside id="td-panel" className="td-panel" hidden={!open} aria-label="Trust dashboard">
      <style>{trustDashboardStyles}</style>
      <div className="td-head">
        <h2><ShieldIcon size={18} /> Trust</h2>
        {onClose && (
          <button
            type="button"
            className="btn-icon btn-icon-sm"
            aria-label="Close trust dashboard"
            onClick={onClose}
          >
            <CloseIcon size={16} />
          </button>
        )}
      </div>
      <ul className="td-list">
        {ordered.length === 0 && <li className="td-empty">Waiting for the room…</li>}
        {ordered.map(member => (
          <TrustCard
            key={member.member_id}
            member={member}
            summary={monitoring[member.member_id]}
            isSelf={member.member_id === selfMemberId}
          />
        ))}
      </ul>
      <p className="td-legend">
        <b className="g">Green</b> verified · <b className="y">Yellow</b> uncertain ·{" "}
        <b className="r">Red</b> high risk. Overall = weighted average of available scores.
      </p>
    </aside>
  );
}

TrustDashboard.propTypes = {
  members: PropTypes.arrayOf(PropTypes.object).isRequired,
  monitoring: PropTypes.object.isRequired,
  selfMemberId: PropTypes.string,
  open: PropTypes.bool,
  onClose: PropTypes.func,
};
