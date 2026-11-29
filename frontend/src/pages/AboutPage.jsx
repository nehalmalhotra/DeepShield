import { Link } from "react-router-dom";
import NavBar from "../components/NavBar";
import styles from "./ContentPage.module.css";
import {
  AlertIcon, ArrowRightIcon, CpuIcon, LockIcon, ShieldIcon, UserIcon, ScanFaceIcon,
} from "../components/icons";

const INCIDENTS = [
  {
    when: "February 2024 · Hong Kong",
    figure: "HK$200 million",
    text: "A finance worker at a multinational company was deceived into authorizing a transfer after criminals used deepfake video to impersonate senior executives during a live video conference.",
  },
  {
    when: "March 2025 · Singapore",
    figure: "USD $499,000",
    text: "A similar deepfake-based attack on a corporate target resulted in significant financial losses, confirming the escalation of live video impersonation as an active threat vector.",
  },
];

const VALUES = [
  {
    icon: LockIcon,
    title: "Privacy first",
    text: "Raw frames and landmarks are not retained. A successful enrollment keeps only the face template needed for future authentication.",
  },
  {
    icon: CpuIcon,
    title: "AI transparency",
    text: "Every verification result comes from explicit, inspectable signals, so a decision can always be explained.",
  },
  {
    icon: UserIcon,
    title: "Human-centred",
    text: "Technology should serve people. Our interfaces are designed for clarity, not complexity.",
  },
  {
    icon: ScanFaceIcon,
    title: "Relentless accuracy",
    text: "We hold ourselves to high detection standards and measure every model before it reaches a call.",
  },
];

export default function AboutPage() {
  return (
    <div className={styles.page}>
      <NavBar />

      {/* Hero */}
      <header className={`${styles.wrap} ${styles.hero}`}>
        <span className={`pill pill-accent ${styles.eyebrow}`}>Our story</span>
        <h1>Defending truth in a synthetic age</h1>
        <p className={styles.lead}>
          DeepShield was built by a team of AI researchers, former intelligence officers, and
          security engineers with one mission: to make synthetic media manipulation detectable
          in real time, at scale, for everyone.
        </p>
      </header>

      {/* The threat */}
      <section className={`${styles.wrap} ${styles.section}`}>
        <h2>Securing identity in the age of synthetic media</h2>
        <div className={styles.prose}>
          <p>
            As video communication becomes the backbone of modern business, finance, and remote
            interaction, a critical vulnerability has emerged — one that existing platforms were
            never designed to address. AI-generated deepfake technology now makes it possible to
            synthetically impersonate any individual in a live video call with alarming realism,
            and no trusted mechanism exists to detect it in real time.
          </p>
          <p><strong>The consequences are no longer theoretical.</strong></p>
        </div>
        <div className={styles.grid2}>
          {INCIDENTS.map(item => (
            <div key={item.when} className="card">
              <div className={styles.cardHead}>
                <span className={`${styles.iconBox} ${styles.danger}`}><AlertIcon size={20} /></span>
                <span className={styles.cardMeta}>{item.when}</span>
              </div>
              <div className={styles.figure}>{item.figure}</div>
              <div className={styles.figureLabel}>Financial loss</div>
              <p>{item.text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className={`${styles.wrap} ${styles.section}`}>
        <div className={styles.callout}>
          <p>
            These incidents mark a turning point — deepfake-based fraud through live video is an
            active and escalating threat.
          </p>
          <p>DeepShield was built to close this gap.</p>
        </div>
      </section>

      {/* Mission / vision */}
      <section className={`${styles.wrap} ${styles.section}`}>
        <div className={styles.grid2}>
          <div className="card">
            <div className={styles.cardHead}>
              <span className={styles.iconBox}><ShieldIcon size={20} /></span>
              <span className={styles.cardMeta}>Our mission</span>
            </div>
            <h3>Authenticate every identity, in real time.</h3>
            <p>
              To provide a scalable, privacy-aware system that continuously authenticates
              participants in live video calls using physiological signals, facial behavior
              analysis, and identity-anchored verification — making synthetic impersonation
              detectable the moment it occurs.
            </p>
          </div>
          <div className="card">
            <div className={styles.cardHead}>
              <span className={styles.iconBox}><ScanFaceIcon size={20} /></span>
              <span className={styles.cardMeta}>Our vision</span>
            </div>
            <h3>No room for synthetic fraud.</h3>
            <p>
              A future in which every high-stakes video interaction — from remote examinations
              and financial transactions to enterprise conferencing and digital onboarding — is
              protected by robust, continuous identity verification that leaves no room for
              synthetic fraud.
            </p>
          </div>
        </div>
      </section>

      {/* Values */}
      <section className={`${styles.wrap} ${styles.section}`}>
        <h2>Core values</h2>
        <div className={styles.grid2}>
          {VALUES.map(({ title, text, icon }) => {
            const Icon = icon;
            return (
              <div key={title} className="card">
                <div className={styles.cardHead}>
                  <span className={styles.iconBox}><Icon size={20} /></span>
                </div>
                <h3>{title}</h3>
                <p>{text}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* CTA */}
      <section className={styles.wrap}>
        <div className={`card ${styles.cta}`}>
          <h2>Ready to secure your calls?</h2>
          <p>Verify who is on the other side before, and during, every call.</p>
          <div className={styles.ctaButtons}>
            <Link to="/login" className="btn btn-primary btn-lg">
              Get started <ArrowRightIcon size={18} />
            </Link>
            <Link to="/how-it-works" className="btn btn-secondary btn-lg">How it works</Link>
          </div>
        </div>
      </section>
    </div>
  );
}
