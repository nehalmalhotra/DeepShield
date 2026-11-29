import { Link } from "react-router-dom";
import NavBar from "../components/NavBar";
import styles from "./Homepage.module.css";
import {
  ActivityIcon, ArrowRightIcon, CpuIcon, EyeIcon, HeartPulseIcon, LockIcon,
  ScanFaceIcon, ShieldIcon, VideoIcon,
} from "../components/icons";

const STEPS = [
  {
    icon: LockIcon,
    title: "Sign in",
    text: "Your phone number and a one-time code. No passwords to leak.",
  },
  {
    icon: ScanFaceIcon,
    title: "Enroll once",
    text: "Give consent, follow a few dots with your eyes and complete short action prompts.",
  },
  {
    icon: VideoIcon,
    title: "Join a verified call",
    text: "A quick gaze check and face match before every call, with live checks during it.",
  },
];

const CHECKS = [
  {
    icon: ScanFaceIcon,
    title: "Face match",
    text: "Each participant is matched against the face template stored at enrollment.",
  },
  {
    icon: EyeIcon,
    title: "Liveness challenges",
    text: "Randomised gaze targets and action prompts that a replayed video cannot answer.",
  },
  {
    icon: ActivityIcon,
    title: "Behaviour baseline",
    text: "Blink, head-pose and expression patterns compared with your own past sessions.",
  },
  {
    icon: CpuIcon,
    title: "Deepfake model",
    text: "A visual deepfake detector samples the video stream during the call.",
  },
  {
    icon: HeartPulseIcon,
    title: "rPPG and lip-sync",
    text: "Pulse-from-video and audio/lip consistency checks.",
    soon: true,
  },
];

const Homepage = () => (
  <div className={styles.page}>
    <NavBar />

    <main>
      {/* Hero */}
      <section className={styles.hero}>
        <span className={`pill pill-accent ${styles.eyebrow}`}>Identity-verified video calls</span>
        <h1 className={styles.title}>Know who is really on the call.</h1>
        <p className={styles.lead}>
          DeepShield checks every participant with face matching, liveness challenges and
          behaviour monitoring, before and during the call.
        </p>
        <div className={styles.ctas}>
          <Link to="/login" className="btn btn-primary btn-lg">
            Get started <ArrowRightIcon size={18} />
          </Link>
          <Link to="/how-it-works" className="btn btn-secondary btn-lg">
            How it works
          </Link>
        </div>
      </section>

      {/* How it works */}
      <section className={styles.section} aria-labelledby="home-steps">
        <h2 id="home-steps" className={styles.sectionTitle}>How it works</h2>
        <ol className={styles.steps}>
          {STEPS.map(({ title, text, icon }, i) => {
            const Icon = icon;
            return (
            <li key={title} className={`card ${styles.step}`}>
              <div className={styles.stepHead}>
                <span className={styles.iconBox}><Icon size={20} /></span>
                <span className={styles.stepNum}>Step {i + 1}</span>
              </div>
              <h3>{title}</h3>
              <p>{text}</p>
            </li>
            );
          })}
        </ol>
      </section>

      {/* What we check */}
      <section className={styles.section} aria-labelledby="home-checks">
        <h2 id="home-checks" className={styles.sectionTitle}>What we check</h2>
        <div className={styles.checks}>
          {CHECKS.map(({ title, text, soon, icon }) => {
            const Icon = icon;
            return (
            <div key={title} className={`card ${styles.check} ${soon ? styles.soon : ""}`}>
              <div className={styles.checkHead}>
                <span className={styles.iconBox}><Icon size={20} /></span>
                {soon && <span className="pill pill-neutral pill-plain">Coming soon</span>}
              </div>
              <h3>{title}</h3>
              <p>{text}</p>
            </div>
            );
          })}
        </div>
      </section>
    </main>

    <footer className={styles.footer}>
      <div className={styles.footerBrand}>
        <span className={styles.footerMark}><ShieldIcon size={14} strokeWidth={2} /></span>
        DeepShield
      </div>
      <nav className={styles.footerLinks} aria-label="Footer">
        <Link to="/about">About</Link>
        <Link to="/how-it-works">How it works</Link>
        <Link to="/login">Log in</Link>
      </nav>
    </footer>
  </div>
);

export default Homepage;
