import { Link } from "react-router-dom";
import NavBar from "../components/NavBar";
import styles from "./ContentPage.module.css";
import {
  ActivityIcon, ArrowRightIcon, EyeIcon, HeartPulseIcon, LockIcon,
} from "../components/icons";

const LAYERS = [
  {
    icon: LockIcon,
    num: "Layer 1",
    title: "Identity-anchored registration",
    subtitle: "Phone OTP and liveness verification",
    text: "To ensure that no fraudulent baseline can be established at enrollment, registration is secured through phone OTP authentication, binding every user profile to a verified phone number. Liveness challenges are presented randomly during enrollment, preventing the use of pre-recorded or synthetic video to create a baseline. The result is a chain of trust from verified identity to enrolled profile to live call verification.",
  },
  {
    icon: EyeIcon,
    num: "Layer 2",
    title: "Facial behavior analysis",
    subtitle: "Continuous micro-expression profiling",
    text: "DeepShield monitors a range of behavioral signals that distinguish a live human from a synthetic video. Eye blink patterns and head pose and movement are analyzed continuously, and inconsistencies — subtle delays or unnatural motion — are flagged as anomalies. These cues are extracted using facial geometry estimation across a set of distinct facial ratios, enabling real-time behavioral profiling.",
  },
  {
    icon: ActivityIcon,
    num: "Layer 3",
    title: "Personalized baseline profiling",
    subtitle: "Individual-specific anomaly detection",
    text: "Unlike generic deepfake classifiers trained on shared datasets, DeepShield builds a behavioral baseline for each individual user. During a live call, the incoming video is compared against that individual-specific baseline, and anomalies are flagged only when there is a significant deviation from that person's own recorded patterns. This makes DeepShield more resistant to novel deepfake variants that generic models may miss.",
  },
  {
    icon: HeartPulseIcon,
    num: "Layer 4",
    title: "Physiological signals and lip-sync",
    subtitle: "Remote photoplethysmography (rPPG)",
    soon: true,
    text: "rPPG detects subtle color variations in facial skin caused by blood flow beneath the surface. These micro-fluctuations encode a person's pulse rhythm and are very hard for deepfake video to replicate convincingly. Together with checking that lip movement matches the audio, this will add an independent indicator of biological presence.",
  },
];

export default function HowItWorks() {
  return (
    <div className={styles.page}>
      <NavBar />

      <header className={`${styles.wrap} ${styles.hero}`}>
        <span className={`pill pill-accent ${styles.eyebrow}`}>Multi-layer detection</span>
        <h1>How DeepShield works</h1>
        <p className={styles.lead}>
          DeepShield does not rely on a single point of verification. It runs a continuous,
          multi-layered check throughout a live call, analyzing each participant across several
          independent signals at the same time.
        </p>
      </header>

      <section className={`${styles.wrap} ${styles.section}`}>
        <h2>The detection pipeline</h2>
        <ol className={styles.layers}>
          {LAYERS.map(({ title, subtitle, text, num, soon, icon }) => {
            const Icon = icon;
            return (
              <li key={title} className={`card ${styles.layer} ${soon ? styles.soon : ""}`}>
                <span className={`${styles.iconBox} ${soon ? styles.muted : ""}`}><Icon size={20} /></span>
                <div>
                  <div className={styles.cardHead} style={{ marginBottom: 4 }}>
                    <span className={styles.cardMeta}>{num}</span>
                    {soon && <span className="pill pill-neutral pill-plain">Coming soon</span>}
                  </div>
                  <h3>{title}</h3>
                  <div className={styles.layerSub}>{subtitle}</div>
                  <p>{text}</p>
                </div>
              </li>
            );
          })}
        </ol>
      </section>

      <section className={styles.wrap}>
        <div className={`card ${styles.cta}`}>
          <h2>See it on a real call</h2>
          <p>Sign in, enroll once, and join a call where every participant is verified.</p>
          <div className={styles.ctaButtons}>
            <Link to="/login" className="btn btn-primary btn-lg">
              Get started <ArrowRightIcon size={18} />
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
