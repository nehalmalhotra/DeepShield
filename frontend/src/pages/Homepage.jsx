import Container from "../components/Container";
import styles from "./Homepage.module.css";
import NavBar from "../components/NavBar";
import { useRef, useEffect } from "react";

function useFadeIn() {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([entry]) => { if (entry.isIntersecting) { el.classList.add(styles.visible); obs.disconnect(); } },
      { threshold: 0.1 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);
  return ref;
}

function FadeIn({ children, delay = 0 }) {
  const ref = useFadeIn();
  return (
    <div ref={ref} className={styles.fadeIn} style={{ transitionDelay: `${delay}ms` }}>
      {children}
    </div>
  );
}

const Homepage = () => {
  return (
    <div className={styles.homepage}>

      <NavBar />

      <div className={styles.homepage3} />
      <div className={styles.homepage4} />

      <div className={styles.homepage5}>
      <FadeIn>
        <section className={styles.homepageInner}>
          <div className={styles.containerParent}>
            <div className={styles.container}>
              <div className={styles.heading1}>
                <div className={styles.text}>
                  <div className={styles.secureYour}>Secure Your</div>
                </div>
                <div className={styles.text2}>
                  <div className={styles.digitalWorld}>Digital World</div>
                </div>
              </div>
            </div>

            <div className={styles.illustrationArea}>
              <div className={styles.container2} />
            </div>

            <div className={styles.heroDescription}>
              <div className={styles.advancedAiPoweredProtection}>
                Advanced AI-powered protection that monitors, analyzes, and
                defends your systems in real-time — 24 / 7.
              </div>
            </div>
          </div>
        </section>
      </FadeIn>
      </div>
      <FadeIn delay={150}>
      <div className={styles.terminalWrapper}>
        <Container />
      </div>
      </FadeIn>
      <FadeIn delay={250}>
      <div className={styles.featureCardsWrapper}>
        <div className={styles.featureCards}>
          <div className={styles.text3}>
            <div className={styles.realTimeMonitoring}>Real-time Monitoring</div>
          </div>
          <div className={styles.text3}>
            <div className={styles.zeroTrustArchitecture}>Zero-Trust Architecture</div>
          </div>
          <div className={styles.text3}>
            <div className={styles.realTimeMonitoring}>AI Threat Detection</div>
          </div>
          <div className={styles.text3}>
            <div className={styles.realTimeMonitoring}>256-bit Encryption</div>
          </div>
        </div>
      </div>
      </FadeIn>

    </div>
  );
};
export default Homepage;