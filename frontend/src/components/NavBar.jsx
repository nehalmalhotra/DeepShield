import { useState, useEffect, useCallback } from "react";
import { Link, useLocation } from "react-router-dom";
import styles from "./NavBar.module.css";
import logoVideo from "../../HackProof (1).mp4";

const MiniAvatar = () => (
  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" style={{ display: "block" }}>
    <circle cx="12" cy="8" r="5" fill="rgba(0,188,212,.6)"/>
    <path d="M4 22c0-4.42 3.58-8 8-8s8 3.58 8 8" fill="rgba(0,188,212,.35)"/>
  </svg>
);

function NavBar() {
  const location = useLocation();
  const [isLoggedIn, setIsLoggedIn] = useState(() => (
    !!localStorage.getItem("ds_user") && !!localStorage.getItem("ds_token")
  ));

  const syncAuth = useCallback(() => {
    setIsLoggedIn(
      !!localStorage.getItem("ds_user") && !!localStorage.getItem("ds_token")
    );
  }, []);

  useEffect(() => {
    // Re-check on route change
    syncAuth();
  }, [location, syncAuth]);

  useEffect(() => {
    // Listen for custom auth event and cross-tab storage event
    window.addEventListener("ds-auth-changed", syncAuth);
    window.addEventListener("storage", syncAuth);
    return () => {
      window.removeEventListener("ds-auth-changed", syncAuth);
      window.removeEventListener("storage", syncAuth);
    };
  }, [syncAuth]);

  const isActive = (path) => location.pathname === path;

  return (
    <div className={styles.navbar}>

      {/* LEFT: LOGO */}
      <div className={styles.logoSection}>
        <video className={styles.logo} autoPlay muted loop playsInline aria-hidden="true">
          <source src={logoVideo} type="video/mp4" />
        </video>
        <span className={styles.brand}>DeepShield</span>
      </div>

      {/* CENTER: LINKS */}
      <div className={styles.links}>
        <Link to="/" className={isActive("/") ? styles.active : styles.link}>
          Home
        </Link>

        <Link to="/about" className={isActive("/about") ? styles.active : styles.link}>
          About Us
        </Link>

        <Link to="/how-it-works" className={isActive("/how-it-works") ? styles.active : styles.link}>
          How It Works
        </Link>
      </div>

      {/* RIGHT: BUTTON */}
      {isLoggedIn ? (
        <Link to="/profile" className={styles.loginBtn} style={{ display: "inline-flex", alignItems: "center", gap: "8px" }}>
          <MiniAvatar />
          Profile
        </Link>
      ) : (
        <Link to="/login" className={styles.loginBtn}>
          Log In
        </Link>
      )}

    </div>
  );
}

export default NavBar;
