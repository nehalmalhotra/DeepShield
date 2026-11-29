import { useState, useEffect, useCallback } from "react";
import { Link, useLocation } from "react-router-dom";
import styles from "./NavBar.module.css";
import { ShieldIcon, UserIcon } from "./icons";

function NavBar() {
  const location = useLocation();
  // Read on every render: a route change re-renders via useLocation, and an
  // auth event bumps authVersion to force a re-render.
  const [, setAuthVersion] = useState(0);
  const isLoggedIn = (
    !!localStorage.getItem("ds_user") && !!localStorage.getItem("ds_token")
  );

  const syncAuth = useCallback(() => setAuthVersion(v => v + 1), []);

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
    <nav className={styles.navbar} aria-label="Main">

      {/* LEFT: LOGO */}
      <div className={styles.logoSection}>
        <span className={styles.logo}><ShieldIcon size={18} strokeWidth={2} /></span>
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
        <Link to="/profile" className={styles.loginBtn}>
          <UserIcon size={16} />
          Profile
        </Link>
      ) : (
        <Link to="/login" className={`${styles.loginBtn} ${styles.loginPrimary}`}>
          Log In
        </Link>
      )}

    </nav>
  );
}

export default NavBar;
