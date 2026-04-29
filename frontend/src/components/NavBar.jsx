import { Link, useLocation } from "react-router-dom";
import styles from "./NavBar.module.css";
import logoVideo from "../../HackProof (1).mp4";

function NavBar() {
  const location = useLocation();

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
      <Link to="/login" className={styles.loginBtn}>
        Log In
      </Link>

    </div>
  );
}

export default NavBar;