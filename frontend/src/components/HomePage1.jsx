import PropTypes from "prop-types";
import styles from "./HomePage1.module.css";
import { Link } from "react-router-dom";


const HomePage1 = ({ className = "" }) => {
  return (
        
    <div className={[styles.homepage, className].join(" ")}>
      <div className={styles.container}>
        <img className={styles.containerIcon} alt="" src="/Container.svg" />
        <div className={styles.text}>
          <h3 className={styles.deepshield}>DeepShield</h3>
        </div>
      </div>
      <div className={styles.container2}>
        <div className={styles.buttonWrapper}>
          <div className={styles.button}>
            <div className={styles.homeParent}>
             <Link to="/" className={styles.home}>Home</Link>
              <div className={styles.text2} />
            </div>
          </div>
        </div>
        <div className={styles.buttonContainer}>
          <div className={styles.button2}>
            <Link to="/about" className={styles.about}>About Us</Link>
          </div>
        </div>
        <div className={styles.buttonFrame}>
          <div className={styles.button2}>
            <Link to="/how-it-works" className={styles.howItWorks}>How It Works</Link>
          </div>
        </div>
        <div className={styles.button4}>
          <Link to="/login" className={styles.login}>Log In</Link>
        </div>
      </div>
    </div>
    
  );
};

HomePage1.propTypes = {
  className: PropTypes.string,
};

export default HomePage1;
