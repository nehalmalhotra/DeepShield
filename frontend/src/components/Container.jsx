import PropTypes from "prop-types";
import styles from "./Container.module.css";

const Container = ({ className = "" }) => {
  return (
    <section className={[styles.container, className].join(" ")}>
      <div className={styles.container2}>
        <div className={styles.container3}>
          <div className={styles.containerInner}>
            <div className={styles.textParent}>
              <div className={styles.text} />
              <div className={styles.text2} />
              <div className={styles.text3} />
            </div>
          </div>
          <div className={styles.buttonParent}>
            <div className={styles.deepshieldSecurityTerminal}>
              DeepShield Security Terminal
            </div>
          </div>
        </div>
        <div className={styles.container4}>
          <div className={styles.container5} />
          <div className={styles.text5}>
            <div className={styles.live}>Live</div>
          </div>
        </div>
      </div>
      <div className={styles.container6}>
        <div className={styles.buttonParent}>
          <div className={styles.button}>
            <div className={styles.threatMonitorWrapper}>
              <div className={styles.threatMonitor}>THREAT MONITOR</div>
            </div>
            <div className={styles.container7} />
          </div>
          <div className={styles.button2}>
            <div className={styles.activeThreats}>ACTIVE THREATS</div>
          </div>
        </div>
        <div className={styles.button3}>
          <div className={styles.activeThreats}>ANALYTICS</div>
        </div>
      </div>
      <div className={styles.container8}>
        <div className={styles.container9}>
          <div className={styles.container10}>
            <div className={styles.container11}>
              <div className={styles.paragraph}>
                <div className={styles.live}>Shield Rating</div>
              </div>
              <div className={styles.paragraph2}>
                <div className={styles.emptyValue}>
                  <span className={styles.span}>98.8</span>
                  <span className={styles.span2}>%</span>
                </div>
              </div>
            </div>
            <div className={styles.container12}>
              <div className={styles.text6}>
                <div className={styles.textWrapper}>
                  <div className={styles.text7} />
                </div>
                <div className={styles.threatsDetected}>Threats Detected</div>
              </div>
              <div className={styles.text8}>
                <div className={styles.textWrapper}>
                  <div className={styles.text9} />
                </div>
                <div className={styles.threatsBlocked}>Threats Blocked</div>
              </div>
            </div>
          </div>
          <div className={styles.minilinechart}>
            <img className={styles.vectorIcon} alt="" src="/Vector.svg" />
            <div className={styles.frameParent}>
              <div className={styles.frameGroup}>
                <div className={styles.valueOneParent}>
                  <div className={styles.valueOne}>49</div>
                  <div className={styles.valueOne}>28</div>
                  <div className={styles.valueThree}>6</div>
                </div>
                <div className={styles.vectorWrapper}>
                  <img
                    className={styles.vectorIcon2}
                    alt=""
                    src="/Vector.svg"
                  />
                </div>
              </div>
              <div className={styles.vectorContainer}>
                <img className={styles.vectorIcon3} alt="" src="/Vector.svg" />
              </div>
              <div className={styles.vectorContainer}>
                <img className={styles.vectorIcon3} alt="" src="/Vector.svg" />
              </div>
              <div className={styles.vectorWrapper}>
                <img className={styles.vectorIcon3} alt="" src="/Vector.svg" />
              </div>
              <div className={styles.frameWrapper}>
                <div className={styles.vectorParent}>
                  <img
                    className={styles.vectorIcon6}
                    alt=""
                    src="/Vector1.svg"
                  />
                  <img
                    className={styles.vectorIcon7}
                    alt=""
                    src="/Vector1.svg"
                  />
                </div>
              </div>
            </div>
            <div className={styles.vectorGroup}>
              <img className={styles.vectorIcon8} alt="" src="/Vector2.svg" />
              <img className={styles.vectorIcon9} alt="" src="/Vector3.svg" />
            </div>
            <div className={styles.verticalGuides}>
              <div className={styles.innerGuides}>
                <img
                  className={styles.vectorIcon10}
                  alt=""
                  src="/Vector2.svg"
                />
                <img
                  className={styles.vectorIcon11}
                  alt=""
                  src="/Vector4.svg"
                />
              </div>
              <img className={styles.vectorIcon8} alt="" src="/Vector2.svg" />
            </div>
            <div className={styles.legendItems}>
              <div className={styles.legendEntries}>
                <div className={styles.firstEntry}>
                  <div className={styles.legendValueOne}>00:00</div>
                </div>
                <div className={styles.secondEntry}>
                  <div className={styles.legendValueOne}>06:00</div>
                </div>
                <div className={styles.thirdEntry}>
                  <div className={styles.legendValueThree}>12:00</div>
                </div>
                <div className={styles.legendValueFour}>18:00</div>
                <div className={styles.legendValueFive}>23:00</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};

Container.propTypes = {
  className: PropTypes.string,
};

export default Container;
