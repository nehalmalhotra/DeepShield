import { useEffect } from "react";
import { useNavigate } from "react-router-dom";

import { SESSION_EXPIRED_EVENT, SESSION_EXPIRED_MESSAGE } from "../utils/session";

/** Sends the user to /login, with a notice, when authFetch sees a 401. */
export default function SessionExpiryRedirect() {
  const navigate = useNavigate();

  useEffect(() => {
    const onExpired = () => {
      navigate("/login", { replace: true, state: { notice: SESSION_EXPIRED_MESSAGE } });
    };
    window.addEventListener(SESSION_EXPIRED_EVENT, onExpired);
    return () => window.removeEventListener(SESSION_EXPIRED_EVENT, onExpired);
  }, [navigate]);

  return null;
}
