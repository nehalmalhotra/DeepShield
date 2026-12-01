import { Routes, Route } from "react-router-dom";

import Homepage from "./pages/Homepage";
import AboutPage from "./pages/AboutPage";
import HowItWorks from "./pages/HowItWorks";
import LoginPage from "./pages/LoginPage";
import VerificationPage from "./pages/VerificationPage";
import ProfilePage from "./pages/ProfilePage";
import CallJoinPage from "./pages/CallJoinPage";
import CallRoomPage from "./pages/CallRoomPage";
import GazeCalibrationPage from "./pages/GazeCalibrationPage";
import TestModeBanner from "./components/TestModeBanner";
import SessionExpiryRedirect from "./components/SessionExpiryRedirect";

function App() {
  return (
    <>
      <TestModeBanner />
      <SessionExpiryRedirect />
      <Routes>
        <Route path="/" element={<Homepage />} />
        <Route path="/about" element={<AboutPage />} />
        <Route path="/how-it-works" element={<HowItWorks />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/verify" element={<VerificationPage />} />
        <Route path="/profile" element={<ProfilePage />} />
        <Route path="/call/join" element={<CallJoinPage />} />
        <Route path="/call/room/:roomId" element={<CallRoomPage />} />
        {/* Development builds only; the server also refuses it outside
            APP_ENV=development with GAZE_VERTICAL_MODE=shadow. */}
        {import.meta.env.DEV && (
          <Route path="/dev/gaze-calibration" element={<GazeCalibrationPage />} />
        )}
      </Routes>
    </>
  );
}

export default App;
