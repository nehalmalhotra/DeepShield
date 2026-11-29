import { Routes, Route } from "react-router-dom";

import Homepage from "./pages/Homepage";
import AboutPage from "./pages/AboutPage";
import HowItWorks from "./pages/HowItWorks";
import LoginPage from "./pages/LoginPage";
import VerificationPage from "./pages/VerificationPage";
import ProfilePage from "./pages/ProfilePage";
import CallJoinPage from "./pages/CallJoinPage";
import CallRoomPage from "./pages/CallRoomPage";
import TestModeBanner from "./components/TestModeBanner";

function App() {
  return (
    <>
      <TestModeBanner />
      <Routes>
        <Route path="/" element={<Homepage />} />
        <Route path="/about" element={<AboutPage />} />
        <Route path="/how-it-works" element={<HowItWorks />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/verify" element={<VerificationPage />} />
        <Route path="/profile" element={<ProfilePage />} />
        <Route path="/call/join" element={<CallJoinPage />} />
        <Route path="/call/room/:roomId" element={<CallRoomPage />} />
      </Routes>
    </>
  );
}

export default App;
