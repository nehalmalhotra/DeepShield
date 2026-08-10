import { Routes, Route } from "react-router-dom";

import Homepage from "./pages/Homepage";
import AboutPage from "./pages/AboutPage";
import HowItWorks from "./pages/HowItWorks";
import LoginPage from "./pages/LoginPage";
import VerificationPage from "./pages/VerificationPage";
import ProfilePage from "./pages/ProfilePage";

function App() {
  return (
    <Routes>
      <Route path="/" element={<Homepage />} />
      <Route path="/about" element={<AboutPage />} />
      <Route path="/how-it-works" element={<HowItWorks />} />
      <Route path="/login" element={<LoginPage />} />
      <Route path="/verify" element={<VerificationPage />} />
      <Route path="/profile" element={<ProfilePage />} />
    </Routes>
  );
}

export default App;