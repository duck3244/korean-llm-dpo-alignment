import { NavLink, Route, Routes, Navigate } from "react-router-dom";
import TrainPage from "./pages/TrainPage";
import ChatPage from "./pages/ChatPage";
import EvalPage from "./pages/EvalPage";

export default function App() {
  return (
    <>
      <nav className="nav">
        <strong style={{ marginRight: "auto" }}>Korean LLM DPO Alignment</strong>
        <NavLink to="/train" className={({ isActive }) => (isActive ? "active" : "")}>학습</NavLink>
        <NavLink to="/chat" className={({ isActive }) => (isActive ? "active" : "")}>대화</NavLink>
        <NavLink to="/eval" className={({ isActive }) => (isActive ? "active" : "")}>평가</NavLink>
      </nav>
      <div className="container">
        <Routes>
          <Route path="/" element={<Navigate to="/train" />} />
          <Route path="/train" element={<TrainPage />} />
          <Route path="/chat" element={<ChatPage />} />
          <Route path="/eval" element={<EvalPage />} />
        </Routes>
      </div>
    </>
  );
}
