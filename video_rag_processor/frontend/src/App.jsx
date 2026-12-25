import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import Dashboard from "./components/Dashboard.jsx";
import Workspace from "./components/Workspace.jsx";

export default function App() {
  const [view, setView] = useState("dashboard");
  const [videos, setVideos] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    try { setVideos(await api.listVideos()); setError(""); }
    catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }, []);

  useEffect(() => {
    refresh();
    api.health().then(setHealth).catch((e) => setHealth({ status: "down", detail: e.message }));
  }, [refresh]);

  // Poll while anything is still processing.
  const busy = videos.some((v) => ["processing", "uploaded"].includes(v.status));
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, [busy, refresh]);

  const open = (id) => { setSelectedId(id); setView("workspace"); };
  const selected = videos.find((v) => v.id === selectedId) || null;
  const healthy = health?.status === "ok" || health?.status === "healthy";

  return (
    <div className="app">
      <header className="top">
        <h1>Video Search Agent</h1>
        <nav>
          <button className={view === "dashboard" ? "on" : ""} onClick={() => setView("dashboard")}>Dashboard</button>
          <button className={view === "workspace" ? "on" : ""} onClick={() => setView("workspace")}>Ask a video</button>
        </nav>
        <span className={`pill ${healthy ? "good" : health ? "warn" : ""}`} title={health?.detail || ""}>
          {health ? (health.status === "down" ? "backend offline" : `backend ${health.status}`) : "checking…"}
        </span>
      </header>
      {error && <div className="banner err">{error} <button onClick={refresh}>Retry</button></div>}
      {health?.status === "degraded" && (
        <div className="banner warn">Backend is running in degraded mode (e.g. the Phase 7 mock). Answers may be keyword-only.</div>
      )}
      {view === "dashboard"
        ? <Dashboard videos={videos} loading={loading} onOpen={open} onChanged={refresh} />
        : <Workspace videos={videos} selected={selected} onSelect={setSelectedId} onChanged={refresh} />}
    </div>
  );
}
