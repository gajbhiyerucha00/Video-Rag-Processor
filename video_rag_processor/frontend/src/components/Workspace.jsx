import { useRef } from "react";
import Player from "./Player.jsx";
import Chat from "./Chat.jsx";

export default function Workspace({ videos, selected, onSelect }) {
  const player = useRef();
  const ready = videos.filter((v) => v.status === "completed");
  return (
    <main className="work">
      <div className="pick">
        <label>Video{" "}
          <select value={selected?.id ?? ""} onChange={(e) => onSelect(e.target.value || null)}>
            <option value="">Choose a processed video…</option>
            {ready.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
          </select>
        </label>
      </div>
      {!selected
        ? <p className="muted">{ready.length ? "Choose a video to start asking questions." : "No processed videos yet. Upload one from the dashboard."}</p>
        : <div className="split"><Player ref={player} video={selected} /><Chat video={selected} onSeek={(t) => player.current?.seek(t)} /></div>}
    </main>
  );
}
