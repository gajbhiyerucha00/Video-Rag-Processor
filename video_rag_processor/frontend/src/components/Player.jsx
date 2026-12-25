import { forwardRef, useImperativeHandle, useRef, useState } from "react";
import { fmt } from "../api.js";

// Exposes seek(seconds) to the parent. Invalid or out-of-range times are rejected, not guessed.
const Player = forwardRef(function Player({ video }, ref) {
  const el = useRef();
  const [err, setErr] = useState("");
  useImperativeHandle(ref, () => ({
    seek(t) {
      const v = el.current;
      if (!v || !Number.isFinite(t) || t < 0) return setErr("That timestamp is not valid.");
      if (Number.isFinite(v.duration) && t > v.duration) return setErr(`${fmt(t)} is past the end of the video (${fmt(v.duration)}).`);
      setErr(""); v.currentTime = t; v.play().catch(() => {});
    },
  }));
  return (
    <div className="player">
      <video key={video.id} ref={el} src={video.url} controls preload="metadata"
        onError={() => setErr("The video file could not be loaded. It may be missing on the server.")} />
      {err && <p className="note err">{err}</p>}
    </div>
  );
});
export default Player;
