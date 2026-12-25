import { Fragment, useState } from "react";
import { api, fmt, timeToSec } from "../api.js";

const CITE = /\[(S\d+)\s+((?:\d{1,2}:)?\d{1,2}:\d{2})(?:\s*[-–]\s*((?:\d{1,2}:)?\d{1,2}:\d{2}))?\]/g;

function AnswerText({ text, onSeek }) {
  const out = []; let last = 0, m;
  CITE.lastIndex = 0;
  while ((m = CITE.exec(text))) {
    out.push(<Fragment key={m.index}>{text.slice(last, m.index)}</Fragment>);
    out.push(<button key={"c" + m.index} className="stamp" onClick={() => onSeek(timeToSec(m[2]))}>{m[1]} {m[2]}{m[3] ? `–${m[3]}` : ""}</button>);
    last = m.index + m[0].length;
  }
  out.push(<Fragment key="end">{text.slice(last)}</Fragment>);
  return <p className="answer">{out}</p>;
}

export function Segments({ segments, onSeek }) {
  if (!segments.length) return null;
  return (
    <ol className="segs">
      {segments.map((s) => (
        <li key={s.id + s.start}>
          <button className="stamp" disabled={s.start == null} onClick={() => onSeek(s.start)}>▶ {fmt(s.start)}–{fmt(s.end)}</button>
          <span className="muted">{s.id}{s.score != null && ` · relevance ${Number(s.score).toFixed(2)}`}{s.modalities.length ? ` · ${s.modalities.join(", ")}` : ""}</span>
          {s.transcript && <blockquote>{s.transcript}</blockquote>}
          {s.ocr && <p><b>On screen:</b> {s.ocr}</p>}
          {s.events.length > 0 && <p><b>Events:</b> {s.events.join("; ")}</p>}
          {s.objects.length > 0 && <p><b>Objects:</b> {s.objects.join(", ")}</p>}
        </li>
      ))}
    </ol>
  );
}

export default function Chat({ video, onSeek }) {
  const [q, setQ] = useState("");
  const [mode, setMode] = useState("ask");
  const [turns, setTurns] = useState([]);
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    const query = q.trim();
    if (!query || busy) return;
    setQ(""); setBusy(true);
    const id = Date.now();
    setTurns((t) => [...t, { id, query, mode }]);
    try {
      const res = await (mode === "ask" ? api.ask : api.search)(query, video.id);
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, res } : x)));
    } catch (err) {
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, error: err.message } : x)));
    } finally { setBusy(false); }
  }

  return (
    <div className="chat">
      <div className="log" aria-live="polite">
        {!turns.length && <p className="muted">Try “What is database normalization?” for a lecture, or “When did cars stop?” for CCTV.</p>}
        {turns.map((t) => (
          <div key={t.id} className="turn">
            <p className="you">{t.query}</p>
            {t.error && <p className="note err">{t.error}</p>}
            {!t.res && !t.error && <p className="muted">Searching…</p>}
            {t.res && (<>
              {t.res.status === "insufficient_evidence" && <p className="note warn">Not enough evidence in this video to answer.</p>}
              {t.res.status === "no_tools_available" && <p className="note warn">No processed data is available for this question yet.</p>}
              {t.res.status === "backend_error" && <p className="note err">The backend could not complete this request.</p>}
              {t.res.answer && <AnswerText text={t.res.answer} onSeek={onSeek} />}
              {t.res.grounded === false && <p className="note warn">Some claims could not be matched to the evidence.</p>}
              {t.res.mock && <p className="note warn">Mock retrieval (Phase 7 not connected).</p>}
              {t.res.warnings.map((w, i) => <p key={i} className="note warn">{String(w)}</p>)}
              {!t.res.segments.length && t.res.status === "ok" && <p className="muted">No matching segments.</p>}
              <Segments segments={t.res.segments} onSeek={onSeek} />
              {(t.res.toolsUsed.length > 0 || t.res.queryType) && (
                <p className="muted small">{t.res.queryType && `Type: ${t.res.queryType}. `}Tools: {t.res.toolsUsed.map((x) => x.name ?? x).join(", ") || "none"}</p>
              )}
            </>)}
          </div>
        ))}
      </div>
      <form onSubmit={submit} className="ask">
        <select value={mode} onChange={(e) => setMode(e.target.value)} aria-label="Mode">
          <option value="ask">Answer</option><option value="search">Search only</option>
        </select>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask about this video…" />
        <button disabled={busy || !q.trim()}>{busy ? "…" : "Send"}</button>
      </form>
    </div>
  );
}
