import { useRef, useState } from "react";
import { ALLOWED, MAX_MB, api, fmt } from "../api.js";

function Upload({ onDone }) {
  const [type, setType] = useState("");
  const [pct, setPct] = useState(null);
  const [msg, setMsg] = useState({ kind: "", text: "" });
  const input = useRef();

  async function send(file) {
    if (!file) return;
    const ext = "." + file.name.split(".").pop().toLowerCase();
    if (!ALLOWED.includes(ext)) return setMsg({ kind: "err", text: `Unsupported format ${ext}. Use ${ALLOWED.join(", ")}.` });
    if (file.size > MAX_MB * 1048576) return setMsg({ kind: "err", text: `File is ${(file.size / 1048576).toFixed(0)} MB; the limit is ${MAX_MB} MB.` });
    setMsg({ kind: "", text: "" }); setPct(0);
    try {
      const v = await api.upload(file, type, setPct);
      setMsg({ kind: "ok", text: `Uploaded ${v.name}. Processing starts next.` });
      if (v.status === "uploaded") await api.process(v.id).catch(() => {});
      onDone();
    } catch (e) { setMsg({ kind: "err", text: e.message }); }
    finally { setPct(null); if (input.current) input.current.value = ""; }
  }

  return (
    <section className="card upload"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => { e.preventDefault(); send(e.dataTransfer.files[0]); }}>
      <h2>Upload a video</h2>
      <p className="muted">Drop a file here or choose one. {ALLOWED.join(" ")} up to {MAX_MB} MB.</p>
      <div className="row">
        <select value={type} onChange={(e) => setType(e.target.value)} aria-label="Video type">
          <option value="">Detect type automatically</option>
          <option value="lecture">Lecture</option>
          <option value="cctv">CCTV</option>
        </select>
        <input ref={input} type="file" accept={ALLOWED.join(",")} onChange={(e) => send(e.target.files[0])} disabled={pct !== null} />
      </div>
      {pct !== null && <div className="bar"><i style={{ width: `${Math.round(pct * 100)}%` }} /><span>{Math.round(pct * 100)}%</span></div>}
      {msg.text && <p className={`note ${msg.kind}`}>{msg.text}</p>}
    </section>
  );
}

function VideoCard({ v, onOpen, onChanged }) {
  const [thumbOk, setThumbOk] = useState(true);
  const ready = v.status === "completed";
  return (
    <article className="vcard">
      <div className="thumb">{thumbOk ? <img src={v.thumb} alt="" onError={() => setThumbOk(false)} /> : <span>No preview</span>}</div>
      <div className="meta">
        <strong title={v.name}>{v.name}</strong>
        <span className={`pill ${v.status}`}>{v.status}</span>
        <span className="muted">{[v.type, v.duration && fmt(v.duration), v.size && `${(v.size / 1048576).toFixed(1)} MB`].filter(Boolean).join(" · ")}</span>
        {v.error && <span className="note err">{v.error}</span>}
        <div className="row">
          <button disabled={!ready} onClick={() => onOpen(v.id)}>{ready ? "Ask this video" : "Not ready"}</button>
          {v.status === "failed" && <button className="ghost" onClick={() => api.process(v.id, true).then(onChanged)}>Retry</button>}
        </div>
      </div>
    </article>
  );
}

export default function Dashboard({ videos, loading, onOpen, onChanged }) {
  const done = videos.filter((v) => v.status === "completed").length;
  return (
    <main className="dash">
      <section className="intro">
        <h2>Search inside your videos by what is said, shown or happening.</h2>
        <p className="muted">{videos.length} videos · {done} ready · {videos.length - done} in progress or failed</p>
      </section>
      <Upload onDone={onChanged} />
      <section>
        <h2>Library</h2>
        {loading ? <p className="muted">Loading…</p> : !videos.length
          ? <p className="muted">No videos yet. Upload a lecture or CCTV clip to begin.</p>
          : <div className="grid">{videos.map((v) => <VideoCard key={v.id} v={v} onOpen={onOpen} onChanged={onChanged} />)}</div>}
      </section>
    </main>
  );
}
