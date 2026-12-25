// All backend calls live here. Normalizers accept common alias field names so small
// differences in the Phase 8 response shape do not break the UI.
export const BASE = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
export const ALLOWED = [".mp4", ".mov", ".mkv", ".avi", ".webm"];
export const MAX_MB = Number(import.meta.env.VITE_MAX_UPLOAD_MB || 500);

async function req(path, opts = {}) {
  let r;
  try { r = await fetch(BASE + path, opts); }
  catch { throw new Error(`Cannot reach the backend at ${BASE}. Is it running?`); }
  if (!r.ok) {
    let d = "";
    try { const j = await r.json(); d = j.detail?.message || j.detail || j.message || ""; } catch { /* not JSON */ }
    throw new Error(`${r.status} ${typeof d === "string" ? d : JSON.stringify(d)}`.trim());
  }
  return r.json();
}

export const timeToSec = (v) => {
  if (typeof v === "number") return Number.isFinite(v) && v >= 0 ? v : null;
  if (typeof v !== "string") return null;
  const p = v.trim().split(":").map(Number);
  if (!p.length || p.length > 3 || p.some((x) => !Number.isFinite(x) || x < 0)) return null;
  return p.reduce((a, x) => a * 60 + x, 0);
};
export const fmt = (s) => {
  if (!Number.isFinite(s)) return "--:--";
  const t = Math.floor(s), h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), x = t % 60;
  const two = (n) => String(n).padStart(2, "0");
  return h ? `${h}:${two(m)}:${two(x)}` : `${two(m)}:${two(x)}`;
};

export const normVideo = (v) => ({
  id: v.video_id ?? v.id,
  name: v.filename ?? v.original_filename ?? v.name ?? v.video_id ?? v.id,
  status: v.status ?? "uploaded",
  type: v.video_type ?? v.type ?? "",
  duration: v.duration_sec ?? v.metadata?.duration_sec ?? null,
  size: v.size_bytes ?? v.size ?? null,
  error: v.error ?? v.error_message ?? null,
  stages: v.stages ?? v.stage_status ?? null,
  url: v.video_url ?? `${BASE}/videos/${v.video_id ?? v.id}/file`,
  thumb: v.thumbnail_url ?? `${BASE}/videos/${v.video_id ?? v.id}/thumbnail`,
});

export const normSegment = (s, i) => {
  const start = timeToSec(s.start_sec ?? s.start_time ?? s.start ?? s.start_timestamp);
  const end = timeToSec(s.end_sec ?? s.end_time ?? s.end ?? s.end_timestamp);
  return {
    id: s.segment_id ?? `S${i + 1}`, videoId: s.video_id, start, end: end ?? start,
    score: s.score ?? s.relevance ?? s.confidence ?? null,
    modalities: s.modalities ?? (s.modality ? [s.modality] : []),
    transcript: s.transcript_text ?? s.transcript ?? s.text ?? "",
    ocr: s.ocr_text ?? "", events: s.events ?? [], objects: s.objects ?? [],
    evidence: s.evidence ?? [],
  };
};

export const normAnswer = (r) => ({
  status: r.status ?? "ok",
  answer: r.answer ?? "",
  segments: (r.segments ?? r.results ?? r.evidence_segments ?? []).map(normSegment),
  warnings: r.warnings ?? [],
  toolsUsed: r.tools_used ?? [],
  toolsSkipped: r.tools_skipped ?? [],
  queryType: r.query_type ?? r.classification ?? null,
  mock: Boolean(r.backend?.mock),
  grounded: r.grounded,
  raw: r,
});

export const api = {
  health: () => req("/health"),
  listVideos: async () => {
    const d = await req("/videos");
    return (Array.isArray(d) ? d : d.videos ?? []).map(normVideo);
  },
  getVideo: async (id) => normVideo(await req(`/videos/${encodeURIComponent(id)}`)),
  process: (id, force = false) =>
    req(`/videos/${encodeURIComponent(id)}/process${force ? "?force=true" : ""}`, { method: "POST" }),
  ask: async (query, videoId) =>
    normAnswer(await req("/ask", jsonBody({ query, video_id: videoId }))),
  search: async (query, videoId) =>
    normAnswer(await req("/search", jsonBody({ query, video_id: videoId }))),
  upload(file, videoType, onProgress) {
    return new Promise((resolve, reject) => {
      const fd = new FormData();
      fd.append("file", file);
      if (videoType) fd.append("video_type", videoType);
      const x = new XMLHttpRequest();
      x.open("POST", BASE + "/upload");
      x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      x.onerror = () => reject(new Error(`Cannot reach the backend at ${BASE}.`));
      x.onload = () => {
        let j = {};
        try { j = JSON.parse(x.responseText); } catch { /* ignore */ }
        if (x.status >= 200 && x.status < 300) resolve(normVideo(j.video ?? j));
        else reject(new Error(`${x.status} ${j.detail?.message || j.detail || "Upload rejected"}`));
      };
      x.send(fd);
    });
  },
};
const jsonBody = (b) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });