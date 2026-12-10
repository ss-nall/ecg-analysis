// Thin client for the FastAPI backend. Errors carry the server's "detail" message.
async function call(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

export const api = {
  info: () => call("/api/models/info"),
  health: () => call("/api/ecg/health"),
  upload: (file) => {
    const fd = new FormData();
    fd.append("file", file);
    return call("/api/ecg/upload", { method: "POST", body: fd });
  },
  triage: (symptoms) => call("/api/ecg/triage", json({ symptoms })),
  analyze: (body) => call("/api/ecg/analyze", json(body)),
  results: (id) => call(`/api/ecg/results/${id}`),
  fileUrl: (id, name) => `/api/ecg/files/${id}/${name}`,
  reportUrl: (id) => `/api/ecg/report/${id}`,
};

function json(body) {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}
