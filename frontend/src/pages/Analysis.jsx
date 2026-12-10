import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api.js";

const STAGES = [
  ["symptom_triage", "Symptom check (no AI)"],
  ["digitization", "Image correction, lead detection and signal reconstruction"],
  ["assessment", "Signal cleaning, measurements, prediction and quality checks"],
  ["explanation", "Explanation of flagged findings"],
  ["interpretation", "Clinical interpretation"],
  ["urgency", "Guidance"],
];
const DONE = ["complete", "not_assessed", "error"];

export default function Analysis() {
  const { id } = useParams();
  const nav = useNavigate();
  const [st, setSt] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        const s = await api.results(id);
        if (stop) return;
        setSt(s);
        if (["complete", "not_assessed"].includes(s.status)) nav(`/results/${id}`, { replace: true });
        else if (!DONE.includes(s.status)) setTimeout(tick, 800);
      } catch (e) { if (!stop) setError(e.message); }
    };
    tick();
    return () => { stop = true; };
  }, [id, nav]);

  async function retry() {
    setError(null);
    try { await api.analyze({ analysis_id: id }); setSt(null); window.location.reload(); } catch (e) { setError(e.message); }
  }

  const stageState = (key) => {
    const s = st?.stages?.find((x) => x.stage === key);
    if (s) return s.status;
    return st?.current_stage === key ? "running" : "pending";
  };
  const icon = { ok: "✓", error: "✕", running: "…", pending: "·" };
  const color = { ok: "text-emerald-700", error: "text-red-700", running: "text-brand-600 animate-pulse", pending: "text-slate-400" };

  return (
    <div className="max-w-2xl space-y-6">
      <h1 className="text-2xl font-semibold text-brand-900">Analysing the ECG</h1>
      <ol className="bg-white border border-slate-200 rounded-xl divide-y divide-slate-100" aria-live="polite">
        {STAGES.map(([k, label]) => {
          const s = stageState(k);
          return (
            <li key={k} className="flex items-center gap-3 px-4 py-3">
              <span aria-hidden="true" className={`w-5 text-center font-bold ${color[s]}`}>{icon[s]}</span>
              <span className={s === "pending" ? "text-slate-400" : ""}>{label}</span>
              <span className="sr-only">{s}</span>
            </li>
          );
        })}
      </ol>
      {(st?.status === "error" || error) && (
        <div role="alert" className="bg-red-50 border border-red-200 rounded-md p-4 text-red-900">
          <p className="font-medium">The analysis could not be completed.</p>
          <p className="text-sm mt-1">{error || st?.reason}</p>
          <div className="mt-3 flex gap-3">
            <button onClick={retry} className="px-4 py-2 rounded-md bg-red-700 text-white text-sm">Retry</button>
            <Link to="/upload" className="px-4 py-2 rounded-md border border-red-300 text-sm">Upload a different image</Link>
          </div>
        </div>
      )}
    </div>
  );
}
