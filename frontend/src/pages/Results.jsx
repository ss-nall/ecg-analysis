import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api.js";
import UrgencyBanner from "../components/UrgencyBanner.jsx";

const pct = (x) => `${Math.round(x * 100)}%`;
const STATUS_COLOR = { within: "text-slate-700", below: "text-amber-800", above: "text-amber-800", markedly_above: "text-red-700", unreliable: "text-slate-400" };

function Figure({ id, name, alt, caption }) {
  return (
    <figure className="bg-white border border-slate-200 rounded-lg p-2">
      <img src={api.fileUrl(id, name)} alt={alt} className="w-full rounded" loading="lazy" />
      {caption && <figcaption className="text-xs text-slate-500 mt-1 px-1">{caption}</figcaption>}
    </figure>
  );
}

export default function Results() {
  const { id } = useParams();
  const [st, setSt] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api.results(id).then(setSt).catch((e) => setError(e.message)); }, [id]);

  if (error) return <p role="alert" className="text-red-700">{error}</p>;
  if (!st) return <p>Loading…</p>;
  if (!["complete", "not_assessed", "error"].includes(st.status)) return <p>The analysis is still running. <Link className="underline" to={`/analysis/${id}`}>See progress</Link></p>;
  const r = st.result || {};
  const it = r.interpretation, a = r.assessment, files = st.files || [];
  const assessed = st.status === "complete";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-2xl font-semibold text-brand-900">ECG analysis results</h1>
        <div className="flex gap-2">
          <Link to={`/report/${id}`} className="px-4 py-2 rounded-md bg-brand-600 hover:bg-brand-700 text-white text-sm font-medium">Report</Link>
          <Link to="/upload" className="px-4 py-2 rounded-md border border-slate-300 text-sm">New analysis</Link>
        </div>
      </div>
      <UrgencyBanner urgency={r.urgency} />

      <section className="bg-white border border-slate-200 rounded-xl p-5">
        {assessed ? (
          <>
            <h2 className="text-xl font-semibold">{it.headline}</h2>
            <p className="mt-2 text-slate-700">{it.summary}</p>
            {r.notice && <p className="mt-3 text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded p-2">{r.notice}</p>}
          </>
        ) : (
          <>
            <h2 className="text-xl font-semibold">This ECG could not be assessed</h2>
            <p className="mt-2 text-slate-700">{st.reason}</p>
            <p className="mt-2 text-sm text-slate-500">No interpretation is shown, because an unreliable one could mislead. Have the ECG read by a clinician, or try a clearer image.</p>
          </>
        )}
      </section>

      {assessed && it.findings.length > 0 && (
        <section className="space-y-3">
          <h2 className="text-lg font-semibold">Potential findings</h2>
          {it.findings.map((f) => (
            <article key={f.code} className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex flex-wrap justify-between gap-2">
                <h3 className="font-semibold">{f.title}</h3>
                <span className="text-sm text-slate-600">model probability {pct(f.probability)}</span>
              </div>
              <div className="mt-2 h-2 bg-slate-100 rounded relative" aria-hidden="true">
                <div className="h-2 bg-brand-600 rounded" style={{ width: pct(f.probability) }} />
                <div className="absolute top-[-3px] h-3.5 w-0.5 bg-slate-500" style={{ left: pct(f.threshold) }} title="decision threshold" />
              </div>
              <p className="mt-3 text-sm">{f.explanation}</p>
              <p className="mt-2 text-sm text-slate-600"><b>What it does not mean:</b> {f.not_meaning}</p>
              {files.includes(`saliency_${f.code.toLowerCase()}.png`) && (
                <details className="mt-3">
                  <summary className="text-sm cursor-pointer text-brand-700">Where the model looked</summary>
                  <Figure id={id} name={`saliency_${f.code.toLowerCase()}.png`} alt={`Attribution map for ${f.title}`}
                    caption="Shading shows which parts of the signal most influenced the model. It is not proof that the region is abnormal." />
                </details>
              )}
            </article>
          ))}
        </section>
      )}

      {assessed && a && (
        <section className="bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-lg font-semibold">How sure is the model?</h2>
          <p className="text-sm mt-2">
            Uncertainty score <b>{a.uncertainty.toFixed(2)}</b>
            {a.abstain ? " — this ECG is among the cases the model finds hardest, so treat the result as 'cannot assess reliably'."
                       : " — within the range where the model usually answers."}
          </p>
          <table className="mt-3 text-sm w-full max-w-lg">
            <thead><tr className="text-left text-slate-500"><th className="py-1">Category</th><th>Probability</th><th>Threshold</th></tr></thead>
            <tbody>
              {Object.entries(a.probabilities).map(([c, p]) => (
                <tr key={c} className="border-t border-slate-100"><td className="py-1">{c}</td><td>{pct(p)}</td><td>{pct(a.thresholds[c])}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {it?.measurements?.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 overflow-x-auto">
          <h2 className="text-lg font-semibold">ECG measurements</h2>
          <table className="mt-3 text-sm w-full">
            <thead><tr className="text-left text-slate-500"><th className="py-1">Measurement</th><th>Value</th><th>Usual range</th><th>Note</th></tr></thead>
            <tbody>
              {it.measurements.filter((m) => m.key !== "flags").map((m) => (
                <tr key={m.key} className="border-t border-slate-100 align-top">
                  <td className="py-1.5 pr-3">{m.label}</td>
                  <td className="pr-3">{m.value === null ? "—" : `${m.value} ${m.unit}`}</td>
                  <td className="pr-3 text-slate-500">{m.reference}</td>
                  <td className={STATUS_COLOR[m.status]}>{m.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <section className="grid lg:grid-cols-2 gap-4">
        {files.includes("original.png") && <Figure id={id} name="original.png" alt="Uploaded ECG" caption="Original image" />}
        {files.includes("leads.png") && <Figure id={id} name="leads.png" alt="Corrected ECG with detected lead boxes" caption={`Detected leads (layout ${r.digitization?.layout ?? "?"}, ${r.digitization?.leads_reconstructed ?? 0} of 12 reconstructed)`} />}
        {files.includes("waveforms.png") && <div className="lg:col-span-2"><Figure id={id} name="waveforms.png" alt="Reconstructed 12-lead waveforms" caption="Reconstructed waveforms. Leads that could not be traced reliably are left empty, never invented." /></div>}
      </section>

      <section className="bg-white border border-slate-200 rounded-xl p-5 text-sm space-y-2">
        <h2 className="text-lg font-semibold">Recommended next steps</h2>
        <p>{r.urgency?.advice}</p>
        <p>Download the report and show it, with the original ECG, to a qualified clinician. Do not change any treatment based on this result.</p>
        {it && <p className="text-xs text-slate-500">{it.review_status}</p>}
      </section>
    </div>
  );
}
