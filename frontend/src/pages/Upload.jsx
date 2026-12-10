import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api.js";
import UrgencyBanner from "../components/UrgencyBanner.jsx";

const ACCEPT = ["image/png", "image/jpeg", "application/pdf"];

export default function Upload() {
  const nav = useNavigate();
  const input = useRef(null);
  const [symptomList, setSymptomList] = useState({});
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [uploaded, setUploaded] = useState(null);
  const [symptoms, setSymptoms] = useState([]);
  const [age, setAge] = useState("");
  const [sex, setSex] = useState("");
  const [page, setPage] = useState("");
  const [triage, setTriage] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [drag, setDrag] = useState(false);

  useEffect(() => { api.info().then((i) => setSymptomList(i.symptoms)).catch((e) => setError(`Service unavailable: ${e.message}`)); }, []);
  // emergency symptoms are checked immediately, before and independently of any AI analysis
  useEffect(() => { api.triage(symptoms).then((t) => setTriage(t.level ? t : null)).catch(() => {}); }, [symptoms]);

  async function choose(f) {
    setError(null); setUploaded(null);
    if (!f) return;
    if (!ACCEPT.includes(f.type)) { setError("Please choose a JPG, PNG or PDF file."); return; }
    if (f.size > 15 * 2 ** 20) { setError("The file is larger than 15 MB."); return; }
    setFile(f);
    setPreview(f.type === "application/pdf" ? null : URL.createObjectURL(f));
    setBusy(true);
    try { setUploaded(await api.upload(f)); } catch (e) { setError(e.message); } finally { setBusy(false); }
  }

  async function start() {
    setBusy(true); setError(null);
    try {
      await api.analyze({ analysis_id: uploaded.analysis_id, symptoms, age: age === "" ? null : Number(age),
                          sex: sex || null, page: page || null });
      nav(`/analysis/${uploaded.analysis_id}`);
    } catch (e) { setError(e.message); setBusy(false); }
  }

  const toggle = (k) => setSymptoms((s) => (s.includes(k) ? s.filter((x) => x !== k) : [...s, k]));

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold text-brand-900">Analyse an ECG</h1>
      {triage && <UrgencyBanner urgency={triage} />}
      <div className="grid lg:grid-cols-2 gap-6">
        <section className="space-y-4">
          <div
            role="button" tabIndex={0} aria-label="Choose or drop an ECG image or PDF"
            onClick={() => input.current.click()}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0]); }}
            className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer bg-white focus:outline-none focus:ring-2 focus:ring-brand-600 ${drag ? "border-brand-600 bg-brand-50" : "border-slate-300"}`}>
            <p className="font-medium">Drop an ECG here, or click to choose a file</p>
            <p className="text-sm text-slate-500 mt-1">JPG, PNG or PDF, up to 15 MB</p>
            <input ref={input} type="file" accept=".png,.jpg,.jpeg,.pdf" className="hidden" onChange={(e) => choose(e.target.files[0])} />
          </div>
          {(preview || uploaded) && (
            <figure className="bg-white border border-slate-200 rounded-lg p-2">
              <img src={preview ?? api.fileUrl(uploaded.analysis_id, "original.png")} alt="Preview of the uploaded ECG" className="w-full rounded" />
              <figcaption className="text-xs text-slate-500 mt-1">{file?.name}</figcaption>
            </figure>
          )}
          {uploaded?.quality_warnings?.length > 0 && (
            <ul className="bg-amber-50 border border-amber-200 rounded-md p-3 text-sm text-amber-900 list-disc ml-0 pl-8">
              {uploaded.quality_warnings.map((w) => <li key={w}>{w}</li>)}
            </ul>
          )}
          {uploaded && uploaded.quality_warnings.length === 0 && (
            <p className="text-sm text-emerald-700">Upload accepted. The full image check runs during the analysis.</p>
          )}
          <details className="text-sm text-slate-600 bg-white border border-slate-200 rounded-md p-3">
            <summary className="cursor-pointer font-medium">Supported ECGs</summary>
            <ul className="list-disc ml-5 mt-2 space-y-1">
              <li>Standard 12-lead paper ECGs with the red/pink grid: 3x4 (+ rhythm strip), 6x2, 12x1, or 6x1 pages.</li>
              <li>Printouts, PDFs, scans, or a straight, well-lit phone photo of the whole page.</li>
              <li>Not supported: black-and-white binarised scans, photos of monitors, single-lead strips.</li>
            </ul>
          </details>
        </section>
        <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
          <fieldset>
            <legend className="font-medium">Do you have any of these symptoms now?</legend>
            <div className="mt-2 grid sm:grid-cols-2 gap-2">
              {Object.entries(symptomList).map(([k, label]) => (
                <label key={k} className="flex gap-2 items-start text-sm">
                  <input type="checkbox" className="mt-1" checked={symptoms.includes(k)} onChange={() => toggle(k)} />
                  {label}
                </label>
              ))}
            </div>
          </fieldset>
          <div className="grid sm:grid-cols-3 gap-3 text-sm">
            <label className="flex flex-col gap-1">Age (optional)
              <input type="number" min="0" max="120" value={age} onChange={(e) => setAge(e.target.value)} className="border border-slate-300 rounded px-2 py-1.5" />
            </label>
            <label className="flex flex-col gap-1">Sex (optional)
              <select value={sex} onChange={(e) => setSex(e.target.value)} className="border border-slate-300 rounded px-2 py-1.5">
                <option value="">Not given</option><option value="female">Female</option><option value="male">Male</option>
              </select>
            </label>
            <label className="flex flex-col gap-1">6-lead page shows
              <select value={page} onChange={(e) => setPage(e.target.value)} className="border border-slate-300 rounded px-2 py-1.5">
                <option value="">Not a 6-lead page</option><option value="limb">Limb leads</option><option value="chest">Chest leads</option>
              </select>
            </label>
          </div>
          <p className="text-xs text-slate-500">Age and sex refine the measurements; they are not stored in logs.</p>
          {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
          <button disabled={!uploaded || busy} onClick={start}
            className="w-full bg-brand-600 hover:bg-brand-700 disabled:bg-slate-300 text-white font-medium py-2.5 rounded-md focus:outline-none focus:ring-2 focus:ring-brand-600 focus:ring-offset-2">
            {busy ? "Please wait…" : "Start analysis"}
          </button>
        </section>
      </div>
    </div>
  );
}
