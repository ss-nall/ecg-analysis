import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api.js";

export default function Report() {
  const { id } = useParams();
  const [st, setSt] = useState(null);
  useEffect(() => { api.results(id).then(setSt).catch(() => setSt({ status: "error" })); }, [id]);
  const ready = st && ["complete", "not_assessed"].includes(st.status);
  return (
    <div className="max-w-2xl space-y-5">
      <h1 className="text-2xl font-semibold text-brand-900">Analysis report</h1>
      <p className="text-slate-700">
        The report lists the potential findings, measurements, model uncertainty, limitations, guidance and the medical
        disclaimer, with the reconstructed ECG. It is meant to be shown to a clinician, not used on its own.
      </p>
      {ready ? (
        <a href={api.reportUrl(id)} className="inline-block bg-brand-600 hover:bg-brand-700 text-white font-medium px-5 py-2.5 rounded-md">Download PDF report</a>
      ) : (
        <p className="text-slate-500">{st ? "The analysis has not finished." : "Loading…"}</p>
      )}
      <p><Link to={`/results/${id}`} className="text-brand-700 underline">Back to the results</Link></p>
    </div>
  );
}
