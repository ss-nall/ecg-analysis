import { Link } from "react-router-dom";
import { DISCLAIMER } from "../components/Layout.jsx";

const STEPS = [
  ["Image correction", "Straightens, de-skews and evens the lighting of a photo, scan or PDF of a 12-lead ECG."],
  ["Lead detection", "Finds the grid, the layout and the twelve leads."],
  ["Signal reconstruction", "Rebuilds each lead as a numerical waveform in millivolts; unreadable parts stay missing."],
  ["Pattern detection", "Estimates five broad categories: normal, infarction, ST/T change, conduction and hypertrophy."],
  ["Uncertainty", "Says when it is unsure, when the input is unusual, or when the ECG cannot be assessed."],
  ["Explanation and guidance", "Shows where the model looked and gives cautious next-step guidance."],
];

export default function Home() {
  return (
    <div className="space-y-10">
      <section className="bg-white rounded-xl border border-slate-200 p-8">
        <h1 className="text-3xl font-semibold text-brand-900">ECG image analysis, with its uncertainty shown</h1>
        <p className="mt-3 text-slate-600 max-w-3xl">
          CardioLens reads a picture or PDF of a 12-lead ECG, rebuilds the signals and flags potential patterns, with
          plain-language explanations and an honest measure of how sure it is.
        </p>
        <Link to="/upload" className="inline-block mt-6 bg-brand-600 hover:bg-brand-700 text-white font-medium px-5 py-2.5 rounded-md focus:outline-none focus:ring-2 focus:ring-brand-600 focus:ring-offset-2">
          Analyse an ECG
        </Link>
      </section>
      <section>
        <h2 className="text-xl font-semibold mb-4">What it does</h2>
        <ol className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {STEPS.map(([t, d], i) => (
            <li key={t} className="bg-white rounded-lg border border-slate-200 p-4">
              <span className="text-xs font-semibold text-brand-600">STEP {i + 1}</span>
              <h3 className="font-medium mt-1">{t}</h3>
              <p className="text-sm text-slate-600 mt-1">{d}</p>
            </li>
          ))}
        </ol>
      </section>
      <section className="bg-amber-50 border border-amber-200 rounded-lg p-5 text-amber-900">
        <h2 className="font-semibold">Medical disclaimer</h2>
        <p className="mt-1 text-sm">{DISCLAIMER}</p>
      </section>
    </div>
  );
}
