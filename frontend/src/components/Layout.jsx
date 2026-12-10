import { Link, NavLink, Outlet } from "react-router-dom";

export const DISCLAIMER =
  "CardioLens is a research prototype, not a medical device. It shows potential ECG patterns found by a computer " +
  "model, not diagnoses, and a result without findings never means your heart is healthy. In an emergency, call " +
  "112 (or 108 for an ambulance in India) immediately.";

export default function Layout() {
  const nav = ({ isActive }) =>
    `px-3 py-2 rounded-md text-sm font-medium ${isActive ? "bg-brand-100 text-brand-900" : "text-slate-600 hover:bg-slate-100"}`;
  return (
    <div className="min-h-screen flex flex-col">
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-4 h-16 flex items-center justify-between">
          <Link to="/" className="flex items-center gap-2 font-semibold text-brand-900 text-lg">
            <svg aria-hidden="true" viewBox="0 0 24 24" className="w-6 h-6 text-brand-600" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M2 12h4l2-6 4 12 2-6h8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            CardioLens
            <span className="ml-2 text-xs font-medium px-2 py-0.5 rounded bg-amber-100 text-amber-800">research prototype</span>
          </Link>
          <nav className="flex gap-1" aria-label="Main">
            <NavLink to="/" end className={nav}>Home</NavLink>
            <NavLink to="/upload" className={nav}>Analyse an ECG</NavLink>
          </nav>
        </div>
      </header>
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-8">
        <Outlet />
      </main>
      <footer className="border-t border-slate-200 bg-white">
        <p className="max-w-6xl mx-auto px-4 py-4 text-xs text-slate-500">{DISCLAIMER}</p>
      </footer>
    </div>
  );
}
