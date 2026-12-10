const STYLE = {
  emergency: "bg-red-50 border-red-600 text-red-900",
  prompt: "bg-amber-50 border-amber-500 text-amber-900",
  routine: "bg-sky-50 border-sky-600 text-sky-900",
};
const TITLE = { emergency: "Seek emergency care now", prompt: "See a doctor soon", routine: "Discuss with your doctor" };

export default function UrgencyBanner({ urgency }) {
  if (!urgency || !urgency.level) return null;
  return (
    <section role={urgency.level === "emergency" ? "alert" : "status"}
      className={`border-l-4 rounded-md p-4 ${STYLE[urgency.level]}`}>
      <h2 className="font-semibold text-lg">{TITLE[urgency.level]}</h2>
      <p className="mt-1">{urgency.advice}</p>
      <p className="mt-2 text-sm opacity-90">{urgency.no_reassurance}</p>
      {urgency.rules_fired?.length > 0 && (
        <details className="mt-2 text-sm">
          <summary className="cursor-pointer">Why this guidance</summary>
          <ul className="list-disc ml-5 mt-1">
            {urgency.rules_fired.map((r) => <li key={r.id}><b>{r.description}.</b> {r.rationale}</li>)}
          </ul>
          <p className="mt-1 italic">{urgency.review_status}</p>
        </details>
      )}
    </section>
  );
}
