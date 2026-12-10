"""Regenerate docs/clinical_content.md from src/clinical (the code is the source of truth)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clinical.interpretation import (CATEGORY_INFO, CONTENT_VERSION, DISCLAIMER, MEASUREMENTS, NO_REASSURANCE,
                                         REVIEW_STATUS as IRS, SOURCES)
from src.clinical.urgency_rules import ADVICE, REVIEW_STATUS, RULES, RULES_VERSION, SYMPTOMS

L = ["# Clinical content and urgency rules\n",
     f"> **Review status:** {IRS} Urgency rules: {REVIEW_STATUS}\n>\n> Generated from `src/clinical/interpretation.py` "
     f"(content {CONTENT_VERSION}) and `src/clinical/urgency_rules.py` (rules {RULES_VERSION}); edit the code, not this "
     "file. Regenerate: see the end of this page.\n",
     "No qualified cardiologist has reviewed this content. Everything below is a working assumption drafted from the "
     "cited guidelines and general emergency-care advice, written to be conservative (escalate when unsure, never "
     "reassure). It must be reviewed and signed off before any use with patients; the review packet is "
     "`docs/review_packet/`.\n",
     "## Fixed safety statements\n",
     f"* **Disclaimer (every output):** {DISCLAIMER}\n* **No reassurance (every output):** {NO_REASSURANCE}\n",
     "## Diagnostic categories\n\n| Code | Shown as | Explanation | What it does not mean | Sources |\n|---|---|---|---|---|"]
L += [f"| {c} | {i['title']} | {i['explanation']} | {i['not_meaning']} | {', '.join(i['sources'])} |" for c, i in CATEGORY_INFO.items()]
L.append("\n## Measurement reference ranges (adults)\n\n| Measurement | Usual range | Outside the range | Source |\n|---|---|---|---|")
for key, label, unit, lo, hi, below, above, src in MEASUREMENTS:
    hi_t = ", ".join(f"{k or 'sex unknown'} {v}" for k, v in hi.items()) if isinstance(hi, dict) else hi
    L.append(f"| {label} (`{key}`) | {'' if lo is None else str(lo) + ' to '}{hi_t} {unit} | "
             f"{'below: ' + below + '; ' if below else ''}above: {above} | {src} |")
L.append("\nA measurement that cannot be made reliably (flagged by `src/features/ecg_measurements.py`) is shown as "
         "\"not measured reliably\", never estimated. Paediatric ranges differ and are not supported.\n")
L.append("## Urgency levels\n\n| Level | Advice shown |\n|---|---|")
L += [f"| {k} | {v} |" for k, v in ADVICE.items()]
L.append("\nThere is no \"all clear\" level. Emergency symptoms are triaged *before* any AI processing (`symptom_triage`, "
         "`POST /api/ecg/triage`), and a negative model result never lowers the level symptoms set.\n")
L.append("## Symptoms asked\n\n| Key | Shown as | Level on its own |\n|---|---|---|")
L += [f"| `{k}` | {lab} | {lvl} |" for k, (lab, lvl) in SYMPTOMS.items()]
L.append("\n## Rules (highest level that fires wins)\n\n| Id | Level | When | Rationale | Basis |\n|---|---|---|---|---|")
L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in RULES]
L.append("\n## Sources\n")
L += [f"* **{k}**: {v}" for k, v in SOURCES.items()]
L.append("\n## Known limitations of the rules\n\n"
         "* Thresholds such as heart rate < 40 / > 150 bpm and the choice of `prompt` for ST/T changes are assumptions, "
         "not validated cut-offs.\n"
         "* The model's five categories are broad: an acute ST-elevation infarction and an old infarct both fall under MI, "
         "and the model cannot tell them apart. This is why MI with any cardiac symptom escalates to emergency.\n"
         "* Symptoms are self-reported and the list is short; atypical presentations (women, older people, people with "
         "diabetes) may not be captured.\n"
         "* Arrhythmias (e.g. atrial fibrillation) are not among the model's categories; only extreme rates are caught.\n\n"
         "Regenerate this file: `python scripts/write_clinical_docs.py`.")
(ROOT / "docs" / "clinical_content.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote docs/clinical_content.md")
