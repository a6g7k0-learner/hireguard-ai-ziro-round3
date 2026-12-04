"""ILLUSTRATIVE scenario simulator. Weights are hand-set heuristics, NOT trained or calibrated on real outcomes."""
from __future__ import annotations
import math
import pandas as pd

DEMAND = {"Low": -0.5, "Medium": 0.2, "High": 0.9}
RETENTION = {"No indication": 0.0, "Verbal signals": 0.6, "Formal counter-offer received": 1.6}
DISCLAIMER = ("Illustrative heuristic for what-if discussion only. It is not a scientifically calibrated probability and has not been "
              "validated against real counter-offer outcomes.")


def simulate(current_ctc: float, offered_ctc: float, role_demand: str, notice_days: int, competing_offer: bool,
             salary_concern: bool, retention_indication: str) -> dict:
    if current_ctc <= 0 or offered_ctc <= 0:
        raise ValueError("CTC values must be positive")
    if role_demand not in DEMAND or retention_indication not in RETENTION:
        raise ValueError("unknown role_demand or retention_indication")
    hike = (offered_ctc - current_ctc) / current_ctc * 100
    contrib = [("Baseline", -1.4), (f"Role demand: {role_demand}", DEMAND[role_demand]),
               (f"Notice period {notice_days}d (more time for the employer to react)", 0.012 * (notice_days - 30)),
               (f"Salary hike {hike:.0f}% (higher hike lowers counter-offer pull)", -0.03 * (hike - 25)),
               ("Competing offer present", 0.7 if competing_offer else 0.0), ("Salary concern raised", 0.5 if salary_concern else 0.0),
               (f"Current-employer signals: {retention_indication}", RETENTION[retention_indication])]
    z = sum(c for _, c in contrib)
    p = 1 / (1 + math.exp(-z))
    band = "High" if p >= 0.6 else "Medium" if p >= 0.35 else "Low"
    rec = {"High": "Treat a counter-offer as likely: hold a call within 24h, loop in the hiring manager and HR, highlight growth and team, and agree a clear decision timeline. Do not promise compensation.",
           "Medium": "Counter-offer is plausible: stay in weekly contact, offer a manager conversation, and prepare HR talking points in advance.",
           "Low": "Counter-offer looks less likely: keep regular onboarding communication and a peer introduction."}[band]
    return {"likelihood": round(p, 3), "band": band, "hike_pct": round(hike, 1), "drivers": [{"factor": f, "logit_contribution": round(c, 2)} for f, c in contrib],
            "suggested_response": rec, "disclaimer": DISCLAIMER}


def compare(scenarios: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, kw in scenarios.items():
        r = simulate(**kw)
        rows.append({"scenario": name, "likelihood": r["likelihood"], "band": r["band"], "hike_pct": r["hike_pct"]})
    return pd.DataFrame(rows)
