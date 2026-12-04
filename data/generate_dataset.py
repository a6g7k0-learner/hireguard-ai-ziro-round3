"""Synthetic Indian-tech post-offer dataset generator.

Design: behavioural traits are sampled FIRST; interactions are rendered from those traits (noisy, partial
expression); the dropout label is drawn from the traits + noise. The label is never an input to the
interactions or to the model features, so there is no target leakage.
"""
from __future__ import annotations
import sys
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from core.trigger_detector import sentiment_score

FIRST = ["Aarav", "Vihaan", "Aditya", "Arjun", "Rohan", "Karthik", "Siddharth", "Ishaan", "Rahul", "Nikhil", "Varun", "Harsh",
         "Ananya", "Diya", "Priya", "Kavya", "Meera", "Sneha", "Riya", "Neha", "Pooja", "Divya", "Lakshmi", "Shruti",
         "Gaurav", "Manoj", "Suresh", "Deepak", "Vikram", "Tarun", "Ayesha", "Fatima", "Imran", "Zoya", "Gurpreet", "Harleen"]
LAST = ["Sharma", "Iyer", "Reddy", "Nair", "Patel", "Gupta", "Menon", "Kulkarni", "Joshi", "Bose", "Das", "Rao", "Singh",
        "Verma", "Chatterjee", "Pillai", "Naidu", "Khan", "Mehta", "Banerjee", "Shetty", "Agarwal", "Desai", "Kapoor"]
# role, department, base CTC (LPA), demand
ROLES = [("Software Engineer", "Engineering", 12, "High"), ("Senior Software Engineer", "Engineering", 24, "High"),
         ("Backend Developer", "Engineering", 14, "High"), ("Frontend Developer", "Engineering", 10, "Medium"),
         ("QA Engineer", "Engineering", 8, "Low"), ("Data Scientist", "Data & AI", 20, "High"),
         ("ML Engineer", "Data & AI", 22, "High"), ("Data Analyst", "Data & AI", 9, "Medium"),
         ("DevOps Engineer", "Infrastructure", 16, "Medium"), ("Cloud Architect", "Infrastructure", 30, "High"),
         ("Product Manager", "Product", 26, "Medium"), ("UI/UX Designer", "Design", 11, "Medium"),
         ("Cybersecurity Analyst", "Security", 15, "High")]
DEMAND_NUM = {"Low": 0, "Medium": 1, "High": 2}
CURRENT_CO = ["Zenith Infosys", "Orbit Digital", "Quanta Labs", "BlueLeaf Tech", "Marlin Software", "Pixelwave", "Apex Cloudworks", "Nimbus Data"]
OFFER_CO = ["Veridian Technologies", "Helix Systems", "Lumina AI Labs", "Stratus Fintech"]
RECRUITERS = [f"REC-{i:02d}" for i in range(1, 9)]
CHANNELS = ["Email", "WhatsApp", "Phone Call", "Microsoft Teams"]

RECRUITER_MSGS = [
    "Hi, sharing your onboarding checklist. Please confirm receipt.",
    "Checking in on your document submission for the joining formalities.",
    "Reminder: please confirm your expected relieving date from your current employer.",
    "Sharing details of this week's pre-onboarding sync. Please let us know if the slot works.",
    "Quick check-in: do you have any questions about the role or the team?",
    "Could you share your joining-day logistics preferences (laptop, location)?",
]
CAND_MSGS = {
    "positive": ["Thanks for the update! Excited to join the team.", "Happy to confirm my joining date. Looking forward to it.",
                 "Great, I will share the documents by tomorrow. Looking forward to starting."],
    "neutral": ["Noted, will get back to you.", "Received your mail. Will review it and revert.", "Okay, thanks."],
    "salary": ["Could you please revise the CTC? The package is lower than I expected.",
               "Is there any flexibility on the fixed component? The offer is below my expectation.",
               "Can we negotiate the package a little? It is lower than what I was hoping for."],
    "competing": ["I have received another offer from a different company with a higher package.",
                  "Another company is offering more than your offer, and I am evaluating it.",
                  "I got an offer from another firm and need to think it through."],
    "counter": ["My current employer has made a counter offer to retain me.",
                "My manager offered a promotion and a raise if I stay."],
    "uncertain": ["I am not sure about the joining date, I might need more time.",
                  "I am having second thoughts and I am confused about whether to join."],
    "negative": ["Honestly I am frustrated with the delay in responses from your team.",
                 "I am disappointed with how slow this process has been and I am worried about the role."],
    "decoy": ["I do not have any other offer, I am committed to joining.", "No, I am not considering any other company. Happy with the offer."],
}


def _sig(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = 1000, seed: int = config.SEED, pending_frac: float = 0.2):
    rng = np.random.default_rng(seed)
    as_of = datetime.strptime(config.AS_OF_DATE, "%Y-%m-%d")
    cands, inters = [], []
    for i in range(1, n + 1):
        cid = f"CAND-{i:04d}"
        first, last = FIRST[rng.integers(len(FIRST))], LAST[rng.integers(len(LAST))]
        role, dept, base, demand = ROLES[rng.integers(len(ROLES))]
        d = DEMAND_NUM[demand]
        exp = int(np.clip(rng.gamma(3, 1.7), 0, 18))
        cur = round(base * (1 + 0.05 * exp) * rng.lognormal(0, 0.15), 2)
        hike = float(np.clip(rng.normal(28, 13), -3, 75))
        off = round(cur * (1 + hike / 100), 2)
        hike = round((off - cur) / cur * 100, 1)
        total = int(rng.choice([30, 60, 90], p=[.25, .45, .30]))
        pending = rng.random() < pending_frac
        if pending:
            elapsed = max(5, int(total * rng.uniform(0.25, 0.8)))
            snapshot = as_of
            acc = snapshot - timedelta(days=elapsed)
            join = acc + timedelta(days=total)
        else:
            elapsed = max(5, int(total * rng.uniform(0.4, 0.8)))
            join = as_of - timedelta(days=int(rng.integers(8, 300)))
            acc = join - timedelta(days=total)
            snapshot = acc + timedelta(days=elapsed)

        # ---- latent behavioural traits (drive BOTH the interactions and the outcome) ----
        competing = rng.random() < _sig(-2.1 + 0.5 * d - 0.05 * (hike - 25))
        salary_c = rng.random() < _sig(-1.6 - 0.07 * (hike - 20))
        counter = rng.random() < (0.08 + 0.05 * (total == 90))
        diseng = float(rng.beta(5, 2) if rng.random() < 0.12 else rng.beta(1.5, 5))
        uncertain = rng.random() < (0.10 + 0.3 * diseng)
        negative = rng.random() < (0.08 + 0.3 * diseng)
        logit = (-3.6 + 2.3 * competing + 1.6 * counter + 3.4 * diseng + 1.0 * salary_c + 1.2 * uncertain
                 + 0.7 * negative - 0.03 * (hike - 25) + 0.3 * d + 0.005 * (total - 60) + rng.normal(0, 0.4))
        dropped = bool(rng.random() < _sig(logit))

        # ---- render interactions from traits ----
        snap_end = snapshot.replace(hour=18, minute=0, second=0)
        W = max(5, (snapshot - acc).days)
        n_threads = int(np.clip(rng.poisson(2.5 + W / 12), 2, 14))
        r = rng.random()
        if r < 0.012:
            n_threads = 0
        elif r < 0.025:
            n_threads = 1
        ghost = diseng > 0.55
        silence_start = W * rng.uniform(0.35, 0.8) if ghost else None
        reply_p = float(np.clip(0.97 - 0.85 * diseng, 0.08, 0.97))
        days = np.sort(rng.uniform(0, W - 0.5, n_threads))
        threads = []
        for dday in days:
            ts = acc.replace(hour=9) + timedelta(days=int(dday), hours=int(rng.integers(0, 9)), minutes=int(rng.integers(0, 60)))
            if ts > snap_end:
                continue
            lat = float(rng.lognormal(np.log(4 + 30 * diseng), 0.6))
            replied = bool(rng.random() < reply_p) and not (ghost and dday > silence_start)
            if ts + timedelta(hours=lat) > snap_end:
                replied = False
            threads.append({"ts": ts, "lat": round(lat, 1), "replied": replied,
                            "channel": str(rng.choice(CHANNELS, p=[.5, .2, .15, .15]))})
        replied_idx = [k for k, t in enumerate(threads) if t["replied"]]
        rng.shuffle(replied_idx)
        events = [k for k, flag, p in [("competing", competing, .85), ("salary", salary_c, .85), ("counter", counter, .8),
                                       ("uncertain", uncertain, .8), ("negative", negative, .8)] if flag and rng.random() < p]
        assign = {}
        for ev in events:
            if replied_idx:
                assign[replied_idx.pop()] = ev
        for k in replied_idx:
            if not competing and rng.random() < 0.08:
                assign[k] = "decoy"
            else:
                assign[k] = "positive" if rng.random() > diseng else "neutral"
        for k, t in enumerate(threads):
            inters.append(dict(candidate_id=cid, timestamp=t["ts"], communication_channel=t["channel"], sender="Recruiter",
                               message=RECRUITER_MSGS[rng.integers(len(RECRUITER_MSGS))],
                               response_time_hours=t["lat"] if t["replied"] else np.nan, sentiment=np.nan,
                               missed_meeting=False, competing_offer_mentioned=False, salary_concern=False,
                               interaction_type="recruiter_followup"))
            if t["replied"]:
                cat = assign.get(k, "neutral")
                msg = CAND_MSGS[cat][rng.integers(len(CAND_MSGS[cat]))]
                inters.append(dict(candidate_id=cid, timestamp=t["ts"] + timedelta(hours=t["lat"]), communication_channel=t["channel"],
                                   sender="Candidate", message=msg, response_time_hours=np.nan, sentiment=round(sentiment_score(msg), 3),
                                   missed_meeting=False, competing_offer_mentioned=cat == "competing", salary_concern=cat == "salary",
                                   interaction_type="candidate_reply"))
        if n_threads >= 2:
            for _ in range(int(rng.integers(0, 3))):
                ts = acc.replace(hour=11) + timedelta(days=int(rng.uniform(1, W - 0.5)))
                if ts > snap_end:
                    continue
                missed = bool(rng.random() < 0.10 + 0.5 * diseng)
                inters.append(dict(candidate_id=cid, timestamp=ts, communication_channel="Microsoft Teams", sender="Recruiter",
                                   message="Pre-onboarding sync: candidate did not attend." if missed else "Pre-onboarding sync: candidate attended.",
                                   response_time_hours=np.nan, sentiment=np.nan, missed_meeting=missed,
                                   competing_offer_mentioned=False, salary_concern=False, interaction_type="pre_onboarding_sync"))

        if pending:
            status, final, label = "In Notice Period", "Pending", np.nan
        elif dropped:
            final, label = "Did Not Join", 1
            status = ("Withdrawn - Competing Offer" if competing else "Withdrawn - Counter-offer Accepted" if counter
                      else "Dropped - No Response" if diseng > .5 else "Withdrawn - Personal Reasons")
        else:
            final, label = "Joined", 0
            status = "Joined - Delayed" if (uncertain and rng.random() < .5) else "Joined"
        cands.append(dict(candidate_id=cid, candidate_name=f"{first} {last}", email=f"{first.lower()}.{last.lower()}{i}@example.com",
                          phone=f"+91 00000 {i:05d}", role=role, department=dept, experience_years=exp, current_company=CURRENT_CO[rng.integers(len(CURRENT_CO))],
                          offer_company=OFFER_CO[rng.integers(len(OFFER_CO))], current_ctc_lpa=cur, offer_ctc_lpa=off, salary_hike_percentage=hike,
                          role_demand=demand, notice_period_days=total, notice_days_remaining=(join - snapshot).days,
                          offer_acceptance_date=acc.strftime("%Y-%m-%d"), expected_joining_date=join.strftime("%Y-%m-%d"),
                          recruiter_id=RECRUITERS[rng.integers(len(RECRUITERS))], candidate_status=status,
                          final_joining_status=final, flight_risk_label=label, snapshot_date=snapshot.strftime("%Y-%m-%d")))
    cdf = pd.DataFrame(cands)
    idf = pd.DataFrame(inters).sort_values(["timestamp", "candidate_id"]).reset_index(drop=True)
    idf.insert(0, "interaction_id", [f"INT-{k:06d}" for k in range(1, len(idf) + 1)])
    idf["timestamp"] = idf["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return cdf, idf


def write_datasets(out_dir: Path | None = None, n: int = 1000, seed: int = config.SEED):
    out_dir = Path(out_dir or config.DATASET_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdf, idf = generate(n, seed)
    cdf.to_csv(out_dir / "candidates_1000.csv", index=False)
    idf.to_csv(out_dir / "interaction_logs.csv", index=False)
    res = cdf[cdf.final_joining_status != "Pending"]
    doc = f"""# HireGuard AI – Synthetic Dataset Documentation

**All data is synthetic.** Names, e-mails (example.com), phone numbers (+91 00000 xxxxx) and companies are fictional.

## Generation
- Script: `data/generate_dataset.py`, seed `{seed}`, reference date (`AS_OF_DATE`) `{config.AS_OF_DATE}`.
- Candidates: **{len(cdf)}** ({len(res)} resolved: joined / did not join; {len(cdf)-len(res)} still in notice period = `Pending`).
- Interactions: **{len(idf)}** rows across {idf.candidate_id.nunique()} candidates.
- Observed dropout rate among resolved candidates: **{res.flight_risk_label.mean():.1%}** (target 1 = did not join).
- Process: behavioural traits (competing offer, salary concern, counter-offer, disengagement, uncertainty, negativity) are sampled first;
  interactions are rendered from these traits with noise and partial expression (a trait is not always voiced); the dropout label is drawn
  from the traits plus random noise. The label is never used to create interactions, and is not a model input.
- Resolved candidates are observed at a `snapshot_date` (40–80% through their notice period) so features only use information that existed then.
- ~2.5% of candidates deliberately have 0–1 interactions to exercise the "insufficient data" path. ~8% of non-competing replies are
  negation decoys (e.g. "I do not have any other offer") to exercise negation handling.

## Data dictionary – candidates_1000.csv
| column | meaning |
|---|---|
| candidate_id | unique ID `CAND-0001` |
| candidate_name, email, phone | fictional contact data |
| role, department | job role / team |
| experience_years | years of experience |
| current_company, offer_company | fictional employers |
| current_ctc_lpa, offer_ctc_lpa | CTC in lakh per annum |
| salary_hike_percentage | (offer-current)/current*100 |
| role_demand | market demand: Low / Medium / High |
| notice_period_days | total notice period (30/60/90) |
| notice_days_remaining | days between snapshot_date and expected joining date |
| offer_acceptance_date, expected_joining_date | ISO dates |
| recruiter_id | owning recruiter |
| candidate_status | outcome narrative (In Notice Period / Joined / Withdrawn - ...) – **outcome-derived, never a model feature** |
| final_joining_status | Joined / Did Not Join / Pending – **target source** |
| flight_risk_label | 1 = did not join, 0 = joined, blank = pending – **target** |
| snapshot_date | observation date for features (extra column) |

## Data dictionary – interaction_logs.csv
| column | meaning |
|---|---|
| interaction_id | unique ID |
| candidate_id | FK to candidates |
| timestamp | event time |
| communication_channel | Email / WhatsApp / Phone Call / Microsoft Teams |
| sender | Recruiter or Candidate |
| message | free text (untrusted input) |
| response_time_hours | on recruiter outbound rows: hours until candidate replied (blank = unanswered) |
| sentiment | VADER compound score for candidate messages |
| missed_meeting | True if a pre-onboarding sync was missed |
| competing_offer_mentioned, salary_concern | template-level flags on candidate messages |
| interaction_type | recruiter_followup / candidate_reply / pre_onboarding_sync |

## Limitations
Synthetic relationships were designed by us, so any model learns *our* assumptions. Real-world accuracy is unknown until validated on real outcomes.
"""
    (out_dir / "dataset_documentation.md").write_text(doc, encoding="utf-8")
    return cdf, idf


if __name__ == "__main__":
    c, i = write_datasets()
    print(len(c), len(i), c[c.final_joining_status != "Pending"].flight_risk_label.mean())
