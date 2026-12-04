# HireGuard AI – Synthetic Dataset Documentation

**All data is synthetic.** Names, e-mails (example.com), phone numbers (+91 00000 xxxxx) and companies are fictional.

## Generation
- Script: `data/generate_dataset.py`, seed `42`, reference date (`AS_OF_DATE`) `2026-12-01`.
- Candidates: **1000** (772 resolved: joined / did not join; 228 still in notice period = `Pending`).
- Interactions: **10081** rows across 980 candidates.
- Observed dropout rate among resolved candidates: **28.8%** (target 1 = did not join).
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
