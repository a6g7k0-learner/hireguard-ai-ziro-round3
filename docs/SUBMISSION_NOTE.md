# Submission note

**How it works.** Post-offer touchpoints (reply latency, unanswered follow-ups, missed pre-onboarding syncs, message text) become features. A RandomForest model
(chosen over a Logistic Regression baseline and Gradient Boosting by 5-fold CV) estimates dropout probability; Low/Medium/High bands are configurable. A negation-aware trigger engine finds
competing offers, salary concerns, counter-offers, uncertainty, negative sentiment, missed meetings and radio silence. A tool-using agent (13 tools, full execution trace) retrieves real records, runs the model,
detects triggers, and saves evidence-grounded retention actions as *Pending Approval*. Humans approve in the UI; the agent cannot. The manager-empathy email and counter-offer simulator (illustrative) are included.
An LLM is optional; without a key the app runs a labelled rule-based fallback.

**How it was tested.** 71 pytest tests (data, validation, triggers/negation, ML, recommendations, DB/approval workflow, agent, LLM failure modes, headless boot of all 9 Streamlit pages).
Held-out synthetic-data metrics (n=149): ROC-AUC 0.82, recall 0.95, precision 0.43 at threshold 0.20. These show the model recovers relationships built into the generator, not real-world accuracy.

**Fails safely.** A candidate with <3 interactions gets *no probability* ("No risk score given") instead of a guess; unknown IDs return "couldn't find"; requests like "send the email / approve / change CTC" are refused;
an LLM summary that contains numbers not in the data is rejected and the deterministic answer is shown.
