# Methodology
**Target:** 1 = accepted candidate did not join. **Population:** resolved candidates (Joined / Did Not Join); pending candidates are scored, never trained on.
**Features (23 numeric + department):** notice remaining, hike %, CTCs, role demand, interaction count/frequency, reply rate, response latency (avg/max), unanswered follow-ups,
missed meetings, competing-offer / salary / counter-offer / uncertainty mentions, negative messages, sentiment (mean/min), days since last interaction / candidate reply.
Text features come from the same detector used at inference. Resolved candidates are observed at a `snapshot_date` mid-notice so features use only data available then.
**Leakage:** `final_joining_status`, `flight_risk_label`, `candidate_status` are excluded (asserted at import and tested).
**Models:** Logistic Regression baseline vs Random Forest vs Gradient Boosting, 5-fold CV ROC-AUC on the 80% train split picks the winner; 20% stratified test set is untouched until reporting.
**Imbalance & threshold:** ~29% positives (mild) → no resampling/class weights, so probabilities stay interpretable for Low/Medium/High bands (30%/60%, configurable).
Operating threshold is chosen on out-of-fold train predictions to maximise F2 (recall-weighted), because a missed dropout costs more than an extra call.
**Explainability:** occlusion – replace one feature by the training median and measure the probability change. Association, not causation.
**Triggers:** regex patterns + 6-token negation window per clause (“I do not have any other offer” ≠ competing offer), VADER for sentiment, time-based radio silence.
**Counter-offer simulator:** hand-set logistic heuristic, labelled illustrative; not trained or calibrated.
**Limitations:** synthetic relationships were designed by us, so metrics show the model recovers *our* assumptions. Validate on real outcomes before any use. Metrics live in `models/model_metadata.json` and the Model Analytics page.
