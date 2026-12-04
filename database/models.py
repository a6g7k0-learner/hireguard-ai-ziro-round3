SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS candidates (
  candidate_id TEXT PRIMARY KEY, candidate_name TEXT NOT NULL, email TEXT, phone TEXT, role TEXT, department TEXT,
  experience_years REAL, current_company TEXT, offer_company TEXT, current_ctc_lpa REAL, offer_ctc_lpa REAL,
  salary_hike_percentage REAL, role_demand TEXT, notice_period_days INTEGER, notice_days_remaining INTEGER,
  offer_acceptance_date TEXT, expected_joining_date TEXT, recruiter_id TEXT, candidate_status TEXT,
  final_joining_status TEXT, flight_risk_label REAL, snapshot_date TEXT);
CREATE TABLE IF NOT EXISTS interactions (
  interaction_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
  timestamp TEXT NOT NULL, communication_channel TEXT, sender TEXT NOT NULL, message TEXT, response_time_hours REAL,
  sentiment REAL, missed_meeting INTEGER DEFAULT 0, competing_offer_mentioned INTEGER DEFAULT 0,
  salary_concern INTEGER DEFAULT 0, interaction_type TEXT);
CREATE INDEX IF NOT EXISTS idx_int_cand ON interactions(candidate_id, timestamp);
CREATE TABLE IF NOT EXISTS predictions (
  prediction_id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
  probability REAL, risk_category TEXT, factors_json TEXT, sufficiency TEXT, model_version TEXT, as_of TEXT, predicted_at TEXT);
CREATE TABLE IF NOT EXISTS triggers (
  trigger_id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
  category TEXT, severity TEXT, detected_on TEXT, evidence TEXT, recommended_action TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS recommendations (
  recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
  risk_level TEXT, trigger TEXT, recommendation TEXT, reason TEXT, priority TEXT, deadline TEXT, purpose TEXT,
  approval_status TEXT, source TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS retention_actions (
  action_id INTEGER PRIMARY KEY AUTOINCREMENT,
  recommendation_id INTEGER NOT NULL REFERENCES recommendations(recommendation_id) ON DELETE CASCADE,
  candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
  status TEXT NOT NULL, notes TEXT, updated_at TEXT, completed_at TEXT);
CREATE TABLE IF NOT EXISTS generated_messages (
  message_id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
  kind TEXT, tone TEXT, subject TEXT, body TEXT, mode TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS audit_logs (
  log_id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, actor TEXT, event TEXT, entity TEXT, detail TEXT);
"""
