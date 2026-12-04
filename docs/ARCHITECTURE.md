# Architecture
```
Streamlit UI (ui/*, app.py)
   │ Ctx (repo, predictor, thresholds, LLM)
   ▼
RetentionAgent (core/agent.py) ──► AgentTools (13 tools) ─┬─► Repository (SQLite)      database/
   │ intent → plan → tool calls → trace                    ├─► Predictor (sklearn)      ml/
   │ optional LLM: intent + verified summary only          ├─► trigger_detector         core/
   ▼                                                       ├─► recommendation_engine    core/
Human approval (Retention page) ◄──────────────────────────┴─► communication_generator  core/
```
- **Facts come from tools only.** The LLM never supplies probabilities or edits records; its summary is rejected if it states figures absent from the data.
- **Approval gate:** `Repository.update_action_status` raises `PermissionError` if a non-human actor tries Approved/Rejected/Completed. Transitions are validated (e.g. Pending → Completed is illegal).
- **Monitoring:** adding an interaction (UI or `Repository.add_interaction`) followed by `assess()` appends a new prediction → risk history.
- **Tables:** candidates, interactions, predictions, triggers, recommendations, retention_actions, generated_messages, audit_logs (FKs with cascade delete).
- Simplification vs. the original brief: UI pages and DB layer are consolidated into fewer modules; SHAP is replaced by model-agnostic occlusion explanations to keep deployment light.
