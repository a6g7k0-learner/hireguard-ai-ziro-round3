import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import config
from ui.theme import hero, note


def render(ctx):
    hero("Model Analytics", "Honest evaluation on a held-out split of synthetic data")
    if not config.METADATA_PATH.exists():
        st.error("Model metadata not found. Retrain below.")
        meta = None
    else:
        meta = json.loads(config.METADATA_PATH.read_text())
        st.warning(meta["disclaimer"])
        m = meta["metrics_at_selected_threshold"]
        cols = st.columns(6)
        for col, k in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]):
            col.metric(k.replace("_", "-").upper(), f"{m[k]:.3f}")
        st.caption(f"Model **{meta['model_version']}** · train {meta['n_train']} / test {meta['n_test']} · dropout rate {meta['dropout_rate']:.1%} · operating threshold {meta['threshold']:.2f}")
        st.info(meta["threshold_rationale"])
        c1, c2 = st.columns(2)
        cm = m["confusion_matrix"]
        c1.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred: Joined", "Pred: Dropout"], y=["Actual: Joined", "Actual: Dropout"], color_continuous_scale="Blues", title="Confusion matrix (test)"), width="stretch")
        comp = pd.DataFrame(meta["model_comparison"]).T.reset_index().rename(columns={"index": "model"})
        c2.markdown("**Model comparison** (selection by 5-fold CV ROC-AUC on the training split)")
        c2.dataframe(comp.round(3), hide_index=True, width="stretch")
        c3, c4 = st.columns(2)
        f = go.Figure(go.Scatter(x=meta["roc_curve"]["fpr"], y=meta["roc_curve"]["tpr"], name="ROC")).add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
        f.update_layout(title=f"ROC curve (AUC {m['roc_auc']:.3f})", xaxis_title="False positive rate", yaxis_title="True positive rate")
        c3.plotly_chart(f, width="stretch")
        f = go.Figure(go.Scatter(x=meta["pr_curve"]["recall"], y=meta["pr_curve"]["precision"], name="PR"))
        f.update_layout(title=f"Precision-recall curve (AP {m['pr_auc']:.3f})", xaxis_title="Recall", yaxis_title="Precision")
        c4.plotly_chart(f, width="stretch")
        imp = pd.DataFrame(meta["feature_importance"]).head(12).iloc[::-1]
        st.plotly_chart(px.bar(imp, x="importance", y="label", orientation="h", title="Permutation importance (drop in test ROC-AUC)", color_discrete_sequence=["#1F4E8C"]), width="stretch")
        with st.expander("Model metadata (JSON)"):
            st.json({k: v for k, v in meta.items() if k not in ("roc_curve", "pr_curve", "feature_importance")})
    if st.button("Retrain model on current database"):
        from ml.train_model import train
        from core.risk_engine import assess
        with st.spinner("Training…"):
            try:
                train(ctx.repo.get_candidates_df(), ctx.repo.get_interactions_df())
                st.cache_resource.clear()
                st.success("Retrained. Reload the page to use the new model; re-assess candidates from their profiles.")
            except ValueError as e:
                st.error(str(e))
