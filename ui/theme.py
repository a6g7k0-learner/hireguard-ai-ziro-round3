import streamlit as st

RISK_COLORS = {"Low": "#2E8B57", "Medium": "#F0A202", "High": "#D64045", "Insufficient data": "#8A94A6"}
SEV_COLORS = {"High": "#D64045", "Medium": "#F0A202", "Low": "#8A94A6", "Positive": "#2E8B57"}
CSS = """
<style>
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#0B1F3A 0%,#12335F 100%); }
[data-testid="stSidebar"] * { color: #E8EEF7 !important; }
.hg-hero { background: linear-gradient(90deg,#0B1F3A,#1F4E8C); color:#fff; padding:18px 24px; border-radius:12px; margin-bottom:14px; }
.hg-hero h1 { color:#fff; margin:0; font-size:1.7rem; } .hg-hero p { margin:2px 0 0; color:#C9D8EE; }
div[data-testid="stMetric"] { background:#F4F7FB; border:1px solid #DCE5F2; padding:12px 14px; border-radius:10px; }
.hg-badge { display:inline-block; padding:2px 10px; border-radius:12px; color:#fff; font-size:.78rem; font-weight:600; }
.hg-note { background:#EEF4FF; border-left:4px solid #1F4E8C; padding:8px 12px; border-radius:6px; font-size:.85rem; color:#0B1F3A; }
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, sub=""):
    st.markdown(f"<div class='hg-hero'><h1>{title}</h1><p>{sub}</p></div>", unsafe_allow_html=True)


def badge(text, color):
    return f"<span class='hg-badge' style='background:{color}'>{text}</span>"


def note(text):
    st.markdown(f"<div class='hg-note'>{text}</div>", unsafe_allow_html=True)
