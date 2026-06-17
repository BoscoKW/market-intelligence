import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import hashlib
import time

from market_data import (
    get_asset_data, get_asset_info, get_multiple_quotes, get_crypto_fear_greed,
    POPULAR_STOCKS, POPULAR_ETFS, POPULAR_CRYPTOS,
)
from analysis import add_indicators, generate_signal, get_trend_summary
from predictor import predict_prices, get_price_targets, predict_direction
from agent_council import run_council, answer_question, AGENTS

st.set_page_config(
    page_title="Market Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Design System ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,opsz,wght@0,14..32,300;0,14..32,400;0,14..32,500;0,14..32,600;0,14..32,700;0,14..32,800;1,14..32,400&display=swap');

*, *::before, *::after { box-sizing: border-box; }

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #060a12 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: rgba(255,255,255,0.86) !important;
}

/* ── Atmospheric background ── */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background:
        radial-gradient(ellipse 80% 60% at 0% 0%,   rgba(41,151,255,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 100% 100%, rgba(191,90,242,0.06) 0%, transparent 55%),
        radial-gradient(ellipse 40% 30% at 50% 50%,  rgba(16,185,129,0.03) 0%, transparent 70%);
}

[data-testid="stMain"] { background: transparent !important; }
.block-container {
    padding: 1.2rem 1.8rem 2.5rem !important;
    max-width: 1700px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(5,8,17,0.97) !important;
    backdrop-filter: blur(48px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(48px) saturate(180%) !important;
    border-right: 1px solid rgba(255,255,255,0.05) !important;
    box-shadow: 6px 0 32px rgba(0,0,0,0.7) !important;
}
[data-testid="stSidebar"] * { color: rgba(255,255,255,0.82) !important; }
[data-testid="stSidebarContent"] { padding: 1.4rem 1rem !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stTextInput label {
    font-size: 0.72em !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    color: rgba(255,255,255,0.32) !important;
}

/* ── Glass card — the universal container ── */
.glass {
    background: rgba(255,255,255,0.038);
    backdrop-filter: blur(28px) saturate(140%);
    -webkit-backdrop-filter: blur(28px) saturate(140%);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 22px;
    padding: 20px 22px;
    margin-bottom: 14px;
    position: relative; overflow: hidden;
    box-shadow: 0 1px 0 rgba(255,255,255,0.06) inset, 0 16px 48px rgba(0,0,0,0.45);
}
.glass::before {
    content: '';
    position: absolute; top: 0; left: 20%; right: 20%; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.12), transparent);
}

/* ── Hero card ── */
.hero-card {
    background: linear-gradient(135deg,
        rgba(41,151,255,0.1)   0%,
        rgba(255,255,255,0.025) 50%,
        rgba(191,90,242,0.06)  100%);
    border: 1px solid rgba(41,151,255,0.18);
    border-radius: 26px;
    padding: 24px 28px;
    margin-bottom: 18px;
    position: relative; overflow: hidden;
    box-shadow:
        0 1px 0 rgba(41,151,255,0.15) inset,
        0 24px 64px rgba(0,0,0,0.55);
}
.hero-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent 0%, rgba(41,151,255,0.6) 40%, rgba(191,90,242,0.4) 70%, transparent 100%);
}
.hero-ticker {
    font-size: 0.68em; font-weight: 700; color: rgba(255,255,255,0.35);
    text-transform: uppercase; letter-spacing: 4px; margin-bottom: 8px;
}
.hero-price {
    font-size: 3em; font-weight: 800; color: #fff;
    letter-spacing: -2.5px; line-height: 1;
    font-variant-numeric: tabular-nums;
}
.hero-change-up   { font-size: 1em; font-weight: 600; color: #10b981; margin-top: 8px; }
.hero-change-down { font-size: 1em; font-weight: 600; color: #ef4444; margin-top: 8px; }

/* ── Signal badges ── */
.signal-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 16px; border-radius: 100px;
    font-size: 0.75em; font-weight: 700;
    letter-spacing: 1.5px; text-transform: uppercase;
}
.sig-strong-buy  { background: rgba(16,185,129,0.14);  border: 1.5px solid rgba(16,185,129,0.4);  color: #10b981; }
.sig-buy         { background: rgba(16,185,129,0.08);  border: 1.5px solid rgba(16,185,129,0.22); color: #34d399; }
.sig-hold        { background: rgba(245,158,11,0.09);  border: 1.5px solid rgba(245,158,11,0.28); color: #f59e0b; }
.sig-sell        { background: rgba(239,68,68,0.09);   border: 1.5px solid rgba(239,68,68,0.28);  color: #ef4444; }
.sig-strong-sell { background: rgba(239,68,68,0.15);   border: 1.5px solid rgba(239,68,68,0.45);  color: #f87171; }

/* ── Score bar ── */
.score-bar-track {
    background: rgba(255,255,255,0.06);
    border-radius: 100px; height: 4px; margin: 6px 0;
}
.score-bar-fill { height: 4px; border-radius: 100px; }

/* ── Metric pills ── */
.metric-pill {
    display: inline-flex; flex-direction: column;
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.065);
    border-radius: 14px; padding: 10px 14px;
    gap: 3px;
    transition: background 0.15s, border-color 0.15s;
}
.metric-pill:hover {
    background: rgba(255,255,255,0.055);
    border-color: rgba(255,255,255,0.1);
}
.metric-pill .mp-label {
    font-size: 0.6em; font-weight: 600; color: rgba(255,255,255,0.3);
    text-transform: uppercase; letter-spacing: 1.8px;
}
.metric-pill .mp-value {
    font-size: 0.95em; font-weight: 700; color: #fff; line-height: 1.2;
    font-variant-numeric: tabular-nums;
}
.metric-pill .mp-sub { font-size: 0.68em; color: rgba(255,255,255,0.28); }

/* ── Dots ── */
.dot { display:inline-block; width:6px; height:6px; border-radius:50%; margin-right:4px; vertical-align:middle; }
.dot-green  { background:#10b981; box-shadow: 0 0 5px rgba(16,185,129,0.6); }
.dot-red    { background:#ef4444; box-shadow: 0 0 5px rgba(239,68,68,0.6); }
.dot-yellow { background:#f59e0b; box-shadow: 0 0 5px rgba(245,158,11,0.6); }

/* ── Section heading ── */
.section-heading {
    font-size: 0.7em; font-weight: 700; text-transform: uppercase;
    letter-spacing: 2.8px; color: rgba(255,255,255,0.3);
    margin: 16px 0 10px; display: flex; align-items: center; gap: 8px;
}
.section-heading::after {
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(90deg, rgba(255,255,255,0.06), transparent);
}

/* ── Plain English callout ── */
.callout {
    background: rgba(41,151,255,0.06);
    border: 1px solid rgba(41,151,255,0.14);
    border-radius: 16px; padding: 14px 18px; margin: 10px 0;
    font-size: 0.88em; line-height: 1.65; color: rgba(255,255,255,0.78);
}
.callout .headline { font-size: 1.0em; font-weight: 600; color: #fff; margin-bottom: 6px; }

/* ── Reason tags ── */
.tag-bull { background: rgba(16,185,129,0.07); border: 1px solid rgba(16,185,129,0.2); color: #10b981; padding: 3px 11px; border-radius: 100px; font-size: 0.73em; display: inline-block; margin: 2px; }
.tag-bear { background: rgba(239,68,68,0.07);  border: 1px solid rgba(239,68,68,0.2);  color: #ef4444; padding: 3px 11px; border-radius: 100px; font-size: 0.73em; display: inline-block; margin: 2px; }

/* ── Tab bar ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 16px !important;
    padding: 4px !important;
    gap: 2px !important;
    border: 1px solid rgba(255,255,255,0.055) !important;
    margin-bottom: 6px !important;
    backdrop-filter: blur(20px) !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 12px !important;
    color: rgba(255,255,255,0.38) !important;
    font-weight: 500 !important;
    font-size: 0.83em !important;
    border: none !important;
    padding: 7px 16px !important;
    transition: all 0.16s ease !important;
}
[data-testid="stTabs"] [data-baseweb="tab"]:hover {
    color: rgba(255,255,255,0.65) !important;
    background: rgba(255,255,255,0.045) !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: rgba(41,151,255,0.16) !important;
    color: #fff !important;
    box-shadow: 0 2px 8px rgba(41,151,255,0.15), inset 0 0 0 1px rgba(41,151,255,0.22) !important;
}

/* ── Buttons ── */
.stButton button {
    background: rgba(41,151,255,0.14) !important;
    border: 1px solid rgba(41,151,255,0.28) !important;
    border-radius: 12px !important;
    color: #fff !important;
    font-weight: 600 !important;
    font-size: 0.86em !important;
    letter-spacing: 0.2px !important;
    transition: all 0.16s ease !important;
}
.stButton button:hover {
    background: rgba(41,151,255,0.26) !important;
    border-color: rgba(41,151,255,0.48) !important;
    box-shadow: 0 4px 16px rgba(41,151,255,0.18) !important;
    transform: translateY(-1px) !important;
}

/* ── Inputs ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    background: rgba(255,255,255,0.045) !important;
    border: 1px solid rgba(255,255,255,0.075) !important;
    border-radius: 12px !important;
    color: #fff !important;
    font-size: 0.88em !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
    border-color: rgba(41,151,255,0.4) !important;
    box-shadow: 0 0 0 3px rgba(41,151,255,0.08) !important;
    outline: none !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.025) !important;
    border: 1px solid rgba(255,255,255,0.055) !important;
    border-radius: 14px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 3px; height: 3px; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.09); border-radius: 4px; }
::-webkit-scrollbar-track { background: transparent; }

/* ── Typography ── */
h1, h2, h3 { color: #fff !important; font-weight: 700 !important; letter-spacing: -0.4px !important; }
h4 { color: #fff !important; font-weight: 600 !important; }
p, li { color: rgba(255,255,255,0.72) !important; }
[data-testid="stCaption"] { color: rgba(255,255,255,0.32) !important; font-size: 0.76em !important; }

/* ── Streamlit metric overrides ── */
[data-testid="stMetricValue"] { color: #fff !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: rgba(255,255,255,0.38) !important; font-size: 0.7em !important; text-transform: uppercase !important; letter-spacing: 1.5px !important; }
[data-testid="stMetricDelta"] { font-size: 0.8em !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 14px !important; overflow: hidden; }

/* ── Disclaimer bar ── */
.disclaimer {
    background: rgba(239,68,68,0.05);
    border: 1px solid rgba(239,68,68,0.14);
    border-radius: 10px; padding: 9px 13px;
    font-size: 0.7em; color: rgba(255,255,255,0.33); line-height: 1.5;
}

/* ── Ticker rows in market tab ── */
.t-row {
    display: flex; align-items: center;
    padding: 8px 12px; border-radius: 11px; margin-bottom: 4px;
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.045);
    transition: background 0.14s, border-color 0.14s;
}
.t-row:hover { background: rgba(255,255,255,0.05); border-color: rgba(255,255,255,0.08); }
.t-name  { flex: 1; font-weight: 600; color: #fff; font-size: 0.84em; }
.t-price { color: rgba(255,255,255,0.5); font-size: 0.8em; font-variant-numeric: tabular-nums; margin-right: 12px; }
.up   { color: #10b981; font-weight: 600; font-size: 0.8em; min-width: 64px; text-align: right; }
.down { color: #ef4444; font-weight: 600; font-size: 0.8em; min-width: 64px; text-align: right; }

/* ── Agent 2×3 grid ── */
.agent-roster {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 22px;
}
.agent-card {
    background: rgba(255,255,255,0.035);
    border-radius: 20px;
    padding: 16px 15px;
    position: relative; overflow: hidden;
    box-shadow: 0 4px 20px rgba(0,0,0,0.35);
    transition: transform 0.2s, box-shadow 0.2s;
}
.agent-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
}
.agent-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
}
.agent-avatar { font-size: 1.6em; margin-bottom: 8px; line-height: 1; }
.agent-name   { font-size: 0.92em; font-weight: 700; color: #fff; margin-bottom: 1px; }
.agent-title  { font-size: 0.69em; font-weight: 600; margin-bottom: 4px; }
.agent-style  { font-size: 0.67em; color: rgba(255,255,255,0.44); line-height: 1.45; margin-bottom: 7px; }
.agent-inspired { font-size: 0.61em; color: rgba(255,255,255,0.22); border-top: 1px solid rgba(255,255,255,0.05); padding-top: 7px; line-height: 1.45; }

/* ── Chat interface ── */
.chat-you {
    background: rgba(41,151,255,0.1);
    border: 1px solid rgba(41,151,255,0.2);
    border-radius: 16px 16px 4px 16px;
    padding: 12px 16px; margin-bottom: 16px;
    font-size: 0.9em; color: #fff; line-height: 1.6;
}
.chat-agent {
    border-left: 2px solid;
    border-radius: 0 16px 16px 0;
    padding: 14px 16px; margin-bottom: 10px;
    background: rgba(255,255,255,0.025);
    font-size: 0.86em; color: rgba(255,255,255,0.82); line-height: 1.65;
}

/* ── Fear & Greed ── */
.fg-gauge {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.065);
    border-radius: 22px; padding: 26px 30px;
    text-align: center; margin-bottom: 18px;
    position: relative; overflow: hidden;
}
.fg-number { font-size: 4.2em; font-weight: 800; line-height: 1; letter-spacing: -3px; }

/* ── Price level grid ── */
.price-grid {
    display: grid; grid-template-columns: 1fr 1fr;
    gap: 7px; margin-top: 4px;
}
.price-grid-item {
    border-radius: 12px; padding: 9px 11px; text-align: center;
}
.pg-label { font-size: 0.6em; color: rgba(255,255,255,0.32); text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 3px; }
.pg-value { font-size: 0.92em; font-weight: 700; }
.pg-pct   { font-size: 0.68em; margin-top: 2px; opacity: 0.75; }

/* ── Divider line ── */
.divider {
    height: 1px; margin: 16px 0;
    background: linear-gradient(90deg, transparent, rgba(41,151,255,0.25), transparent);
}

/* ── Debate card ── */
.debate-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.065);
    border-radius: 16px; padding: 14px 16px; margin-bottom: 9px;
}

/* ── Verdict agent card ── */
.verdict-card {
    border-radius: 20px; padding: 18px;
    margin-bottom: 13px; position: relative; overflow: hidden;
}

/* ── Watchlist scan row ── */
.scan-row {
    display: flex; align-items: center; gap: 10px;
    padding: 11px 14px; border-radius: 13px; margin-bottom: 6px;
    background: rgba(255,255,255,0.028);
    border: 1px solid rgba(255,255,255,0.05);
    transition: background 0.13s;
}
.scan-row:hover { background: rgba(255,255,255,0.048); }
</style>
""", unsafe_allow_html=True)


# ─── Auth ──────────────────────────────────────────────────────────────────────
SALT             = st.secrets.get("password_salt", "mkt-intel-bosco-2026")
CORRECT_HASH     = st.secrets.get("password_hash", "")
MAX_ATTEMPTS     = int(st.secrets.get("max_attempts", 5))
SESSION_HOURS    = int(st.secrets.get("session_timeout_hours", 8))
LOCKOUT_SECONDS  = 300

def _hash(pw):       return hashlib.sha256(f"{SALT}{pw}{SALT}".encode()).hexdigest()
def _expired():      return (time.time() - st.session_state.get("login_time", 0)) / 3600 > SESSION_HOURS
def _locked():       return time.time() < st.session_state.get("lockout_until", 0)

def require_auth():
    if st.session_state.get("authenticated") and not _expired():
        return True
    if st.session_state.get("authenticated") and _expired():
        st.session_state.update({"authenticated": False})

    _, col, _ = st.columns([1, 1.1, 1])
    with col:
        st.markdown("""
        <div style="text-align:center; padding: 56px 0 28px;">
            <div style="font-size:2.8em;margin-bottom:12px;">📈</div>
            <div style="font-size:1.7em; font-weight:800; color:#fff; letter-spacing:-1px;">Market Intelligence</div>
            <div style="color:rgba(255,255,255,0.36); font-size:0.87em; margin-top:6px; margin-bottom:32px;">Personal trading dashboard — private access</div>
        </div>
        """, unsafe_allow_html=True)

        if _locked():
            remaining = max(0, int(st.session_state.get("lockout_until", 0) - time.time()))
            st.error(f"🔒 Locked out for {remaining}s. Too many wrong attempts.")
            return False

        attempts = st.session_state.get("failed_attempts", 0)
        if attempts > 0:
            st.warning(f"⚠️ {MAX_ATTEMPTS - attempts} attempt(s) remaining")

        pw = st.text_input("Password", type="password", placeholder="Enter your password")
        if st.button("Unlock Dashboard →", type="primary", use_container_width=True):
            if _hash(pw) == CORRECT_HASH:
                st.session_state.update({"authenticated": True, "login_time": time.time(), "failed_attempts": 0})
                st.rerun()
            else:
                n = attempts + 1
                st.session_state["failed_attempts"] = n
                if n >= MAX_ATTEMPTS:
                    st.session_state["lockout_until"] = time.time() + LOCKOUT_SECONDS
                st.error("❌ Incorrect password")
    return False

if not require_auth():
    st.stop()


# ─── Helpers ───────────────────────────────────────────────────────────────────
def fmt(p):
    if p is None or (isinstance(p, float) and np.isnan(p)): return "N/A"
    return f"${p:,.2f}"

def signal_class(s):
    return {
        "STRONG BUY": "sig-strong-buy",
        "BUY":        "sig-buy",
        "HOLD":       "sig-hold",
        "SELL":       "sig-sell",
        "STRONG SELL":"sig-strong-sell",
    }.get(s, "sig-hold")

def plain_english_signal(sig, ticker):
    s = sig["signal"]
    if s == "STRONG BUY":    return f"🟢 <b>Strong opportunity</b> — multiple indicators aligned bullish on {ticker}."
    elif s == "BUY":         return f"🟢 <b>{ticker} leans bullish</b> — more signals positive than negative."
    elif s == "STRONG SELL": return f"🔴 <b>High risk right now</b> — most indicators pointing down on {ticker}."
    elif s == "SELL":        return f"🔴 <b>{ticker} is showing weakness</b> — more signals down than up."
    else:                    return f"🟡 <b>Mixed signals on {ticker}</b> — no clear direction yet. Wait for clarity."

def plain_english_rsi(rsi):
    if rsi < 30:  return f"RSI {rsi:.0f} — dropped fast and hard. A bounce is often due (oversold)."
    if rsi < 45:  return f"RSI {rsi:.0f} — price has been soft. Could go lower or start recovering."
    if rsi < 55:  return f"RSI {rsi:.0f} — neutral. Not stretched either way."
    if rsi < 70:  return f"RSI {rsi:.0f} — rising steadily. Good momentum, getting warm."
    return              f"RSI {rsi:.0f} — risen sharply. Pullback may be near (overbought zone)."

def plain_english_direction(d):
    if d["direction"] == "Bullish": return f"📈 Trend pointing <b>UP</b> ({d['confidence']}% confidence, 2-week view)"
    if d["direction"] == "Bearish": return f"📉 Trend pointing <b>DOWN</b> ({d['confidence']}% confidence, 2-week view)"
    return "➡️ Moving <b>sideways</b> — no strong trend right now"


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
        <div style="font-size:1.5em;">📈</div>
        <div>
            <div style="font-weight:800;color:#fff;font-size:1.05em;letter-spacing:-0.3px;">Market Intel</div>
            <div style="font-size:0.66em;color:rgba(255,255,255,0.28);letter-spacing:1px;text-transform:uppercase;">Personal Dashboard</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    remaining_min = max(0, int(SESSION_HOURS * 60 - (time.time() - st.session_state.get("login_time", time.time())) / 60))
    st.markdown(f'<div style="font-size:0.7em;color:rgba(16,185,129,0.8);margin-bottom:14px;">● Active · {remaining_min}min remaining</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:1px;background:rgba(255,255,255,0.05);margin:6px 0 16px;"></div>', unsafe_allow_html=True)

    asset_type = st.selectbox("Asset type", ["📈 Stocks", "📦 ETFs", "₿ Crypto", "🔍 Custom"])

    if asset_type == "📈 Stocks":
        sel    = st.selectbox("Stock", list(POPULAR_STOCKS.keys()))
        ticker = POPULAR_STOCKS[sel]
    elif asset_type == "📦 ETFs":
        sel    = st.selectbox("ETF", list(POPULAR_ETFS.keys()))
        ticker = POPULAR_ETFS[sel]
    elif asset_type == "₿ Crypto":
        sel    = st.selectbox("Crypto", list(POPULAR_CRYPTOS.keys()))
        ticker = POPULAR_CRYPTOS[sel]
    else:
        st.caption("Any ticker: TSLA, BTC-USD, QQQ…")
        ticker = st.text_input("Ticker symbol", "AAPL").upper().strip()
        sel    = ticker

    st.markdown('<div style="height:1px;background:rgba(255,255,255,0.05);margin:10px 0 14px;"></div>', unsafe_allow_html=True)

    period       = st.select_slider("History", ["1mo","3mo","6mo","1y","2y"], value="6mo")
    predict_days = st.slider("Forecast days", 3, 30, 7)
    beginner_mode = st.toggle("💡 Simple explanations", value=True)

    st.markdown('<div style="height:1px;background:rgba(255,255,255,0.05);margin:10px 0 14px;"></div>', unsafe_allow_html=True)

    if st.button("🔓 Logout", use_container_width=True):
        st.session_state.update({"authenticated": False})
        st.rerun()

    st.markdown('<div class="disclaimer" style="margin-top:12px;">⚠️ For informational purposes only. Not financial advice. Always do your own research.</div>', unsafe_allow_html=True)


# ─── Load data ─────────────────────────────────────────────────────────────────
with st.spinner(f"Loading {ticker}…"):
    df_raw = get_asset_data(ticker, period=period)
    df     = add_indicators(df_raw) if not df_raw.empty else pd.DataFrame()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊  Analysis", "🔮  Forecast", "🌍  Markets", "💼  Watchlist", "🧠  Council"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if df.empty:
        st.error(f"❌ No data found for **{ticker}**.")
        st.info("💡 Try: AAPL, NVDA, TSLA, BTC-USD, ETH-USD, QQQ")
    else:
        current  = float(df["Close"].iloc[-1])
        prev     = float(df["Close"].iloc[-2]) if len(df) > 1 else current
        chg_pct  = ((current - prev) / prev) * 100
        rsi_val  = float(df["RSI"].iloc[-1]) if "RSI" in df.columns and pd.notna(df["RSI"].iloc[-1]) else 50
        sig      = generate_signal(df)
        direc    = predict_direction(df)

        # ── Hero bar ──
        arrow    = "▲" if chg_pct >= 0 else "▼"
        chg_cls  = "hero-change-up" if chg_pct >= 0 else "hero-change-down"
        sc       = signal_class(sig["signal"])
        sc_dot   = "dot-green" if sig["score"] > 10 else "dot-red" if sig["score"] < -10 else "dot-yellow"

        # Pre-compute indicator values for the hero
        macd_v    = float(df["MACD"].iloc[-1])        if "MACD"        in df.columns and pd.notna(df["MACD"].iloc[-1])        else None
        macd_s    = float(df["MACD_Signal"].iloc[-1]) if "MACD_Signal" in df.columns and pd.notna(df["MACD_Signal"].iloc[-1]) else None
        macd_bull = macd_v is not None and macd_s is not None and macd_v > macd_s
        bb_upper  = float(df["BB_Upper"].iloc[-1]) if "BB_Upper" in df.columns and pd.notna(df["BB_Upper"].iloc[-1]) else None
        bb_lower  = float(df["BB_Lower"].iloc[-1]) if "BB_Lower" in df.columns and pd.notna(df["BB_Lower"].iloc[-1]) else None
        bb_pos    = int(((current - bb_lower) / max(bb_upper - bb_lower, 0.01)) * 100) if bb_upper and bb_lower else 50
        high52    = float(df["High"].tail(252).max()) if "High" in df.columns else current
        low52     = float(df["Low"].tail(252).min())  if "Low"  in df.columns else current
        from_high = ((current - high52) / high52) * 100
        macd_lbl  = "↑ Bullish" if macd_bull else "↓ Bearish"
        macd_col  = "#10b981"   if macd_bull else "#ef4444"
        rsi_col   = "#10b981"   if rsi_val < 30 else "#ef4444" if rsi_val > 70 else "#f59e0b"
        bb_lbl    = "Near Top"  if bb_pos > 75 else "Near Low"  if bb_pos < 25 else "Mid Range"
        fh_col    = "#10b981"   if from_high > -5 else "#ef4444"

        # Hero card — price + signal + quick stats row
        pct_fill   = int((sig["score"] + 100) / 2)
        bar_c      = "#10b981" if sig["score"] > 0 else "#ef4444" if sig["score"] < 0 else "#f59e0b"

        st.markdown(f"""
        <div class="hero-card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:18px;">
                <div>
                    <div class="hero-ticker">{ticker} &nbsp;·&nbsp; {period} view</div>
                    <div class="hero-price">{fmt(current)}</div>
                    <div class="{chg_cls}">{arrow} {abs(chg_pct):.2f}% today</div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:flex-end;gap:10px;">
                    <span class="signal-badge {sc}" style="font-size:0.88em;padding:6px 20px;">
                        <span class="dot {sc_dot}"></span>{sig['signal']}
                    </span>
                    <div style="font-size:0.75em;color:rgba(255,255,255,0.32);">
                        Score &nbsp;<b style="color:#fff;">{sig['score']:+d}</b>/100
                        &nbsp;&nbsp;·&nbsp;&nbsp;
                        Trend &nbsp;<b style="color:#fff;">{direc['direction']}</b> &nbsp;({direc['confidence']}%)
                    </div>
                </div>
            </div>
            <!-- score bar -->
            <div style="margin-top:16px;">
                <div style="display:flex;justify-content:space-between;font-size:0.6em;color:rgba(255,255,255,0.25);margin-bottom:4px;">
                    <span>Bearish</span><span>Neutral</span><span>Bullish</span>
                </div>
                <div class="score-bar-track"><div class="score-bar-fill" style="width:{pct_fill}%;background:{bar_c};box-shadow:0 0 6px {bar_c}80;"></div></div>
            </div>
            <!-- quick metrics row -->
            <div style="display:flex;gap:8px;margin-top:16px;flex-wrap:wrap;">
                <div class="metric-pill">
                    <div class="mp-label">RSI (14)</div>
                    <div class="mp-value" style="color:{rsi_col};">{rsi_val:.1f}</div>
                    <div class="mp-sub">{"Oversold" if rsi_val<30 else "Overbought" if rsi_val>70 else "Neutral"}</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">MACD</div>
                    <div class="mp-value" style="color:{macd_col};">{macd_lbl}</div>
                    <div class="mp-sub">Momentum</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">Bollinger</div>
                    <div class="mp-value">{bb_lbl}</div>
                    <div class="mp-sub">{bb_pos}% of band</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">From 52W High</div>
                    <div class="mp-value" style="color:{fh_col};">{from_high:+.1f}%</div>
                    <div class="mp-sub">{fmt(high52)}</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">52W Low</div>
                    <div class="mp-value">{fmt(low52)}</div>
                    <div class="mp-sub">Support floor</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if beginner_mode:
            st.markdown(f"""
            <div class="callout">
                <div class="headline">🤖 Plain English</div>
                <p style="margin:0 0 5px;">{plain_english_signal(sig, ticker)}</p>
                <p style="margin:0 0 4px;">{plain_english_direction(direc)}</p>
                <p style="margin:0;font-size:0.85em;color:rgba(255,255,255,0.42);">{plain_english_rsi(rsi_val)}</p>
            </div>
            """, unsafe_allow_html=True)

        # ── Main layout: chart (wide) + right panel ──
        col_chart, col_panel = st.columns([68, 32], gap="medium")

        with col_chart:
            pred_df = predict_prices(df, predict_days)
            fig = make_subplots(
                rows=3, cols=1, shared_xaxes=True,
                row_heights=[0.58, 0.22, 0.20],
                vertical_spacing=0.022,
            )

            fig.add_trace(go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"],
                low=df["Low"], close=df["Close"], name="Price",
                increasing_line_color="#10b981", decreasing_line_color="#ef4444",
                increasing_fillcolor="rgba(16,185,129,0.22)",
                decreasing_fillcolor="rgba(239,68,68,0.22)",
            ), row=1, col=1)

            if "BB_Upper" in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], line=dict(color="rgba(41,151,255,0.18)", width=1), showlegend=False), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], line=dict(color="rgba(41,151,255,0.18)", width=1), fill="tonexty", fillcolor="rgba(41,151,255,0.035)", name="BB Band", showlegend=False), row=1, col=1)

            for cn, color in [("SMA20","#f59e0b"), ("SMA50","#3b82f6"), ("SMA200","#8b5cf6")]:
                if cn in df.columns:
                    fig.add_trace(go.Scatter(x=df.index, y=df[cn], line=dict(color=color, width=1.5), name=cn), row=1, col=1)

            if pred_df is not None and not pred_df.empty:
                fig.add_trace(go.Scatter(
                    x=pred_df.index, y=pred_df["Predicted_Price"],
                    line=dict(color="rgba(255,255,255,0.5)", width=1.8, dash="dash"),
                    name=f"{predict_days}d Forecast",
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=list(pred_df.index) + list(pred_df.index[::-1]),
                    y=list(pred_df["Upper_Bound"]) + list(pred_df["Lower_Bound"][::-1]),
                    fill="toself", fillcolor="rgba(255,255,255,0.02)",
                    line=dict(color="rgba(0,0,0,0)"), showlegend=False,
                ), row=1, col=1)

            vol_colors = [
                "rgba(16,185,129,0.45)" if c >= o else "rgba(239,68,68,0.45)"
                for c, o in zip(df["Close"], df["Open"])
            ]
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors, showlegend=False), row=2, col=1)

            if "RSI" in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], line=dict(color="#f59e0b", width=2), showlegend=False, name="RSI"), row=3, col=1)
                fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,68,68,0.05)", line_width=0, row=3, col=1)
                fig.add_hrect(y0=0, y1=30,   fillcolor="rgba(16,185,129,0.05)", line_width=0, row=3, col=1)
                fig.add_hline(y=70, line_dash="dot", line_color="rgba(239,68,68,0.28)", row=3, col=1)
                fig.add_hline(y=30, line_dash="dot", line_color="rgba(16,185,129,0.28)", row=3, col=1)

            gc = "rgba(255,255,255,0.035)"
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#060a12", plot_bgcolor="#060a12",
                height=560, margin=dict(l=0, r=0, t=14, b=0),
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.01,
                    xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=10),
                ),
                xaxis_rangeslider_visible=False,
                yaxis=dict(gridcolor=gc, zerolinecolor=gc, tickfont=dict(size=10)),
                yaxis2=dict(gridcolor=gc, showticklabels=False),
                yaxis3=dict(gridcolor=gc, range=[0, 100], tickfont=dict(size=10)),
                font=dict(family="Inter", size=10, color="rgba(255,255,255,0.4)"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with col_panel:
            # ── Signal reasons ──
            if sig["reasons"]:
                bull_r = [r for r in sig["reasons"] if any(w in r.lower() for w in ["bullish","oversold","above","golden","cross"]) and "bearish" not in r.lower()]
                bear_r = [r for r in sig["reasons"] if r not in bull_r]
                st.markdown('<div class="glass" style="padding:15px 16px;">', unsafe_allow_html=True)
                st.markdown('<div class="section-heading">Why this signal</div>', unsafe_allow_html=True)
                html = "".join(f'<span class="tag-bull">✓ {r}</span>' for r in bull_r)
                html += "".join(f'<span class="tag-bear">✗ {r}</span>' for r in bear_r)
                st.markdown(html + "</div>", unsafe_allow_html=True)

            # ── Price targets ──
            targets = get_price_targets(df, current)
            if targets:
                sl_pct = (targets["stop_loss"] - current) / current * 100
                t1_pct = (targets["target_1"]  - current) / current * 100
                st.markdown(f"""
                <div class="glass" style="padding:15px 16px;">
                    <div class="section-heading">Price Levels</div>
                    {('<div style="font-size:0.68em;color:rgba(255,255,255,0.28);margin-bottom:10px;">Support = bounce zone · Stop = exit if wrong</div>' if beginner_mode else '')}
                    <div class="price-grid">
                        <div class="price-grid-item" style="background:rgba(16,185,129,0.07);border:1px solid rgba(16,185,129,0.16);">
                            <div class="pg-label">Support</div>
                            <div class="pg-value" style="color:#10b981;">{fmt(targets['support'])}</div>
                        </div>
                        <div class="price-grid-item" style="background:rgba(239,68,68,0.07);border:1px solid rgba(239,68,68,0.16);">
                            <div class="pg-label">Resistance</div>
                            <div class="pg-value" style="color:#ef4444;">{fmt(targets['resistance'])}</div>
                        </div>
                        <div class="price-grid-item" style="background:rgba(41,151,255,0.07);border:1px solid rgba(41,151,255,0.16);">
                            <div class="pg-label">Target</div>
                            <div class="pg-value" style="color:#3b82f6;">{fmt(targets['target_1'])}</div>
                            <div class="pg-pct" style="color:#3b82f6;">{t1_pct:+.1f}%</div>
                        </div>
                        <div class="price-grid-item" style="background:rgba(245,158,11,0.07);border:1px solid rgba(245,158,11,0.16);">
                            <div class="pg-label">Stop Loss</div>
                            <div class="pg-value" style="color:#f59e0b;">{fmt(targets['stop_loss'])}</div>
                            <div class="pg-pct" style="color:#f59e0b;">{sl_pct:+.1f}%</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        if beginner_mode:
            with st.expander("💡 What do these indicators mean?"):
                st.markdown("""
**RSI (Relative Strength Index)** — Measures if buying or selling has gone too far. Below 30 = oversold (bounce often due). Above 70 = overbought (pullback often near).

**MACD** — Momentum direction. MACD line above signal line = bullish momentum building. Below = bearish.

**Bollinger Bands** — Price channel based on volatility. Near the bottom = potentially cheap vs. recent range. Near the top = potentially stretched.

**Moving Averages (SMA20 / SMA50 / SMA200)** — Smoothed averages. Price above = uptrend. The 200-day is the most important long-term trend indicator. PTJ: "If it's below the 200-day, I won't hold it."

**Volume** — How many shares were traded. High volume on a move = institutional money backing the move.

**Support & Resistance** — Price levels where the stock has bounced (support) or stalled (resistance). Think: floors and ceilings.
                """)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if df.empty:
        st.error("No data to forecast.")
    else:
        df_long_raw = get_asset_data(ticker, period="1y")
        df_long     = add_indicators(df_long_raw) if not df_long_raw.empty else df
        pred_df     = predict_prices(df_long, predict_days)
        direc       = predict_direction(df_long)
        current_f   = float(df_long["Close"].iloc[-1])

        if pred_df is None or pred_df.empty:
            st.warning("Not enough history to forecast. Try a longer period.")
        else:
            final_pred    = float(pred_df["Predicted_Price"].iloc[-1])
            pred_chg      = ((final_pred - current_f) / current_f) * 100
            upper_pred    = float(pred_df["Upper_Bound"].iloc[-1])
            lower_pred    = float(pred_df["Lower_Bound"].iloc[-1])
            arrow_f       = "▲" if pred_chg >= 0 else "▼"
            chg_col_f     = "#10b981" if pred_chg >= 0 else "#ef4444"
            scenario_up   = ((upper_pred - current_f) / current_f) * 100
            scenario_down = ((lower_pred - current_f) / current_f) * 100

            st.markdown(f"""
            <div class="hero-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:18px;">
                    <div>
                        <div class="hero-ticker">{ticker} &nbsp;·&nbsp; {predict_days}-Day Forecast</div>
                        <div class="hero-price">{fmt(final_pred)}</div>
                        <div style="font-size:1em;font-weight:600;color:{chg_col_f};margin-top:7px;">
                            {arrow_f} {abs(pred_chg):.2f}% from today ({fmt(current_f)})
                        </div>
                    </div>
                    <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start;">
                        <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.2);border-radius:16px;padding:12px 16px;text-align:center;min-width:95px;">
                            <div style="font-size:0.62em;color:rgba(255,255,255,0.32);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px;">Bull Case</div>
                            <div style="font-size:1.05em;font-weight:700;color:#10b981;">{fmt(upper_pred)}</div>
                            <div style="font-size:0.7em;color:#10b981;">{scenario_up:+.1f}%</div>
                        </div>
                        <div style="background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.2);border-radius:16px;padding:12px 16px;text-align:center;min-width:95px;">
                            <div style="font-size:0.62em;color:rgba(255,255,255,0.32);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px;">Bear Case</div>
                            <div style="font-size:1.05em;font-weight:700;color:#ef4444;">{fmt(lower_pred)}</div>
                            <div style="font-size:0.7em;color:#ef4444;">{scenario_down:+.1f}%</div>
                        </div>
                    </div>
                </div>
                <div style="margin-top:12px;font-size:0.76em;color:rgba(255,255,255,0.32);">
                    Trend: <b style="color:#fff;">{direc['direction']}</b> &nbsp;·&nbsp;
                    Confidence: <b style="color:#fff;">{direc['confidence']}%</b> &nbsp;·&nbsp;
                    Model: Linear Regression (60-day window)
                </div>
            </div>
            """, unsafe_allow_html=True)

            if beginner_mode:
                st.markdown(f"""
                <div class="callout">
                    <div class="headline">🔮 What does this mean?</div>
                    This uses math (linear regression) to estimate where the price might go — like a weather forecast.
                    <b>Useful for direction, not a guarantee.</b> Markets always surprise.
                    <br><br>
                    <b>Base case:</b> if recent trends continue, {ticker} could be around <b>{fmt(final_pred)}</b> in {predict_days} days.
                    The shaded band on the chart shows the bull/bear range.
                </div>
                """, unsafe_allow_html=True)

            fig2 = go.Figure()
            last60 = df_long.tail(60)
            fig2.add_trace(go.Scatter(
                x=last60.index, y=last60["Close"].values.flatten(),
                line=dict(color="#3b82f6", width=2.5), name="Historical",
                fill="tozeroy", fillcolor="rgba(59,130,246,0.055)",
            ))
            fig2.add_trace(go.Scatter(
                x=[df_long.index[-1], pred_df.index[0]],
                y=[current_f, float(pred_df["Predicted_Price"].iloc[0])],
                line=dict(color="rgba(255,255,255,0.15)", width=1.5, dash="dot"),
                showlegend=False,
            ))
            fig2.add_trace(go.Scatter(
                x=list(pred_df.index) + list(pred_df.index[::-1]),
                y=list(pred_df["Upper_Bound"]) + list(pred_df["Lower_Bound"][::-1]),
                fill="toself", fillcolor="rgba(255,255,255,0.04)",
                line=dict(color="rgba(0,0,0,0)"), name="Range",
            ))
            fig2.add_trace(go.Scatter(x=pred_df.index, y=pred_df["Predicted_Price"], line=dict(color="#fff", width=2.5, dash="dash"), name="Base"))
            fig2.add_trace(go.Scatter(x=pred_df.index, y=pred_df["Upper_Bound"], line=dict(color="#10b981", width=1.5, dash="dot"), name="Bull"))
            fig2.add_trace(go.Scatter(x=pred_df.index, y=pred_df["Lower_Bound"], line=dict(color="#ef4444", width=1.5, dash="dot"), name="Bear"))
            fig2.add_vline(x=df_long.index[-1], line_dash="dot", line_color="rgba(255,255,255,0.16)",
                           annotation_text="Today", annotation_font_color="rgba(255,255,255,0.3)")
            fig2.update_layout(
                template="plotly_dark", height=380,
                paper_bgcolor="#060a12", plot_bgcolor="#060a12",
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
                yaxis=dict(gridcolor="rgba(255,255,255,0.035)"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.035)"),
                font=dict(family="Inter", size=10, color="rgba(255,255,255,0.4)"),
            )
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-heading">Day-by-Day Forecast</div>', unsafe_allow_html=True)
            tbl = pred_df.copy()
            tbl["Change"] = ((tbl["Predicted_Price"] - current_f) / current_f * 100).round(2).astype(str) + "%"
            tbl["Price"]  = tbl["Predicted_Price"].apply(fmt)
            tbl["Low"]    = tbl["Lower_Bound"].apply(fmt)
            tbl["High"]   = tbl["Upper_Bound"].apply(fmt)
            tbl.index = tbl.index.strftime("%a %b %d")
            st.dataframe(tbl[["Price","Low","High","Change"]], use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MARKETS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    fg = get_crypto_fear_greed()
    fg_val = fg["value"]
    for (lo, hi), (fg_c, fg_l) in {
        (0, 25):  ("#ef4444", "Extreme Fear"),
        (25, 45): ("#f97316", "Fear"),
        (45, 55): ("#f59e0b", "Neutral"),
        (55, 75): ("#22c55e", "Greed"),
        (75, 101):("#10b981", "Extreme Greed"),
    }.items():
        if lo <= fg_val < hi:
            fg_color, fg_label = fg_c, fg_l
            break
    else:
        fg_color, fg_label = "#f59e0b", "Neutral"

    fg_left = max(2, min(98, fg_val))

    st.markdown(f"""
    <div class="fg-gauge">
        <div style="font-size:0.65em;text-transform:uppercase;letter-spacing:3px;color:rgba(255,255,255,0.3);margin-bottom:4px;">₿ Crypto Fear &amp; Greed Index</div>
        <div class="fg-number" style="color:{fg_color};">{fg_val}</div>
        <div style="margin:8px 0 18px;">
            <span class="signal-badge" style="background:{fg_color}16;border:1.5px solid {fg_color}40;color:{fg_color};">{fg_label}</span>
        </div>
        <div style="position:relative;margin:0 4px 8px;">
            <div style="height:6px;border-radius:100px;background:linear-gradient(90deg,#ef4444 0%,#f97316 25%,#f59e0b 50%,#22c55e 75%,#10b981 100%);opacity:0.4;"></div>
            <div style="position:absolute;top:-5px;left:{fg_left}%;transform:translateX(-50%);
                 width:16px;height:16px;background:#fff;border-radius:50%;
                 box-shadow:0 0 12px {fg_color},0 0 4px rgba(255,255,255,0.5);"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:0.64em;color:rgba(255,255,255,0.24);margin-top:10px;">
            <span>😱 Extreme Fear</span><span>😐 Neutral</span><span>🤑 Extreme Greed</span>
        </div>
        {('<div class="callout" style="margin-top:14px;text-align:left;"><b>What this means:</b> Low = people are scared — historically a good buy zone. High = everyone hyped — may be overheated. Buffett: <i>"Be fearful when others are greedy, greedy when others are fearful."</i></div>' if beginner_mode else '')}
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col_ui, title, icon, tickers_list in [
        (c1, "Stocks", "📈", list(POPULAR_STOCKS.values())[:10]),
        (c2, "ETFs",   "📦", list(POPULAR_ETFS.values())[:10]),
        (c3, "Crypto", "₿",  list(POPULAR_CRYPTOS.values())[:10]),
    ]:
        with col_ui:
            st.markdown(f'<div class="glass" style="padding:16px 18px;"><div class="section-heading">{icon} {title}</div>', unsafe_allow_html=True)
            with st.spinner("Loading…"):
                quotes = get_multiple_quotes(tickers_list)
            if not quotes.empty:
                for _, row in quotes.iterrows():
                    c = row["Change %"]
                    cls = "up" if c >= 0 else "down"
                    arr = "▲" if c >= 0 else "▼"
                    lbl = row["Ticker"].replace("-USD", "")
                    st.markdown(f"""
                    <div class="t-row">
                        <span class="t-name">{lbl}</span>
                        <span class="t-price">${row['Price']:,.2f}</span>
                        <span class="{cls}">{arr} {abs(c):.2f}%</span>
                    </div>""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    if beginner_mode:
        st.markdown("""
        <div class="callout" style="margin-top:6px;">
            <div class="headline">💡 Can't find a stock?</div>
            <b>SpaceX, OpenAI, Stripe</b> are private — not listed on any public exchange yet.
            <br><b>Space-related public stocks:</b> RKLB (Rocket Lab), LUNR (Intuitive Machines), ASTS (AST SpaceMobile).
            Use the <b>Custom</b> ticker option in the sidebar to type any ticker directly.
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — WATCHLIST
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">💼 Multi-Asset Scanner</div>', unsafe_allow_html=True)
    if beginner_mode:
        st.caption("Paste any tickers separated by commas. Hit Scan to get signals for all at once.")
    default_wl = "AAPL, NVDA, TSLA, META, AMZN, SPY, QQQ, GLD, BTC-USD, ETH-USD, SOL-USD, DOGE-USD"
    wl_input = st.text_area("Tickers", default_wl, height=64, label_visibility="collapsed")
    tickers_wl = [t.strip().upper() for t in wl_input.split(",") if t.strip()]
    do_scan = st.button("🔍 Scan All Assets", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if do_scan:
        rows = []
        prog = st.progress(0, text="Starting scan…")
        for i, t in enumerate(tickers_wl):
            prog.progress((i + 1) / len(tickers_wl), text=f"Scanning {t}…")
            d = get_asset_data(t, period="3mo")
            if not d.empty:
                d  = add_indicators(d)
                sg = generate_signal(d)
                dr = predict_direction(d)
                cp = float(d["Close"].iloc[-1])
                pp = float(d["Close"].iloc[-2]) if len(d) > 1 else cp
                ch = ((cp - pp) / pp) * 100
                rv = float(d["RSI"].iloc[-1]) if "RSI" in d.columns and pd.notna(d["RSI"].iloc[-1]) else 0
                rows.append({
                    "Ticker": t, "Price": fmt(cp),
                    "Today": f"{'▲' if ch>=0 else '▼'} {abs(ch):.2f}%", "up": ch >= 0,
                    "Signal": sg["signal"], "Score": sg["score"],
                    "Trend": dr["direction"], "RSI": f"{rv:.0f}", "Conf": f"{dr['confidence']}%",
                })
        prog.empty()

        if rows:
            sig_order = {"STRONG BUY": 0, "BUY": 1, "HOLD": 2, "SELL": 3, "STRONG SELL": 4}
            rows.sort(key=lambda x: sig_order.get(x["Signal"], 2))
            st.markdown(f'<div class="glass"><div class="section-heading">Results — {len(rows)} assets</div>', unsafe_allow_html=True)
            for r in rows:
                sc   = signal_class(r["Signal"])
                tc   = "up" if r["up"] else "down"
                ti   = "📈" if r["Trend"] == "Bullish" else "📉" if r["Trend"] == "Bearish" else "➡️"
                rsi_n = int(r["RSI"]) if r["RSI"].isdigit() else 50
                rsi_c = "#10b981" if rsi_n < 30 else "#ef4444" if rsi_n > 70 else "#f59e0b"
                st.markdown(f"""
                <div class="scan-row">
                    <div style="min-width:72px;">
                        <div style="font-weight:700;color:#fff;font-size:0.85em;">{r['Ticker']}</div>
                        <div style="font-size:0.68em;color:{rsi_c};">RSI {r['RSI']}</div>
                    </div>
                    <div style="min-width:90px;">
                        <div style="color:rgba(255,255,255,0.55);font-size:0.84em;font-variant-numeric:tabular-nums;">{r['Price']}</div>
                        <div class="{tc}" style="font-size:0.76em;">{r['Today']}</div>
                    </div>
                    <div style="flex:1;"><span class="signal-badge {sc}" style="font-size:0.7em;">{r['Signal']}</span></div>
                    <div style="text-align:right;font-size:0.78em;color:rgba(255,255,255,0.38);">
                        {ti} {r['Trend']}<br>
                        <span style="font-size:0.84em;color:rgba(255,255,255,0.22);">{r['Conf']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            if beginner_mode:
                st.markdown('<div class="callout" style="margin-top:8px;">Sorted best to worst signal. <span style="color:#10b981;">Green = bullish</span> · <span style="color:#ef4444;">Red = bearish</span> · <span style="color:#f59e0b;">Yellow = mixed/wait</span>.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — AGENT COUNCIL
# ══════════════════════════════════════════════════════════════════════════════
with tab5:

    # ── Agent roster grid ──
    roster_html = '<div class="agent-roster">'
    for key, ag in AGENTS.items():
        roster_html += f"""
        <div class="agent-card" style="border:1px solid {ag['color']}22;">
            <div style="position:absolute;top:0;left:0;right:0;height:2px;
                 background:linear-gradient(90deg,transparent,{ag['color']}a0,transparent);"></div>
            <div class="agent-avatar">{ag['avatar']}</div>
            <div class="agent-name">{ag['name']}</div>
            <div class="agent-title" style="color:{ag['color']};">{ag['title']}</div>
            <div class="agent-style">{ag['style']}</div>
            <div class="agent-inspired">Inspired by {ag['inspired_by']}</div>
        </div>"""
    st.markdown(roster_html + "</div>", unsafe_allow_html=True)

    if df.empty:
        st.error(f"No data for {ticker}. Select an asset from the sidebar.")
    else:
        sig_c   = generate_signal(df)
        direc_c = predict_direction(df)
        cur     = float(df["Close"].iloc[-1])
        prv     = float(df["Close"].iloc[-2]) if len(df) > 1 else cur
        chg_c   = ((cur - prv) / prv) * 100

        with st.spinner("Assembling the council…"):
            council = run_council(df, ticker, cur, chg_c, sig_c, direc_c)

        cons       = council["consensus"]
        cs         = signal_class(cons)
        avg        = council["avg_score"]
        n_bulls    = len(council["bulls"])
        n_bears    = len(council["bears"])
        bull_names = " · ".join(AGENTS[b]["name"] for b in council["bulls"]) if council["bulls"] else "—"
        bear_names = " · ".join(AGENTS[b]["name"] for b in council["bears"]) if council["bears"] else "—"
        bar_pct    = int((avg + 100) / 2)
        bar_col2   = "#10b981" if avg > 0 else "#ef4444" if avg < 0 else "#f59e0b"

        # ── Council verdict banner ──
        st.markdown(f"""
        <div class="hero-card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:14px;">
                <div style="flex:1;min-width:240px;">
                    <div class="hero-ticker">Council Verdict · {ticker}</div>
                    <div style="margin:10px 0 6px;display:flex;gap:14px;font-size:0.82em;flex-wrap:wrap;">
                        <span>🟢 Bulls: <b style="color:#10b981;">{bull_names}</b></span>
                        <span>🔴 Bears: <b style="color:#ef4444;">{bear_names}</b></span>
                    </div>
                    <div style="font-size:0.79em;color:rgba(255,255,255,0.46);max-width:500px;line-height:1.55;">{council['council_note']}</div>
                    <div style="margin-top:14px;">
                        <div style="display:flex;justify-content:space-between;font-size:0.6em;color:rgba(255,255,255,0.24);margin-bottom:4px;">
                            <span>All Bears</span><span>Neutral</span><span>All Bulls</span>
                        </div>
                        <div class="score-bar-track"><div class="score-bar-fill" style="width:{bar_pct}%;background:{bar_col2};box-shadow:0 0 6px {bar_col2}60;"></div></div>
                    </div>
                </div>
                <div style="text-align:right;display:flex;flex-direction:column;align-items:flex-end;gap:8px;">
                    <span class="signal-badge {cs}" style="font-size:0.9em;padding:7px 20px;">{cons}</span>
                    <div style="font-size:0.74em;color:rgba(255,255,255,0.3);">
                        Avg score <b style="color:#fff;">{avg:+.0f}</b> &nbsp;·&nbsp; {n_bulls} bulls / {n_bears} bears
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Individual verdict cards — 3 × 2 grid ──
        st.markdown('<div class="section-heading">Individual Verdicts</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (key, analysis) in enumerate(council["analyses"].items()):
            ag      = AGENTS[key]
            verdict_word = analysis["verdict"].split("—")[0].split("/")[0].strip() if analysis["verdict"] else "HOLD"
            for token in ["STRONG BUY","STRONG SELL","BUY","SELL","HOLD","AVOID","LONG","SHORT","NEUTRAL","ACCUMULATE","BULLISH","BEARISH","REDUCE","WAIT"]:
                if token in analysis["verdict"].upper():
                    verdict_word = token
                    break
            sc_v    = signal_class(verdict_word)
            is_bull = analysis["score"] > 20
            is_bear = analysis["score"] < -20
            glow    = f"0 0 0 1px {ag['color']}35, 0 8px 32px rgba(0,0,0,0.5), 0 0 28px {ag['color']}10" if is_bull else "0 4px 24px rgba(0,0,0,0.4)"
            bg_tint = f"rgba({ag['color'].lstrip('#')[:2]},{ag['color'].lstrip('#')[2:4]},{ag['color'].lstrip('#')[4:]},0.04)" if is_bull else "rgba(255,255,255,0.025)"

            reasons_html = "".join(
                f'<li style="margin-bottom:5px;color:rgba(255,255,255,0.65);font-size:0.79em;line-height:1.5;">{r}</li>'
                for r in analysis["reasoning"]
            )

            with cols[i % 3]:
                st.markdown(f"""
                <div style="background:{bg_tint};border:1px solid {ag['color']}{'28' if is_bull else '14'};
                     border-radius:20px;padding:17px;margin-bottom:13px;position:relative;overflow:hidden;
                     box-shadow:{glow};">
                    <div style="position:absolute;top:0;left:0;right:0;height:2px;
                         background:linear-gradient(90deg,transparent,{ag['color']}80,transparent);"></div>
                    <!-- header -->
                    <div style="display:flex;align-items:center;gap:9px;margin-bottom:11px;">
                        <span style="font-size:1.55em;">{ag['avatar']}</span>
                        <div style="flex:1;">
                            <div style="font-weight:700;color:#fff;font-size:0.93em;">{ag['name']}</div>
                            <div style="font-size:0.66em;color:{ag['color']};font-weight:600;">{ag['style']}</div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:0.82em;font-weight:700;color:{'#10b981' if is_bull else '#ef4444' if is_bear else '#f59e0b'};">{analysis['score']:+d}</div>
                            <div style="font-size:0.6em;color:rgba(255,255,255,0.25);">pts</div>
                        </div>
                    </div>
                    <!-- score mini bar -->
                    <div class="score-bar-track" style="margin-bottom:10px;">
                        <div class="score-bar-fill" style="width:{int((analysis['score']+100)/2)}%;background:{'#10b981' if is_bull else '#ef4444' if is_bear else '#f59e0b'};"></div>
                    </div>
                    <!-- verdict badge -->
                    <div style="margin-bottom:9px;">
                        <span class="signal-badge {sc_v}" style="font-size:0.68em;">{analysis['verdict'][:40]}</span>
                    </div>
                    <!-- headline -->
                    <div style="font-style:italic;color:rgba(255,255,255,0.82);font-size:0.83em;margin-bottom:10px;
                         padding:8px 10px;border-left:2px solid {ag['color']}60;
                         background:rgba(0,0,0,0.18);border-radius:0 8px 8px 0;line-height:1.5;">
                        "{analysis['headline']}"
                    </div>
                    <!-- reasons -->
                    <ul style="padding-left:14px;margin:0 0 9px 0;">{reasons_html}</ul>
                    <!-- action -->
                    <div style="background:rgba(0,0,0,0.22);border-radius:9px;padding:8px 10px;font-size:0.74em;margin-bottom:5px;line-height:1.5;">
                        <span style="color:rgba(255,255,255,0.32);">Action: </span>
                        <span style="color:#fff;">{analysis['action']}</span>
                    </div>
                    <div style="font-size:0.67em;color:rgba(255,255,255,0.22);line-height:1.4;">⚠️ {analysis['risk_note']}</div>
                </div>
                """, unsafe_allow_html=True)

        # ── Debate section ──
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        if council["disagreements"]:
            st.markdown('<div class="section-heading">🥊 Where They Disagree</div>', unsafe_allow_html=True)
            for d in council["disagreements"]:
                bull_ag = AGENTS[d["bull"]]
                bear_ag = AGENTS[d["bear"]]
                st.markdown(f"""
                <div class="debate-card">
                    <div style="display:flex;align-items:center;gap:7px;margin-bottom:10px;flex-wrap:wrap;">
                        <span style="font-size:1.2em;">{bull_ag['avatar']}</span>
                        <span style="color:{bull_ag['color']};font-weight:700;font-size:0.87em;">{bull_ag['name']}</span>
                        <span style="color:rgba(255,255,255,0.22);font-size:0.75em;padding:2px 8px;
                               background:rgba(255,255,255,0.04);border-radius:100px;">vs</span>
                        <span style="font-size:1.2em;">{bear_ag['avatar']}</span>
                        <span style="color:{bear_ag['color']};font-weight:700;font-size:0.87em;">{bear_ag['name']}</span>
                        <span style="margin-left:auto;font-size:0.67em;color:rgba(255,255,255,0.22);">{d['gap']}pt gap</span>
                    </div>
                    <div style="font-size:0.82em;color:rgba(255,255,255,0.72);line-height:1.7;font-style:italic;
                         padding:10px 13px;background:rgba(0,0,0,0.18);border-radius:10px;">
                        {d['quote']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="callout">
                🤝 <b>Rare unanimity</b> — all six agents are aligned on the same side.
                When traders with radically different strategies agree, pay close attention.
            </div>
            """, unsafe_allow_html=True)

        # ── Ask the Council ──
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">💬 Ask the Council</div>', unsafe_allow_html=True)
        if beginner_mode:
            st.caption(f"Ask all six agents anything about {ticker}. Each answers from their own philosophy — expect very different answers.")

        user_q = st.text_input(
            "Ask",
            placeholder=f'e.g. "Should I buy {ticker}?" · "What is the risk?" · "Will it go up next month?"',
            label_visibility="collapsed",
        )

        if st.button("🎙️ Ask the Council", type="primary", use_container_width=True) and user_q.strip():
            with st.spinner("The council is deliberating…"):
                answers = answer_question(user_q, ticker, council)

            st.markdown(f"""
            <div class="chat-you">
                <div style="font-size:0.68em;color:rgba(255,255,255,0.35);margin-bottom:4px;">You asked:</div>
                {user_q}
            </div>
            """, unsafe_allow_html=True)

            for key, ans in answers.items():
                ag = AGENTS[key]
                st.markdown(f"""
                <div class="chat-agent" style="border-color:{ag['color']};">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                        <span style="font-size:1.2em;">{ag['avatar']}</span>
                        <span style="font-weight:700;color:#fff;font-size:0.88em;">{ag['name']}</span>
                        <span style="font-size:0.64em;color:{ag['color']};background:{ag['color']}14;
                               padding:2px 9px;border-radius:100px;font-weight:600;">{ag['title']}</span>
                    </div>
                    {ans['answer']}
                </div>
                """, unsafe_allow_html=True)

        st.markdown('<div class="disclaimer" style="margin-top:18px;">⚠️ These agents simulate famous trading philosophies for educational purposes only. Not financial advice. Warren Buffett, Paul Tudor Jones, Cathie Wood, George Soros, Ray Dalio, and Jesse Livermore have not endorsed this tool.</div>', unsafe_allow_html=True)
