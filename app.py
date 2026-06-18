import os
import hashlib
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import html, dcc, Input, Output, State, no_update
import dash.dash_table
from flask import Flask

from market_data import (
    get_asset_data, get_multiple_quotes, get_crypto_fear_greed,
    get_ticker_news, get_earnings_date, get_sector_performance,
    POPULAR_STOCKS, POPULAR_ETFS, POPULAR_CRYPTOS,
)
from analysis import add_indicators, generate_signal
from predictor import predict_prices, get_price_targets, predict_direction
from agent_council import run_council, answer_question, AGENTS

# ── Auth config ────────────────────────────────────────────────────────────────
SALT         = os.environ.get("PASSWORD_SALT", "mkt-intel-bosco-2026")
CORRECT_HASH = os.environ.get("PASSWORD_HASH", "9f601391d9e3382148011c6fe206f226dc19765f9952a4a1e56c4d5c74336908")
MAX_ATTEMPTS = 5
LOCKOUT_SECS = 300
SESSION_HOURS = 8

def _hash(pw):
    return hashlib.sha256(f"{SALT}{pw}{SALT}".encode()).hexdigest()

# ── Flask + Dash ───────────────────────────────────────────────────────────────
server = Flask(__name__)
server.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

app = dash.Dash(
    __name__,
    server=server,
    suppress_callback_exceptions=True,
    title="Market Intelligence",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    update_title=None,
)

# ── Helpers ────────────────────────────────────────────────────────────────────
def fmt(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "N/A"
    return f"${p:,.2f}"

def signal_class(s):
    return {
        "STRONG BUY":  "sig-strong-buy",
        "BUY":         "sig-buy",
        "HOLD":        "sig-hold",
        "SELL":        "sig-sell",
        "STRONG SELL": "sig-strong-sell",
    }.get(s, "sig-hold")

def raw(html_string):
    return html.Div(dangerouslySetInnerHTML={"__html": html_string})

# ── Login layout ───────────────────────────────────────────────────────────────
def login_layout():
    return html.Div(className="login-wrapper", children=[
        html.Div(className="login-card", children=[
            html.Div("📈", className="login-icon"),
            html.Div("Market Intelligence", className="login-title"),
            html.Div("Personal trading dashboard — private access", className="login-sub"),
            dcc.Input(
                id="pw-input", type="password", placeholder="Enter your password",
                className="login-input", debounce=True, n_submit=0,
            ),
            html.Button("Unlock Dashboard →", id="login-btn", className="btn-primary",
                        style={"marginTop": "4px"}),
            html.Div(id="login-msg", style={"marginTop": "10px"}),
            dcc.Store(id="login-attempts", data=0),
            dcc.Store(id="lockout-until", data=0),
        ]),
    ])

# ── Main app layout ────────────────────────────────────────────────────────────
def main_layout():
    return html.Div(className="app-shell", children=[
        # Sidebar
        html.Div(className="sidebar", children=[
            html.Div(className="sidebar-logo", children=[
                html.Div("📈", className="sidebar-logo-icon"),
                html.Div([
                    html.Div("Market Intel", className="sidebar-logo-title"),
                    html.Div("Personal Dashboard", className="sidebar-logo-sub"),
                ]),
            ]),
            html.Div("● Active session", className="sidebar-status"),
            html.Div(className="sidebar-divider"),

            html.Label("Asset type", className="sidebar-label"),
            dcc.Dropdown(
                id="asset-type",
                options=[
                    {"label": "📈 Stocks", "value": "stocks"},
                    {"label": "📦 ETFs",   "value": "etfs"},
                    {"label": "₿ Crypto",  "value": "crypto"},
                    {"label": "🔍 Custom", "value": "custom"},
                ],
                value="stocks",
                clearable=False,
                style={"marginBottom": "8px"},
            ),
            html.Div(id="ticker-selector"),

            html.Div(className="sidebar-divider"),
            html.Label("History period", className="sidebar-label"),
            dcc.Dropdown(
                id="period-select",
                options=[{"label": p, "value": p} for p in ["1mo","3mo","6mo","1y","2y"]],
                value="6mo", clearable=False,
                style={"marginBottom": "8px"},
            ),
            html.Label("Forecast days", className="sidebar-label"),
            dcc.Slider(
                id="predict-days", min=3, max=30, step=1, value=7,
                marks={3: "3d", 7: "7d", 14: "14d", 30: "30d"},
                tooltip={"always_visible": False},
            ),

            html.Div(className="sidebar-divider"),
            dcc.Checklist(
                id="beginner-mode",
                options=[{"label": " 💡 Simple explanations", "value": "on"}],
                value=["on"],
                style={"fontSize": "0.82em", "color": "rgba(255,255,255,0.6)", "marginBottom": "10px"},
            ),
            html.Button("🔓 Logout", id="logout-btn", className="btn-primary",
                        style={"background": "rgba(239,68,68,0.1)", "borderColor": "rgba(239,68,68,0.25)"}),
            html.Div(
                "⚠️ For informational purposes only. Not financial advice.",
                className="disclaimer", style={"marginTop": "12px"},
            ),
            dcc.Store(id="active-ticker", data="AAPL"),
        ]),

        # Main area
        html.Div(className="main-area", children=[
            dcc.Tabs(
                id="main-tabs", value="analysis",
                className="dash-tabs",
                children=[
                    dcc.Tab(label="📊  Analysis", value="analysis",
                            className="dash-tab", selected_className="dash-tab--selected"),
                    dcc.Tab(label="🔮  Forecast", value="forecast",
                            className="dash-tab", selected_className="dash-tab--selected"),
                    dcc.Tab(label="🌍  Markets",  value="markets",
                            className="dash-tab", selected_className="dash-tab--selected"),
                    dcc.Tab(label="💼  Watchlist", value="watchlist",
                            className="dash-tab", selected_className="dash-tab--selected"),
                    dcc.Tab(label="🧠  Council",  value="council",
                            className="dash-tab", selected_className="dash-tab--selected"),
                    dcc.Tab(label="📰  News",     value="news",
                            className="dash-tab", selected_className="dash-tab--selected"),
                ],
            ),
            html.Div(id="tab-content"),
            dcc.Store(id="council-store"),
            dcc.Interval(id="price-refresh", interval=60_000, n_intervals=0),
            html.Div(id="live-price-bar"),
        ]),
    ])

# ── Root layout ────────────────────────────────────────────────────────────────
app.layout = html.Div([
    dcc.Location(id="url", refresh=False),
    dcc.Store(id="auth-store", storage_type="session", data={"authenticated": False, "login_time": 0}),
    html.Div(id="page-root"),
])

# ── Auth: render page ──────────────────────────────────────────────────────────
@app.callback(
    Output("page-root", "children"),
    Input("auth-store", "data"),
    Input("url", "pathname"),
)
def render_page(auth_data, pathname):
    if auth_data and auth_data.get("authenticated"):
        elapsed_h = (time.time() - auth_data.get("login_time", 0)) / 3600
        if elapsed_h < SESSION_HOURS:
            return main_layout()
    return login_layout()

# ── Auth: login ────────────────────────────────────────────────────────────────
@app.callback(
    Output("auth-store", "data"),
    Output("login-msg", "children"),
    Output("login-attempts", "data"),
    Output("lockout-until", "data"),
    Input("login-btn", "n_clicks"),
    Input("pw-input", "n_submit"),
    State("pw-input", "value"),
    State("login-attempts", "data"),
    State("lockout-until", "data"),
    State("auth-store", "data"),
    prevent_initial_call=True,
)
def do_login(n_clicks, n_submit, pw, attempts, lockout_until, auth_data):
    if not (n_clicks or n_submit):
        return no_update, no_update, no_update, no_update
    now = time.time()
    if now < (lockout_until or 0):
        remaining = int((lockout_until or 0) - now)
        return no_update, html.Div(f"🔒 Locked out for {remaining}s", className="login-error"), attempts, lockout_until
    if not pw:
        return no_update, html.Div("Enter your password", className="login-error"), attempts, lockout_until
    if _hash(pw) == CORRECT_HASH:
        return {"authenticated": True, "login_time": time.time()}, html.Div("✓ Welcome back!", className="login-success"), 0, 0
    new_attempts = (attempts or 0) + 1
    new_lockout  = (time.time() + LOCKOUT_SECS) if new_attempts >= MAX_ATTEMPTS else lockout_until
    remaining    = MAX_ATTEMPTS - new_attempts
    msg = (f"❌ Wrong password. {remaining} attempt(s) left."
           if remaining > 0 else "🔒 Too many attempts. Locked for 5 minutes.")
    return no_update, html.Div(msg, className="login-error"), new_attempts, new_lockout

# ── Auth: logout ───────────────────────────────────────────────────────────────
@app.callback(
    Output("auth-store", "data", allow_duplicate=True),
    Input("logout-btn", "n_clicks"),
    prevent_initial_call=True,
)
def logout(n):
    if n:
        return {"authenticated": False, "login_time": 0}
    return no_update

# ── Ticker selector ────────────────────────────────────────────────────────────
@app.callback(
    Output("ticker-selector", "children"),
    Input("asset-type", "value"),
)
def update_selector(asset_type):
    if asset_type == "stocks":
        return dcc.Dropdown(
            id="ticker-dropdown",
            options=[{"label": k, "value": v} for k, v in POPULAR_STOCKS.items()],
            value=list(POPULAR_STOCKS.values())[0],
            clearable=False, style={"marginBottom": "8px"},
        )
    elif asset_type == "etfs":
        return dcc.Dropdown(
            id="ticker-dropdown",
            options=[{"label": k, "value": v} for k, v in POPULAR_ETFS.items()],
            value=list(POPULAR_ETFS.values())[0],
            clearable=False, style={"marginBottom": "8px"},
        )
    elif asset_type == "crypto":
        return dcc.Dropdown(
            id="ticker-dropdown",
            options=[{"label": k, "value": v} for k, v in POPULAR_CRYPTOS.items()],
            value=list(POPULAR_CRYPTOS.values())[0],
            clearable=False, style={"marginBottom": "8px"},
        )
    else:
        return dcc.Input(
            id="ticker-dropdown", type="text", value="AAPL",
            placeholder="e.g. TSLA, BTC-USD, QQQ",
            style={"width": "100%", "marginBottom": "8px", "padding": "10px 12px",
                   "borderRadius": "12px", "background": "rgba(255,255,255,0.045)",
                   "border": "1px solid rgba(255,255,255,0.075)",
                   "color": "#fff", "fontFamily": "Inter, sans-serif"},
        )

# ── Active ticker store ────────────────────────────────────────────────────────
@app.callback(
    Output("active-ticker", "data"),
    Input("ticker-dropdown", "value"),
    prevent_initial_call=True,
)
def set_ticker(val):
    return val.upper().strip() if val else "AAPL"

# ── Chart builder ──────────────────────────────────────────────────────────────
def build_chart(df, pred_df):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.58, 0.22, 0.20], vertical_spacing=0.022)

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price",
        increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        increasing_fillcolor="rgba(16,185,129,0.22)", decreasing_fillcolor="rgba(239,68,68,0.22)",
    ), row=1, col=1)

    if "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"],
                                 line=dict(color="rgba(41,151,255,0.18)", width=1),
                                 showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"],
                                 line=dict(color="rgba(41,151,255,0.18)", width=1),
                                 fill="tonexty", fillcolor="rgba(41,151,255,0.035)",
                                 showlegend=False), row=1, col=1)

    for cn, color in [("SMA20", "#f59e0b"), ("SMA50", "#3b82f6"), ("SMA200", "#8b5cf6")]:
        if cn in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[cn],
                                     line=dict(color=color, width=1.5), name=cn), row=1, col=1)

    if "VWAP" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["VWAP"],
                                 line=dict(color="rgba(255,255,255,0.45)", width=1.5, dash="dot"),
                                 name="VWAP"), row=1, col=1)

    if pred_df is not None and not pred_df.empty:
        fig.add_trace(go.Scatter(x=pred_df.index, y=pred_df["Predicted_Price"],
                                 line=dict(color="rgba(255,255,255,0.5)", width=1.8, dash="dash"),
                                 name="Forecast"), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=list(pred_df.index) + list(pred_df.index[::-1]),
            y=list(pred_df["Upper_Bound"]) + list(pred_df["Lower_Bound"][::-1]),
            fill="toself", fillcolor="rgba(255,255,255,0.02)",
            line=dict(color="rgba(0,0,0,0)"), showlegend=False,
        ), row=1, col=1)

    vol_colors = ["rgba(16,185,129,0.45)" if c >= o else "rgba(239,68,68,0.45)"
                  for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"],
                         marker_color=vol_colors, showlegend=False), row=2, col=1)

    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"],
                                 line=dict(color="#f59e0b", width=2),
                                 showlegend=False, name="RSI"), row=3, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,68,68,0.05)", line_width=0, row=3, col=1)
        fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(16,185,129,0.05)", line_width=0, row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="rgba(239,68,68,0.28)", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="rgba(16,185,129,0.28)", row=3, col=1)

    gc = "rgba(255,255,255,0.035)"
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#060a12", plot_bgcolor="#060a12",
        height=560, margin=dict(l=0, r=0, t=14, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        xaxis_rangeslider_visible=False,
        yaxis=dict(gridcolor=gc, zerolinecolor=gc, tickfont=dict(size=10)),
        yaxis2=dict(gridcolor=gc, showticklabels=False),
        yaxis3=dict(gridcolor=gc, range=[0, 100], tickfont=dict(size=10)),
        font=dict(family="Inter", size=10, color="rgba(255,255,255,0.4)"),
    )
    return fig

# ── Tab content ────────────────────────────────────────────────────────────────
@app.callback(
    Output("tab-content", "children"),
    Output("council-store", "data"),
    Input("main-tabs", "value"),
    Input("active-ticker", "data"),
    State("period-select", "value"),
    State("predict-days", "value"),
    State("beginner-mode", "value"),
    State("council-store", "data"),
)
def render_tab(tab, ticker, period, predict_days, beginner_mode, council_store):
    if not ticker:
        return html.Div("Select an asset from the sidebar.",
                        style={"color": "rgba(255,255,255,0.4)", "padding": "40px"}), no_update

    beginner     = bool(beginner_mode)
    predict_days = predict_days or 7
    period       = period or "6mo"

    df_raw = get_asset_data(ticker, period=period)
    if df_raw.empty:
        return html.Div([
            html.H3("No data found"),
            html.P(f"Could not load data for {ticker}. Check the ticker symbol."),
        ], style={"padding": "40px"}), no_update

    df       = add_indicators(df_raw)
    current  = float(df["Close"].iloc[-1])
    prev     = float(df["Close"].iloc[-2]) if len(df) > 1 else current
    chg_pct  = ((current - prev) / prev) * 100
    rsi_val  = float(df["RSI"].iloc[-1]) if "RSI" in df.columns and pd.notna(df["RSI"].iloc[-1]) else 50
    sig      = generate_signal(df)
    direc    = predict_direction(df)
    pred_df  = predict_prices(df, predict_days)

    # ── Analysis ──────────────────────────────────────────────────────────────
    if tab == "analysis":
        arrow    = "▲" if chg_pct >= 0 else "▼"
        chg_cls  = "hero-change-up" if chg_pct >= 0 else "hero-change-down"
        sc       = signal_class(sig["signal"])
        sc_dot   = "dot-green" if sig["score"] > 10 else "dot-red" if sig["score"] < -10 else "dot-yellow"

        macd_v   = float(df["MACD"].iloc[-1])        if "MACD"        in df.columns and pd.notna(df["MACD"].iloc[-1])        else None
        macd_s   = float(df["MACD_Signal"].iloc[-1]) if "MACD_Signal" in df.columns and pd.notna(df["MACD_Signal"].iloc[-1]) else None
        macd_bull = macd_v is not None and macd_s is not None and macd_v > macd_s
        bb_upper = float(df["BB_Upper"].iloc[-1]) if "BB_Upper" in df.columns and pd.notna(df["BB_Upper"].iloc[-1]) else None
        bb_lower = float(df["BB_Lower"].iloc[-1]) if "BB_Lower" in df.columns and pd.notna(df["BB_Lower"].iloc[-1]) else None
        bb_pos   = int(((current - bb_lower) / max(bb_upper - bb_lower, 0.01)) * 100) if bb_upper and bb_lower else 50
        high52   = float(df["High"].tail(252).max()) if "High" in df.columns else current
        low52    = float(df["Low"].tail(252).min())  if "Low"  in df.columns else current
        from_high = ((current - high52) / high52) * 100
        bb_lbl   = "Near Top" if bb_pos > 75 else "Near Low" if bb_pos < 25 else "Mid Range"
        macd_lbl = "↑ Bullish" if macd_bull else "↓ Bearish"
        macd_col = "#10b981" if macd_bull else "#ef4444"
        rsi_col  = "#10b981" if rsi_val < 30 else "#ef4444" if rsi_val > 70 else "#f59e0b"
        fh_col   = "#10b981" if from_high > -5 else "#ef4444"
        pct_fill = int((sig["score"] + 100) / 2)
        bar_c    = "#10b981" if sig["score"] > 0 else "#ef4444" if sig["score"] < 0 else "#f59e0b"
        rsi_label = "Oversold" if rsi_val < 30 else "Overbought" if rsi_val > 70 else "Neutral"

        if sig["signal"] == "STRONG BUY":
            plain_signal = f"🟢 <b>Strong opportunity</b> — multiple indicators aligned bullish on {ticker}."
        elif sig["signal"] == "BUY":
            plain_signal = f"🟢 <b>{ticker} leans bullish</b> — more signals positive than negative."
        elif sig["signal"] == "STRONG SELL":
            plain_signal = f"🔴 <b>High risk right now</b> — most indicators pointing down on {ticker}."
        elif sig["signal"] == "SELL":
            plain_signal = f"🔴 <b>{ticker} is showing weakness</b> — more signals down than up."
        else:
            plain_signal = f"🟡 <b>Mixed signals on {ticker}</b> — no clear direction yet."

        if rsi_val < 30:
            rsi_note = f"RSI {rsi_val:.0f} — dropped fast. Bounce often due (oversold)."
        elif rsi_val < 45:
            rsi_note = f"RSI {rsi_val:.0f} — price has been soft."
        elif rsi_val < 55:
            rsi_note = f"RSI {rsi_val:.0f} — neutral."
        elif rsi_val < 70:
            rsi_note = f"RSI {rsi_val:.0f} — momentum rising, getting warm."
        else:
            rsi_note = f"RSI {rsi_val:.0f} — risen fast. Pullback may be near."

        if direc["direction"] == "Bullish":
            dir_note = f"📈 Trend pointing <b>UP</b> ({direc['confidence']}% confidence)"
        elif direc["direction"] == "Bearish":
            dir_note = f"📉 Trend pointing <b>DOWN</b> ({direc['confidence']}% confidence)"
        else:
            dir_note = "➡️ Moving <b>sideways</b> — no strong trend"

        targets   = get_price_targets(df, current)
        t1_pct    = (targets["target_1"]  - current) / current * 100 if targets else 0
        sl_pct    = (targets["stop_loss"] - current) / current * 100 if targets else 0
        support_v = fmt(targets["support"])    if targets else "N/A"
        resist_v  = fmt(targets["resistance"]) if targets else "N/A"
        target1_v = fmt(targets["target_1"])   if targets else "N/A"
        stoploss_v = fmt(targets["stop_loss"]) if targets else "N/A"

        bull_r = [r for r in sig.get("reasons", [])
                  if any(w in r.lower() for w in ["bullish","oversold","above","golden","cross"])
                  and "bearish" not in r.lower()]
        bear_r    = [r for r in sig.get("reasons", []) if r not in bull_r]
        tags_html = "".join(f'<span class="tag-bull">✓ {r}</span>' for r in bull_r)
        tags_html += "".join(f'<span class="tag-bear">✗ {r}</span>' for r in bear_r)

        chart_fig = build_chart(df, pred_df)

        content = html.Div([
            raw(f"""
            <div class="hero-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:18px;">
                    <div>
                        <div class="hero-ticker">{ticker} &nbsp;·&nbsp; {period} view</div>
                        <div class="hero-price">{fmt(current)}</div>
                        <div class="{chg_cls}">{arrow} {abs(chg_pct):.2f}% today</div>
                    </div>
                    <div style="display:flex;flex-direction:column;align-items:flex-end;gap:10px;">
                        <span class="signal-badge {sc}"><span class="dot {sc_dot}"></span>{sig['signal']}</span>
                        <div style="font-size:0.75em;color:rgba(255,255,255,0.32);">
                            Score <b style="color:#fff;">{sig['score']:+d}</b>/100 &nbsp;·&nbsp;
                            Trend <b style="color:#fff;">{direc['direction']}</b> ({direc['confidence']}%)
                        </div>
                    </div>
                </div>
                <div style="margin-top:16px;">
                    <div style="display:flex;justify-content:space-between;font-size:0.6em;color:rgba(255,255,255,0.25);margin-bottom:4px;">
                        <span>Bearish</span><span>Neutral</span><span>Bullish</span>
                    </div>
                    <div class="score-bar-track">
                        <div class="score-bar-fill" style="width:{pct_fill}%;background:{bar_c};"></div>
                    </div>
                </div>
                <div style="display:flex;gap:8px;margin-top:16px;flex-wrap:wrap;">
                    <div class="metric-pill">
                        <div class="mp-label">RSI (14)</div>
                        <div class="mp-value" style="color:{rsi_col};">{rsi_val:.1f}</div>
                        <div class="mp-sub">{rsi_label}</div>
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
            """),

            raw(f'<div class="callout"><div class="callout-headline">🤖 Plain English</div>'
                f'<p style="margin:0 0 5px;">{plain_signal}</p>'
                f'<p style="margin:0 0 4px;">{dir_note}</p>'
                f'<p style="margin:0;font-size:0.85em;color:rgba(255,255,255,0.4);">{rsi_note}</p></div>')
            if beginner else html.Div(),

            html.Div(style={"display": "grid", "gridTemplateColumns": "68fr 32fr", "gap": "16px"}, children=[
                html.Div([
                    dcc.Graph(figure=chart_fig, config={"displayModeBar": False}, style={"height": "560px"}),
                ]),
                html.Div([
                    html.Div(className="glass", style={"padding": "15px 16px"}, children=[
                        raw('<div class="section-heading">Why this signal</div>'),
                        raw(tags_html),
                    ]) if tags_html else html.Div(),

                    html.Div(className="glass", style={"padding": "15px 16px"}, children=[
                        raw('<div class="section-heading">Price Levels</div>'),
                        raw(f"""
                        <div class="price-grid">
                            <div class="price-grid-item" style="background:rgba(16,185,129,0.07);border:1px solid rgba(16,185,129,0.16);">
                                <div class="pg-label">Support</div>
                                <div class="pg-value" style="color:#10b981;">{support_v}</div>
                            </div>
                            <div class="price-grid-item" style="background:rgba(239,68,68,0.07);border:1px solid rgba(239,68,68,0.16);">
                                <div class="pg-label">Resistance</div>
                                <div class="pg-value" style="color:#ef4444;">{resist_v}</div>
                            </div>
                            <div class="price-grid-item" style="background:rgba(41,151,255,0.07);border:1px solid rgba(41,151,255,0.16);">
                                <div class="pg-label">Target</div>
                                <div class="pg-value" style="color:#3b82f6;">{target1_v}</div>
                                <div class="pg-pct" style="color:#3b82f6;">{t1_pct:+.1f}%</div>
                            </div>
                            <div class="price-grid-item" style="background:rgba(245,158,11,0.07);border:1px solid rgba(245,158,11,0.16);">
                                <div class="pg-label">Stop Loss</div>
                                <div class="pg-value" style="color:#f59e0b;">{stoploss_v}</div>
                                <div class="pg-pct" style="color:#f59e0b;">{sl_pct:+.1f}%</div>
                            </div>
                        </div>
                        """),
                    ]) if targets else html.Div(),

                    # Position size calculator
                    html.Div(className="glass", style={"padding": "15px 16px"}, children=[
                        raw('<div class="section-heading">Position Sizing</div>'),
                        html.Div(style={"fontSize": "0.75em", "color": "rgba(255,255,255,0.35)", "marginBottom": "10px"},
                                 children="Risk-based calculator"),
                        dcc.Input(id="ps-account", type="number", placeholder="Account size ($)",
                                  value=10000, min=100,
                                  style={"width": "100%", "marginBottom": "7px", "padding": "8px 10px",
                                         "borderRadius": "10px", "background": "rgba(255,255,255,0.045)",
                                         "border": "1px solid rgba(255,255,255,0.075)",
                                         "color": "#fff", "fontFamily": "Inter, sans-serif", "fontSize": "13px"}),
                        dcc.Input(id="ps-risk", type="number", placeholder="Risk per trade (%)",
                                  value=1, min=0.1, max=10, step=0.1,
                                  style={"width": "100%", "marginBottom": "7px", "padding": "8px 10px",
                                         "borderRadius": "10px", "background": "rgba(255,255,255,0.045)",
                                         "border": "1px solid rgba(255,255,255,0.075)",
                                         "color": "#fff", "fontFamily": "Inter, sans-serif", "fontSize": "13px"}),
                        dcc.Input(id="ps-stop", type="number", placeholder="Stop loss (%)",
                                  value=abs(sl_pct) if targets else 5, min=0.1, max=50, step=0.1,
                                  style={"width": "100%", "marginBottom": "10px", "padding": "8px 10px",
                                         "borderRadius": "10px", "background": "rgba(255,255,255,0.045)",
                                         "border": "1px solid rgba(255,255,255,0.075)",
                                         "color": "#fff", "fontFamily": "Inter, sans-serif", "fontSize": "13px"}),
                        html.Div(id="ps-result"),
                    ]),
                ]),
            ]),
        ])
        return content, no_update

    # ── Forecast ──────────────────────────────────────────────────────────────
    elif tab == "forecast":
        df_long_raw = get_asset_data(ticker, period="1y")
        df_long     = add_indicators(df_long_raw) if not df_long_raw.empty else df
        pred_long   = predict_prices(df_long, predict_days)
        direc_long  = predict_direction(df_long)
        cur_f       = float(df_long["Close"].iloc[-1])

        if pred_long is None or pred_long.empty:
            return html.Div("Not enough history to forecast.",
                            style={"padding": "40px", "color": "rgba(255,255,255,0.4)"}), no_update

        final_pred = float(pred_long["Predicted_Price"].iloc[-1])
        pred_chg   = ((final_pred - cur_f) / cur_f) * 100
        upper_pred = float(pred_long["Upper_Bound"].iloc[-1])
        lower_pred = float(pred_long["Lower_Bound"].iloc[-1])
        arrow_f    = "▲" if pred_chg >= 0 else "▼"
        chg_col_f  = "#10b981" if pred_chg >= 0 else "#ef4444"
        sc_up      = ((upper_pred - cur_f) / cur_f) * 100
        sc_dn      = ((lower_pred - cur_f) / cur_f) * 100

        fig2 = go.Figure()
        last60 = df_long.tail(60)
        fig2.add_trace(go.Scatter(
            x=last60.index, y=last60["Close"].values.flatten(),
            line=dict(color="#3b82f6", width=2.5), name="Historical",
            fill="tozeroy", fillcolor="rgba(59,130,246,0.055)",
        ))
        fig2.add_trace(go.Scatter(
            x=[df_long.index[-1], pred_long.index[0]],
            y=[cur_f, float(pred_long["Predicted_Price"].iloc[0])],
            line=dict(color="rgba(255,255,255,0.15)", width=1.5, dash="dot"), showlegend=False,
        ))
        fig2.add_trace(go.Scatter(
            x=list(pred_long.index) + list(pred_long.index[::-1]),
            y=list(pred_long["Upper_Bound"]) + list(pred_long["Lower_Bound"][::-1]),
            fill="toself", fillcolor="rgba(255,255,255,0.04)",
            line=dict(color="rgba(0,0,0,0)"), name="Range",
        ))
        fig2.add_trace(go.Scatter(
            x=pred_long.index, y=pred_long["Predicted_Price"],
            line=dict(color="#fff", width=2.5, dash="dash"), name="Base",
        ))
        fig2.add_trace(go.Scatter(
            x=pred_long.index, y=pred_long["Upper_Bound"],
            line=dict(color="#10b981", width=1.5, dash="dot"), name="Bull",
        ))
        fig2.add_trace(go.Scatter(
            x=pred_long.index, y=pred_long["Lower_Bound"],
            line=dict(color="#ef4444", width=1.5, dash="dot"), name="Bear",
        ))
        fig2.add_vline(
            x=str(df_long.index[-1]), line_dash="dot", line_color="rgba(255,255,255,0.16)",
            annotation_text="Today", annotation_font_color="rgba(255,255,255,0.3)",
        )
        fig2.update_layout(
            template="plotly_dark", height=380,
            paper_bgcolor="#060a12", plot_bgcolor="#060a12",
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
            yaxis=dict(gridcolor="rgba(255,255,255,0.035)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.035)"),
            font=dict(family="Inter", size=10, color="rgba(255,255,255,0.4)"),
        )

        tbl        = pred_long.copy()
        tbl["Change %"] = ((tbl["Predicted_Price"] - cur_f) / cur_f * 100).round(2).astype(str) + "%"
        tbl["Price"]    = tbl["Predicted_Price"].apply(fmt)
        tbl["Low"]      = tbl["Lower_Bound"].apply(fmt)
        tbl["High"]     = tbl["Upper_Bound"].apply(fmt)
        tbl.index       = tbl.index.strftime("%a %b %d")
        tbl_data        = tbl[["Price","Low","High","Change %"]].reset_index().rename(columns={"index": "Date"}).to_dict("records")

        content = html.Div([
            raw(f"""
            <div class="hero-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:18px;">
                    <div>
                        <div class="hero-ticker">{ticker} &nbsp;·&nbsp; {predict_days}-Day Forecast</div>
                        <div class="hero-price">{fmt(final_pred)}</div>
                        <div style="font-size:1em;font-weight:600;color:{chg_col_f};margin-top:7px;">
                            {arrow_f} {abs(pred_chg):.2f}% from today ({fmt(cur_f)})
                        </div>
                    </div>
                    <div style="display:flex;gap:10px;flex-wrap:wrap;">
                        <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.2);border-radius:16px;padding:12px 16px;text-align:center;">
                            <div style="font-size:0.62em;color:rgba(255,255,255,0.3);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px;">Bull Case</div>
                            <div style="font-size:1.05em;font-weight:700;color:#10b981;">{fmt(upper_pred)}</div>
                            <div style="font-size:0.7em;color:#10b981;">{sc_up:+.1f}%</div>
                        </div>
                        <div style="background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.2);border-radius:16px;padding:12px 16px;text-align:center;">
                            <div style="font-size:0.62em;color:rgba(255,255,255,0.3);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px;">Bear Case</div>
                            <div style="font-size:1.05em;font-weight:700;color:#ef4444;">{fmt(lower_pred)}</div>
                            <div style="font-size:0.7em;color:#ef4444;">{sc_dn:+.1f}%</div>
                        </div>
                    </div>
                </div>
                <div style="margin-top:12px;font-size:0.76em;color:rgba(255,255,255,0.32);">
                    Trend: <b style="color:#fff;">{direc_long['direction']}</b> &nbsp;·&nbsp;
                    Confidence: <b style="color:#fff;">{direc_long['confidence']}%</b> &nbsp;·&nbsp;
                    Model: Linear Regression (60-day window)
                </div>
            </div>
            """),
            dcc.Graph(figure=fig2, config={"displayModeBar": False}),
            html.Div(className="glass", children=[
                raw('<div class="section-heading">Day-by-Day Forecast</div>'),
                dash.dash_table.DataTable(
                    data=tbl_data,
                    columns=[{"name": c, "id": c} for c in ["Date","Price","Low","High","Change %"]],
                    style_table={"overflowX": "auto"},
                    style_cell={
                        "backgroundColor": "transparent",
                        "color": "rgba(255,255,255,0.75)",
                        "border": "1px solid rgba(255,255,255,0.06)",
                        "padding": "8px 12px",
                        "fontFamily": "Inter, sans-serif",
                        "fontSize": "13px",
                    },
                    style_header={
                        "backgroundColor": "rgba(255,255,255,0.04)",
                        "color": "rgba(255,255,255,0.4)",
                        "fontWeight": "600",
                        "textTransform": "uppercase",
                        "letterSpacing": "1.5px",
                        "fontSize": "11px",
                        "border": "1px solid rgba(255,255,255,0.06)",
                    },
                ),
            ]),
        ])
        return content, no_update

    # ── Markets ───────────────────────────────────────────────────────────────
    elif tab == "markets":
        fg       = get_crypto_fear_greed()
        fg_val   = fg["value"]
        fg_color, fg_label = "#f59e0b", "Neutral"
        for lo, hi, c, lbl in [(0,25,"#ef4444","Extreme Fear"),(25,45,"#f97316","Fear"),
                                 (45,55,"#f59e0b","Neutral"),(55,75,"#22c55e","Greed"),
                                 (75,101,"#10b981","Extreme Greed")]:
            if lo <= fg_val < hi:
                fg_color, fg_label = c, lbl
                break
        fg_left = max(2, min(98, fg_val))

        cols_content = []
        for title, icon, tickers_list in [
            ("Stocks", "📈", list(POPULAR_STOCKS.values())[:10]),
            ("ETFs",   "📦", list(POPULAR_ETFS.values())[:10]),
            ("Crypto", "₿",  list(POPULAR_CRYPTOS.values())[:10]),
        ]:
            quotes    = get_multiple_quotes(tickers_list)
            rows_html = ""
            if not quotes.empty:
                for _, row in quotes.iterrows():
                    c_pct = row["Change %"]
                    cls   = "up" if c_pct >= 0 else "down"
                    arr   = "▲" if c_pct >= 0 else "▼"
                    lbl_t = row["Ticker"].replace("-USD", "")
                    rows_html += (f'<div class="t-row">'
                                  f'<span class="t-name">{lbl_t}</span>'
                                  f'<span class="t-price">${row["Price"]:,.2f}</span>'
                                  f'<span class="{cls}">{arr} {abs(c_pct):.2f}%</span>'
                                  f'</div>')
            cols_content.append(html.Div(style={"flex": "1"}, children=[
                raw(f'<div class="glass" style="padding:16px 18px;">'
                    f'<div class="section-heading">{icon} {title}</div>{rows_html}</div>'),
            ]))

        sectors = get_sector_performance()
        sector_cells = ""
        for s in sectors:
            intensity = min(abs(s["change"]) / 3, 1)
            if s["change"] > 0:
                bg = f"rgba(16,185,129,{0.06 + intensity * 0.22})"
                bd = f"rgba(16,185,129,{0.15 + intensity * 0.3})"
                tc = "#10b981"
            elif s["change"] < 0:
                bg = f"rgba(239,68,68,{0.06 + intensity * 0.22})"
                bd = f"rgba(239,68,68,{0.15 + intensity * 0.3})"
                tc = "#ef4444"
            else:
                bg, bd, tc = "rgba(255,255,255,0.03)", "rgba(255,255,255,0.08)", "#f59e0b"
            arr = "▲" if s["change"] > 0 else "▼" if s["change"] < 0 else "—"
            sector_cells += (
                f'<div style="background:{bg};border:1px solid {bd};border-radius:12px;padding:10px 12px;text-align:center;">'
                f'<div style="font-size:0.65em;color:rgba(255,255,255,0.4);margin-bottom:3px;">{s["name"]}</div>'
                f'<div style="font-size:1em;font-weight:700;color:{tc};">{arr} {abs(s["change"]):.2f}%</div>'
                f'</div>'
            )

        content = html.Div([
            raw(f'<div class="glass" style="padding:16px 18px;">'
                f'<div class="section-heading">Sector Performance (1D)</div>'
                f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(90px,1fr));gap:8px;">'
                f'{sector_cells}</div></div>'),
            raw(f"""
            <div class="fg-gauge">
                <div style="font-size:0.65em;text-transform:uppercase;letter-spacing:3px;color:rgba(255,255,255,0.3);margin-bottom:4px;">Crypto Fear &amp; Greed Index</div>
                <div class="fg-number" style="color:{fg_color};">{fg_val}</div>
                <div style="margin:8px 0 18px;">
                    <span class="signal-badge" style="background:{fg_color}16;border:1.5px solid {fg_color}40;color:{fg_color};">{fg_label}</span>
                </div>
                <div style="position:relative;margin:0 4px 8px;">
                    <div style="height:6px;border-radius:100px;background:linear-gradient(90deg,#ef4444,#f97316 25%,#f59e0b 50%,#22c55e 75%,#10b981);opacity:0.4;"></div>
                    <div style="position:absolute;top:-5px;left:{fg_left}%;transform:translateX(-50%);width:16px;height:16px;background:#fff;border-radius:50%;box-shadow:0 0 12px {fg_color},0 0 4px rgba(255,255,255,0.5);"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.64em;color:rgba(255,255,255,0.24);margin-top:10px;">
                    <span>Extreme Fear</span><span>Neutral</span><span>Extreme Greed</span>
                </div>
            </div>
            """),
            html.Div(style={"display": "flex", "gap": "14px"}, children=cols_content),
        ])
        return content, no_update

    # ── Watchlist ─────────────────────────────────────────────────────────────
    elif tab == "watchlist":
        content = html.Div([
            html.Div(className="glass", children=[
                raw('<div class="section-heading">Multi-Asset Scanner</div>'),
                dcc.Textarea(
                    id="wl-input",
                    value="AAPL, NVDA, TSLA, META, AMZN, SPY, QQQ, GLD, BTC-USD, ETH-USD, SOL-USD, DOGE-USD",
                    style={"width": "100%", "height": "60px", "padding": "10px 12px",
                           "borderRadius": "12px", "background": "rgba(255,255,255,0.045)",
                           "border": "1px solid rgba(255,255,255,0.075)",
                           "color": "#fff", "fontFamily": "Inter, sans-serif",
                           "fontSize": "13px", "resize": "vertical", "marginBottom": "10px"},
                ),
                html.Button("🔍 Scan All Assets", id="scan-btn", className="btn-primary"),
            ]),
            html.Div(id="scan-results"),
        ])
        return content, no_update

    # ── Council ───────────────────────────────────────────────────────────────
    elif tab == "council":
        council    = run_council(df, ticker, current, chg_pct, sig, direc)
        cons       = council["consensus"]
        cs         = signal_class(cons)
        avg        = council["avg_score"]
        n_bulls    = len(council["bulls"])
        n_bears    = len(council["bears"])
        bull_names = " · ".join(AGENTS[b]["name"] for b in council["bulls"]) or "—"
        bear_names = " · ".join(AGENTS[b]["name"] for b in council["bears"]) or "—"
        bar_pct    = int((avg + 100) / 2)
        bar_col2   = "#10b981" if avg > 0 else "#ef4444" if avg < 0 else "#f59e0b"

        roster_html = '<div class="agent-roster">'
        for key, ag in AGENTS.items():
            roster_html += (
                f'<div class="agent-card" style="border:1px solid {ag["color"]}22;">'
                f'<div style="position:absolute;top:0;left:0;right:0;height:2px;'
                f'background:linear-gradient(90deg,transparent,{ag["color"]}a0,transparent);"></div>'
                f'<div class="agent-avatar">{ag["avatar"]}</div>'
                f'<div class="agent-name">{ag["name"]}</div>'
                f'<div class="agent-title" style="color:{ag["color"]};">{ag["title"]}</div>'
                f'<div class="agent-style">{ag["style"]}</div>'
                f'<div class="agent-inspired">Inspired by {ag["inspired_by"]}</div>'
                f'</div>'
            )
        roster_html += "</div>"

        cols_v = [[], [], []]
        for i, (key, analysis) in enumerate(council["analyses"].items()):
            ag        = AGENTS[key]
            is_bull   = analysis["score"] > 20
            is_bear   = analysis["score"] < -20
            glow      = (f"0 0 0 1px {ag['color']}35,0 8px 32px rgba(0,0,0,0.5),0 0 28px {ag['color']}10"
                         if is_bull else "0 4px 24px rgba(0,0,0,0.4)")
            verdict_word = "HOLD"
            for token in ["STRONG BUY","STRONG SELL","BUY","SELL","HOLD","AVOID","LONG","SHORT","NEUTRAL","ACCUMULATE","REDUCE","WAIT"]:
                if token in analysis["verdict"].upper():
                    verdict_word = token
                    break
            sc_v      = signal_class(verdict_word)
            reasons   = "".join(
                f'<li style="margin-bottom:5px;color:rgba(255,255,255,0.65);font-size:0.79em;line-height:1.5;">{r}</li>'
                for r in analysis["reasoning"]
            )
            score_pct = int((analysis["score"] + 100) / 2)
            sc_color  = "#10b981" if is_bull else "#ef4444" if is_bear else "#f59e0b"
            ba        = "28" if is_bull else "14"
            card_html = (
                f'<div style="background:rgba(255,255,255,0.03);border:1px solid {ag["color"]}{ba};'
                f'border-radius:20px;padding:17px;margin-bottom:13px;position:relative;overflow:hidden;box-shadow:{glow};">'
                f'<div style="position:absolute;top:0;left:0;right:0;height:2px;'
                f'background:linear-gradient(90deg,transparent,{ag["color"]}80,transparent);"></div>'
                f'<div style="display:flex;align-items:center;gap:9px;margin-bottom:11px;">'
                f'<span style="font-size:1.5em;">{ag["avatar"]}</span>'
                f'<div style="flex:1;">'
                f'<div style="font-weight:700;color:#fff;font-size:0.92em;">{ag["name"]}</div>'
                f'<div style="font-size:0.65em;color:{ag["color"]};font-weight:600;">{ag["style"]}</div>'
                f'</div>'
                f'<div style="text-align:right;">'
                f'<div style="font-size:0.82em;font-weight:700;color:{sc_color};">{analysis["score"]:+d}</div>'
                f'<div style="font-size:0.58em;color:rgba(255,255,255,0.25);">pts</div>'
                f'</div></div>'
                f'<div class="score-bar-track" style="margin-bottom:10px;">'
                f'<div class="score-bar-fill" style="width:{score_pct}%;background:{sc_color};"></div></div>'
                f'<div style="margin-bottom:9px;">'
                f'<span class="signal-badge {sc_v}" style="font-size:0.67em;">{analysis["verdict"][:40]}</span></div>'
                f'<div style="font-style:italic;color:rgba(255,255,255,0.82);font-size:0.82em;margin-bottom:10px;'
                f'padding:8px 10px;border-left:2px solid {ag["color"]}60;background:rgba(0,0,0,0.18);'
                f'border-radius:0 8px 8px 0;line-height:1.5;">"{analysis["headline"]}"</div>'
                f'<ul style="padding-left:14px;margin:0 0 9px 0;">{reasons}</ul>'
                f'<div style="background:rgba(0,0,0,0.22);border-radius:9px;padding:8px 10px;font-size:0.73em;'
                f'margin-bottom:5px;line-height:1.5;">'
                f'<span style="color:rgba(255,255,255,0.32);">Action: </span>'
                f'<span style="color:#fff;">{analysis["action"]}</span></div>'
                f'<div style="font-size:0.65em;color:rgba(255,255,255,0.22);">&#9888; {analysis["risk_note"]}</div>'
                f'</div>'
            )
            cols_v[i % 3].append(raw(card_html))

        debates_html = ""
        for d in council["disagreements"]:
            bull_ag = AGENTS[d["bull"]]
            bear_ag = AGENTS[d["bear"]]
            debates_html += (
                f'<div class="debate-card">'
                f'<div style="display:flex;align-items:center;gap:7px;margin-bottom:10px;flex-wrap:wrap;">'
                f'<span style="font-size:1.2em;">{bull_ag["avatar"]}</span>'
                f'<span style="color:{bull_ag["color"]};font-weight:700;font-size:0.87em;">{bull_ag["name"]}</span>'
                f'<span style="color:rgba(255,255,255,0.22);font-size:0.75em;padding:2px 8px;'
                f'background:rgba(255,255,255,0.04);border-radius:100px;">vs</span>'
                f'<span style="font-size:1.2em;">{bear_ag["avatar"]}</span>'
                f'<span style="color:{bear_ag["color"]};font-weight:700;font-size:0.87em;">{bear_ag["name"]}</span>'
                f'<span style="margin-left:auto;font-size:0.65em;color:rgba(255,255,255,0.22);">{d["gap"]}pt gap</span>'
                f'</div>'
                f'<div style="font-size:0.82em;color:rgba(255,255,255,0.72);line-height:1.7;font-style:italic;'
                f'padding:10px 13px;background:rgba(0,0,0,0.18);border-radius:10px;">{d["quote"]}</div>'
                f'</div>'
            )

        council_store_data = {"ticker": ticker, "current": current, "chg_pct": chg_pct}

        content = html.Div([
            raw(roster_html),
            raw(f"""
            <div class="hero-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:14px;">
                    <div style="flex:1;min-width:240px;">
                        <div class="hero-ticker">Council Verdict &nbsp;·&nbsp; {ticker}</div>
                        <div style="margin:10px 0 6px;display:flex;gap:14px;font-size:0.82em;flex-wrap:wrap;">
                            <span>Bulls: <b style="color:#10b981;">{bull_names}</b></span>
                            <span>Bears: <b style="color:#ef4444;">{bear_names}</b></span>
                        </div>
                        <div style="font-size:0.79em;color:rgba(255,255,255,0.46);max-width:500px;line-height:1.55;">{council['council_note']}</div>
                        <div style="margin-top:14px;">
                            <div style="display:flex;justify-content:space-between;font-size:0.6em;color:rgba(255,255,255,0.24);margin-bottom:4px;">
                                <span>All Bears</span><span>Neutral</span><span>All Bulls</span>
                            </div>
                            <div class="score-bar-track">
                                <div class="score-bar-fill" style="width:{bar_pct}%;background:{bar_col2};"></div>
                            </div>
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
            """),
            raw('<div class="section-heading">Individual Verdicts</div>'),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(3, 1fr)", "gap": "12px"},
                children=[html.Div(cols_v[0]), html.Div(cols_v[1]), html.Div(cols_v[2])],
            ),
            raw('<div class="divider"></div>'),
            raw(f'<div class="section-heading">Where They Disagree</div>{debates_html}')
            if debates_html
            else raw('<div class="callout"><b>Rare unanimity</b> — all six agents aligned.</div>'),
            raw('<div class="divider"></div>'),
            raw('<div class="section-heading">Ask the Council</div>'),
            dcc.Input(
                id="council-q", type="text",
                placeholder=f'e.g. "Should I buy {ticker}?" · "What is the risk?"',
                style={"width": "100%", "padding": "12px 14px", "borderRadius": "12px",
                       "background": "rgba(255,255,255,0.045)",
                       "border": "1px solid rgba(255,255,255,0.075)",
                       "color": "#fff", "fontFamily": "Inter, sans-serif",
                       "fontSize": "14px", "marginBottom": "10px"},
            ),
            html.Button("Ask the Council", id="ask-btn", className="btn-primary"),
            html.Div(id="council-answers", style={"marginTop": "16px"}),
            raw('<div class="disclaimer" style="margin-top:18px;">These agents simulate famous trading philosophies for educational purposes only. Not financial advice.</div>'),
        ])
        return content, council_store_data

    # ── News ─────────────────────────────────────────────────────────────────
    elif tab == "news":
        news_items = get_ticker_news(ticker, limit=15)
        earn_date  = get_earnings_date(ticker)

        if not news_items:
            return html.Div(className="glass", style={"padding": "30px", "textAlign": "center"}, children=[
                html.Div("📭", style={"fontSize": "3em", "marginBottom": "12px"}),
                html.Div("No recent news found for " + ticker, style={"color": "rgba(255,255,255,0.4)"}),
            ]), no_update

        pos_count  = sum(1 for n in news_items if n["sentiment"] == "positive")
        neg_count  = sum(1 for n in news_items if n["sentiment"] == "negative")
        neu_count  = len(news_items) - pos_count - neg_count
        total      = len(news_items)
        net_sent   = pos_count - neg_count
        sent_label = "Bullish" if net_sent > 2 else "Bearish" if net_sent < -2 else "Mixed"
        sent_color = "#10b981" if net_sent > 2 else "#ef4444" if net_sent < -2 else "#f59e0b"

        cards_html = ""
        for n in news_items:
            sc    = "✅" if n["sentiment"] == "positive" else "❌" if n["sentiment"] == "negative" else "➖"
            sc_c  = "#10b981" if n["sentiment"] == "positive" else "#ef4444" if n["sentiment"] == "negative" else "#f59e0b"
            sc_bg = "rgba(16,185,129,0.07)" if n["sentiment"] == "positive" else "rgba(239,68,68,0.07)" if n["sentiment"] == "negative" else "rgba(245,158,11,0.07)"
            sc_bd = "rgba(16,185,129,0.2)" if n["sentiment"] == "positive" else "rgba(239,68,68,0.2)" if n["sentiment"] == "negative" else "rgba(245,158,11,0.2)"
            link_open  = f'<a href="{n["link"]}" target="_blank" style="text-decoration:none;">' if n["link"] else "<span>"
            link_close = "</a>" if n["link"] else "</span>"
            cards_html += (
                f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.065);'
                f'border-radius:16px;padding:14px 16px;margin-bottom:10px;">'
                f'<div style="display:flex;align-items:flex-start;gap:12px;">'
                f'<div style="background:{sc_bg};border:1px solid {sc_bd};border-radius:10px;padding:6px 10px;'
                f'font-size:0.7em;font-weight:700;color:{sc_c};white-space:nowrap;margin-top:2px;">{sc} {n["sentiment"].title()}</div>'
                f'<div style="flex:1;">'
                f'{link_open}<div style="font-weight:600;color:#fff;font-size:0.9em;line-height:1.4;margin-bottom:5px;">'
                f'{n["title"]}</div>{link_close}'
                f'<div style="font-size:0.78em;color:rgba(255,255,255,0.42);line-height:1.5;">{n["summary"]}</div>'
                f'<div style="margin-top:6px;font-size:0.65em;color:rgba(255,255,255,0.22);">'
                f'{n["source"]}{"  ·  " + n["pub_date"] if n["pub_date"] else ""}</div>'
                f'</div></div></div>'
            )

        content = html.Div([
            raw(f"""
            <div class="hero-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:14px;">
                    <div>
                        <div class="hero-ticker">{ticker} &nbsp;·&nbsp; News &amp; Sentiment</div>
                        <div style="margin-top:10px;display:flex;gap:10px;flex-wrap:wrap;">
                            <div class="metric-pill">
                                <div class="mp-label">Sentiment</div>
                                <div class="mp-value" style="color:{sent_color};">{sent_label}</div>
                                <div class="mp-sub">{pos_count} pos / {neg_count} neg / {neu_count} neutral</div>
                            </div>
                            <div class="metric-pill">
                                <div class="mp-label">Articles</div>
                                <div class="mp-value">{total}</div>
                                <div class="mp-sub">Last 72h</div>
                            </div>
                            <div class="metric-pill">
                                <div class="mp-label">Next Earnings</div>
                                <div class="mp-value">{earn_date}</div>
                                <div class="mp-sub">Est. date</div>
                            </div>
                        </div>
                    </div>
                    <div style="width:120px;height:120px;position:relative;">
                        <div style="width:120px;height:120px;border-radius:50%;background:conic-gradient(
                            #10b981 0% {int(pos_count/total*100) if total else 0}%,
                            #ef4444 {int(pos_count/total*100) if total else 0}% {int((pos_count+neg_count)/total*100) if total else 0}%,
                            rgba(255,255,255,0.06) {int((pos_count+neg_count)/total*100) if total else 0}% 100%
                        );display:flex;align-items:center;justify-content:center;">
                            <div style="width:80px;height:80px;background:#060a12;border-radius:50%;display:flex;align-items:center;justify-content:center;flex-direction:column;">
                                <div style="font-size:1.3em;font-weight:800;color:{sent_color};">{int(pos_count/total*100) if total else 0}%</div>
                                <div style="font-size:0.55em;color:rgba(255,255,255,0.3);">Positive</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            """),
            raw(f'<div class="section-heading">Latest Headlines</div>'),
            raw(cards_html),
        ])
        return content, no_update

    return html.Div(), no_update

# ── Live price bar (auto-refresh) ──────────────────────────────────────────────
@app.callback(
    Output("live-price-bar", "children"),
    Input("price-refresh", "n_intervals"),
    State("active-ticker", "data"),
    prevent_initial_call=True,
)
def refresh_price(n, ticker):
    if not ticker:
        return html.Div()
    d = get_asset_data(ticker, period="2d")
    if d.empty or len(d) < 2:
        return html.Div()
    cur  = float(d["Close"].iloc[-1])
    prev = float(d["Close"].iloc[-2])
    chg  = ((cur - prev) / prev) * 100
    col  = "#10b981" if chg >= 0 else "#ef4444"
    arr  = "▲" if chg >= 0 else "▼"
    return raw(
        f'<div style="position:fixed;bottom:14px;right:18px;z-index:1000;'
        f'background:rgba(5,8,17,0.92);border:1px solid rgba(255,255,255,0.08);'
        f'border-radius:12px;padding:7px 14px;font-size:0.78em;backdrop-filter:blur(20px);">'
        f'<span style="color:rgba(255,255,255,0.4);">{ticker}</span>&nbsp;'
        f'<span style="color:#fff;font-weight:700;">${cur:,.2f}</span>&nbsp;'
        f'<span style="color:{col};font-weight:600;">{arr} {abs(chg):.2f}%</span>&nbsp;'
        f'<span style="color:rgba(255,255,255,0.2);font-size:0.85em;">Live</span>'
        f'</div>'
    )

# ── Watchlist scan ─────────────────────────────────────────────────────────────
@app.callback(
    Output("scan-results", "children"),
    Input("scan-btn", "n_clicks"),
    State("wl-input", "value"),
    prevent_initial_call=True,
)
def run_scan(n, wl_input):
    if not n or not wl_input:
        return html.Div()
    tickers_wl = [t.strip().upper() for t in wl_input.split(",") if t.strip()]
    rows = []
    for t in tickers_wl:
        d = get_asset_data(t, period="3mo")
        if not d.empty:
            d  = add_indicators(d)
            sg = generate_signal(d)
            dr = predict_direction(d)
            cp = float(d["Close"].iloc[-1])
            pp = float(d["Close"].iloc[-2]) if len(d) > 1 else cp
            ch = ((cp - pp) / pp) * 100
            rv = float(d["RSI"].iloc[-1]) if "RSI" in d.columns and pd.notna(d["RSI"].iloc[-1]) else 0
            rows.append({"Ticker": t, "Price": cp, "Change": ch, "Signal": sg["signal"],
                         "Score": sg["score"], "Trend": dr["direction"], "RSI": rv,
                         "Conf": dr["confidence"]})

    if not rows:
        return html.Div("No data found.", style={"color": "rgba(255,255,255,0.4)", "padding": "20px"})

    sig_order = {"STRONG BUY": 0, "BUY": 1, "HOLD": 2, "SELL": 3, "STRONG SELL": 4}
    rows.sort(key=lambda x: sig_order.get(x["Signal"], 2))

    rows_html = ""
    for r in rows:
        sc    = signal_class(r["Signal"])
        tc    = "up" if r["Change"] >= 0 else "down"
        ti    = "Up" if r["Trend"] == "Bullish" else "Dn" if r["Trend"] == "Bearish" else "-"
        rsi_c = "#10b981" if r["RSI"] < 30 else "#ef4444" if r["RSI"] > 70 else "#f59e0b"
        arr   = "▲" if r["Change"] >= 0 else "▼"
        rows_html += (
            f'<div class="scan-row">'
            f'<div style="min-width:72px;">'
            f'<div style="font-weight:700;color:#fff;font-size:0.85em;">{r["Ticker"]}</div>'
            f'<div style="font-size:0.68em;color:{rsi_c};">RSI {r["RSI"]:.0f}</div>'
            f'</div>'
            f'<div style="min-width:90px;">'
            f'<div style="color:rgba(255,255,255,0.55);font-size:0.84em;">${r["Price"]:,.2f}</div>'
            f'<div class="{tc}" style="font-size:0.76em;">{arr} {abs(r["Change"]):.2f}%</div>'
            f'</div>'
            f'<div style="flex:1;"><span class="signal-badge {sc}" style="font-size:0.7em;">{r["Signal"]}</span></div>'
            f'<div style="text-align:right;font-size:0.78em;color:rgba(255,255,255,0.38);">'
            f'{ti} {r["Trend"]}<br>'
            f'<span style="font-size:0.84em;color:rgba(255,255,255,0.22);">{r["Conf"]}% conf.</span>'
            f'</div>'
            f'</div>'
        )

    return raw(f'<div class="glass"><div class="section-heading">Results — {len(rows)} assets</div>{rows_html}</div>')

# ── Ask the Council ────────────────────────────────────────────────────────────
@app.callback(
    Output("council-answers", "children"),
    Input("ask-btn", "n_clicks"),
    State("council-q", "value"),
    State("active-ticker", "data"),
    State("period-select", "value"),
    prevent_initial_call=True,
)
def ask_council(n, question, ticker, period):
    if not n or not question or not question.strip():
        return html.Div()
    ticker = ticker or "AAPL"
    period = period or "6mo"

    df_raw = get_asset_data(ticker, period=period)
    if df_raw.empty:
        return html.Div("No data available.", style={"color": "#ef4444"})

    df      = add_indicators(df_raw)
    current = float(df["Close"].iloc[-1])
    prev    = float(df["Close"].iloc[-2]) if len(df) > 1 else current
    chg_pct = ((current - prev) / prev) * 100
    sig     = generate_signal(df)
    direc   = predict_direction(df)
    council = run_council(df, ticker, current, chg_pct, sig, direc)
    answers = answer_question(question, ticker, council)

    divs = [raw(
        f'<div class="chat-you">'
        f'<div style="font-size:0.68em;color:rgba(255,255,255,0.35);margin-bottom:4px;">You asked:</div>'
        f'{question}</div>'
    )]
    for key, ans in answers.items():
        ag = AGENTS[key]
        divs.append(raw(
            f'<div class="chat-agent" style="border-color:{ag["color"]};">'
            f'<div class="chat-agent-header">'
            f'<span style="font-size:1.2em;">{ag["avatar"]}</span>'
            f'<span class="chat-agent-name">{ag["name"]}</span>'
            f'<span style="font-size:0.64em;color:{ag["color"]};background:{ag["color"]}14;'
            f'padding:2px 9px;border-radius:100px;font-weight:600;">{ag["title"]}</span>'
            f'</div>{ans["answer"]}</div>'
        ))
    return html.Div(divs)

# ── Position size calculator ───────────────────────────────────────────────────
@app.callback(
    Output("ps-result", "children"),
    Input("ps-account", "value"),
    Input("ps-risk",    "value"),
    Input("ps-stop",    "value"),
    State("active-ticker", "data"),
    prevent_initial_call=True,
)
def calc_position(account, risk_pct, stop_pct, ticker):
    try:
        account  = float(account  or 10000)
        risk_pct = float(risk_pct or 1)
        stop_pct = float(stop_pct or 5)
        d = get_asset_data(ticker or "AAPL", period="2d")
        price = float(d["Close"].iloc[-1]) if not d.empty else 100
        risk_dollar  = account * (risk_pct / 100)
        stop_dollar  = price   * (stop_pct / 100)
        shares       = risk_dollar / stop_dollar if stop_dollar > 0 else 0
        position_val = shares * price
        return raw(
            f'<div style="background:rgba(41,151,255,0.06);border:1px solid rgba(41,151,255,0.14);'
            f'border-radius:12px;padding:12px 14px;font-size:0.8em;line-height:1.8;">'
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">'
            f'<div><div style="color:rgba(255,255,255,0.35);font-size:0.85em;">Shares</div>'
            f'<div style="color:#fff;font-weight:700;">{shares:.1f}</div></div>'
            f'<div><div style="color:rgba(255,255,255,0.35);font-size:0.85em;">Position Value</div>'
            f'<div style="color:#fff;font-weight:700;">${position_val:,.0f}</div></div>'
            f'<div><div style="color:rgba(255,255,255,0.35);font-size:0.85em;">Max Risk $</div>'
            f'<div style="color:#ef4444;font-weight:700;">${risk_dollar:,.0f}</div></div>'
            f'<div><div style="color:rgba(255,255,255,0.35);font-size:0.85em;">Stop at</div>'
            f'<div style="color:#f59e0b;font-weight:700;">${price - stop_dollar:,.2f}</div></div>'
            f'</div></div>'
        )
    except Exception:
        return html.Div()

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)
