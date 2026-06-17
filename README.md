# 📈 Market Intelligence

A personal trading dashboard powered by six legendary-investor-inspired AI agents who debate every asset in real time. No API keys required — all analysis is driven by live market data and real-world trading frameworks.

---

## What it does

Select any stock, ETF, or crypto and get:

- **Live price chart** with Bollinger Bands, moving averages (SMA20/50/200), RSI, MACD, and volume
- **Technical signal** (Strong Buy → Strong Sell) with a conviction score
- **7–30 day price forecast** with bull/bear scenario bands
- **Live market scanner** — scan a watchlist of any tickers in one click
- **Agent Council** — six agents debate the asset, disagree in real time, and answer any question you ask them

---

## The Six Agents

| Agent | Inspired By | Style |
|-------|-------------|-------|
| 🦉 **Warren** | Buffett · Munger · Graham | Value · Margin of Safety · 20–30% discount rule |
| 🐆 **Tudor** | Paul Tudor Jones · Richard Dennis · Seykota | Trend-following · Turtle System · 2×ATR stops |
| 🚀 **Cathy** | Peter Lynch · Cathie Wood · Philip Fisher | Disruptive growth · PEG ratio · 10-baggers |
| 🦅 **George** | Soros · Druckenmiller · Jim Rogers | Contrarian · Reflexivity Theory · 18-month-ahead |
| ⚖️ **Ray** | Ray Dalio · Markowitz · Templeton | All Weather · Risk Parity · 4 Economic Environments |
| ⚡ **Jesse** | Livermore · O'Neil · Darvas | CANSLIM · Breakout · 7–8% stop rule |

Each agent is trained on the real frameworks their inspirations used — actual P/E thresholds, specific historical trades, real numerical rules — not generic advice.

---

## Tech Stack

- **Python 3.10+**
- **Dash** (Plotly) — frontend dashboard
- **Plotly** — interactive charts
- **yfinance** — live market data (free, no API key)
- **scikit-learn** — price forecasting model
- **Flask** — auth sessions
- **Gunicorn** — production WSGI server

---

## Running Locally

```bash
# Clone the repo
git clone https://github.com/BoscoKW/market-intelligence
cd market-intelligence

# Install dependencies
pip install -r requirements.txt

# Set environment variables (or create a .env file)
export PASSWORD_HASH="9f601391d9e3382148011c6fe206f226dc19765f9952a4a1e56c4d5c74336908"
export PASSWORD_SALT="mkt-intel-bosco-2026"
export SECRET_KEY="your-random-secret-key"

# Run the app
python app.py
```

Open `http://localhost:8050` in your browser.

**Default password:** `market2026`

To change the password, run:
```python
import hashlib
salt = "mkt-intel-bosco-2026"
pw = "your-new-password"
print(hashlib.sha256(f"{salt}{pw}{salt}".encode()).hexdigest())
```
Set the output as `PASSWORD_HASH`.

---

## Deploying to Render (Free)

1. Fork or push this repo to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repo
4. Set these environment variables in the Render dashboard:

| Key | Value |
|-----|-------|
| `PASSWORD_HASH` | `9f601391d9e3382148011c6fe206f226dc19765f9952a4a1e56c4d5c74336908` |
| `PASSWORD_SALT` | `mkt-intel-bosco-2026` |
| `SECRET_KEY` | any long random string |

5. Render auto-detects the `Procfile` and deploys. Done.

Your app will be live at `https://market-intelligence-xxxx.onrender.com`.

---

## Project Structure

```
market-intelligence/
├── app.py              # Main Dash application
├── agent_council.py    # Six trading agents + debate engine
├── analysis.py         # Technical indicators (RSI, MACD, BB, etc.)
├── market_data.py      # yfinance data fetching
├── predictor.py        # Price forecasting model
├── requirements.txt    # Python dependencies
├── Procfile            # Render/Heroku deployment command
└── assets/
    └── style.css       # Global CSS (Apple Liquid Glass dark theme)
```

---

## The Real-World Frameworks Used

**Warren (Buffett/Graham):** P/E <15, P/B <1.5, ROIC >15%, 30–40% margin of safety. Real examples: AAPL 2016 at 13× earnings, KO 1988 at 15×, AMEX 1963 after the salad oil scandal.

**Tudor (PTJ/Turtle System):** 200-day MA as binary filter ("below it, I won't hold it"), 20-day breakout entry, stop = entry − 2×ATR, 5:1 minimum reward-to-risk, 1% portfolio risk rule per trade. Seykota's $5k→$15M track record.

**Cathy (Lynch/Wood/Fisher):** PEG ratio <1 = undervalued, Lynch's 6 stock categories, Fisher's 15-point checklist, Wood's 5 innovation platforms (AI/Robotics/Energy Storage/DNA/Blockchain), $1T+ TAM requirement for a 10× thesis.

**George (Soros/Druckenmiller):** Reflexivity Theory — prices influence fundamentals which influence prices. Druckenmiller's 18-months-ahead positioning rule. Rogers commodity cycles (15–20 years). 1992 Black Wednesday: £10B GBP short, $1B profit in one day.

**Ray (Dalio/Markowitz):** All Weather Portfolio allocation (30/40/15/7.5/7.5), 4 Economic Environments framework, Risk Parity, Markowitz correlation <0.3 rule, Templeton's 4-stage bull market model (pessimism → skepticism → optimism → euphoria). Returned 9.7%/yr with 3.9% max drawdown 1996–2012.

**Jesse (O'Neil/Livermore/Darvas):** Full CANSLIM (C/A/N/S/L/I/M), O'Neil's 7–8% stop-loss rule, Darvas Box breakout system ($2M from $3k in 18 months), Livermore's Pivotal Points, never average down, only buy within 5% of a proper base breakout.

---

## Disclaimer

⚠️ For informational and educational purposes only. Not financial advice. The agents simulate famous trading philosophies — Warren Buffett, Paul Tudor Jones, Cathie Wood, George Soros, Ray Dalio, and Jesse Livermore have not endorsed this tool. Always do your own research before making any investment decision.
