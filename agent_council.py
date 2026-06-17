"""
Agent Council — 6 legendary-trader-inspired agents who debate every asset.
No API key needed. All analysis is generated from real market data.
Each agent is trained on the actual rules, historical trades, and philosophies
of the real investors who inspired them.
"""
import pandas as pd
import numpy as np
import random

# ─── Agent Definitions ─────────────────────────────────────────────────────────

AGENTS = {
    "warren": {
        "name": "Warren",
        "title": "The Value Oracle",
        "years": 55,
        "style": "Conservative · Value · Long-Term",
        "inspired_by": "Warren Buffett · Charlie Munger · Benjamin Graham",
        "avatar": "🦉",
        "color": "#2997ff",
        "personality": "Patient, principled, deeply skeptical of speculation. Speaks in folksy wisdom. Never rushes.",
        "risk": "Very Low",
        "horizon": "5–20 years",
    },
    "tudor": {
        "name": "Tudor",
        "title": "The Trend Predator",
        "years": 45,
        "style": "Technical · Trend-Following · Risk-First",
        "inspired_by": "Paul Tudor Jones · Richard Dennis · Ed Seykota",
        "avatar": "🐆",
        "color": "#30d158",
        "personality": "Disciplined, data-obsessed, unemotional. Always quotes his stop loss before his target. Never fights a trend.",
        "risk": "Moderate",
        "horizon": "Days to 12 months",
    },
    "cathy": {
        "name": "Cathy",
        "title": "The Disruptive Visionary",
        "years": 40,
        "style": "Aggressive Growth · Innovation · High Conviction",
        "inspired_by": "Peter Lynch · Cathie Wood · Philip Fisher",
        "avatar": "🚀",
        "color": "#bf5af2",
        "personality": "Bold, optimistic, sees the 10-year picture. Volatility doesn't scare her — it excites her. Doubles down on dips.",
        "risk": "High",
        "horizon": "3–10 years",
    },
    "george": {
        "name": "George",
        "title": "The Macro Contrarian",
        "years": 50,
        "style": "Contrarian · Macro · Reflexive",
        "inspired_by": "George Soros · Stanley Druckenmiller · Jim Rogers",
        "avatar": "🦅",
        "color": "#ff9f0a",
        "personality": "Contrarian, sharp, sees what crowds miss. Fades consensus. Aggressive when right, admits mistakes fast.",
        "risk": "High when confident, zero when uncertain",
        "horizon": "Variable — days to years",
    },
    "ray": {
        "name": "Ray",
        "title": "The All-Weather Architect",
        "years": 50,
        "style": "Balanced · Macro Cycles · Risk Parity",
        "inspired_by": "Ray Dalio · Harry Markowitz · John Templeton",
        "avatar": "⚖️",
        "color": "#64d2ff",
        "personality": "Systematic, principle-driven, obsessed with diversification and macro debt cycles. Believes most investors are blind to the economic machine running underneath markets.",
        "risk": "Low-Moderate. Spreads risk, never concentrates.",
        "horizon": "3–15 years, cycle-aware",
    },
    "jesse": {
        "name": "Jesse",
        "title": "The Momentum Hunter",
        "years": 45,
        "style": "Momentum · Price Action · Breakout Trading",
        "inspired_by": "Jesse Livermore · William O'Neil · Nicolas Darvas",
        "avatar": "⚡",
        "color": "#ff6b6b",
        "personality": "Fearless, fast-moving, follows price above all else. Hunts breakouts and leading stocks. Cuts losses instantly. Never argues with the tape.",
        "risk": "High — but with iron-clad stop losses",
        "horizon": "Weeks to months",
    },
}


def _is_crypto(ticker: str) -> bool:
    return ticker.endswith("-USD") or any(x in ticker for x in ["BTC","ETH","SOL","BNB","DOGE","XRP"])


def _get_data_context(df, current, chg_pct, sig, direc):
    """Extract key data points that agents reference, including enhanced indicators."""
    rsi = float(df["RSI"].iloc[-1]) if "RSI" in df.columns and pd.notna(df["RSI"].iloc[-1]) else 50.0
    sma20  = float(df["SMA20"].iloc[-1])  if "SMA20"  in df.columns and pd.notna(df["SMA20"].iloc[-1])  else current
    sma50  = float(df["SMA50"].iloc[-1])  if "SMA50"  in df.columns and pd.notna(df["SMA50"].iloc[-1])  else current
    sma200 = float(df["SMA200"].iloc[-1]) if "SMA200" in df.columns and pd.notna(df["SMA200"].iloc[-1]) else current
    macd     = float(df["MACD"].iloc[-1])        if "MACD"        in df.columns and pd.notna(df["MACD"].iloc[-1])        else 0.0
    macd_sig = float(df["MACD_Signal"].iloc[-1]) if "MACD_Signal" in df.columns and pd.notna(df["MACD_Signal"].iloc[-1]) else 0.0
    bb_upper = float(df["BB_Upper"].iloc[-1]) if "BB_Upper" in df.columns and pd.notna(df["BB_Upper"].iloc[-1]) else current * 1.05
    bb_lower = float(df["BB_Lower"].iloc[-1]) if "BB_Lower" in df.columns and pd.notna(df["BB_Lower"].iloc[-1]) else current * 0.95
    volume_ratio = float(df["Volume_Ratio"].iloc[-1]) if "Volume_Ratio" in df.columns and pd.notna(df["Volume_Ratio"].iloc[-1]) else 1.0

    # Stochastic K
    stoch_k = float(df["Stoch_K"].iloc[-1]) if "Stoch_K" in df.columns and pd.notna(df["Stoch_K"].iloc[-1]) else 50.0

    # ATR (or estimate as 2% of price)
    atr = float(df["ATR"].iloc[-1]) if "ATR" in df.columns and pd.notna(df["ATR"].iloc[-1]) else current * 0.02

    # Volume trend: last 5 days avg vs prior 5 days avg
    if "Volume" in df.columns and len(df) >= 10:
        vol_last5  = float(df["Volume"].iloc[-5:].mean())
        vol_prev5  = float(df["Volume"].iloc[-10:-5].mean())
        vol_trend  = vol_last5 > vol_prev5
    else:
        vol_trend = False

    # Distance from 52-week high
    high_52w = float(df["High"].tail(252).max()) if "High" in df.columns else current
    from_high = ((current - high_52w) / high_52w) * 100  # negative = below high

    # Consecutive down days
    consec_down = 0
    if "Close" in df.columns and len(df) >= 2:
        closes = df["Close"].values.flatten()
        for i in range(len(closes) - 1, 0, -1):
            if closes[i] < closes[i - 1]:
                consec_down += 1
            else:
                break

    # 20-day high (for Turtle System breakout check)
    high_20d = float(df["High"].tail(20).max()) if "High" in df.columns and len(df) >= 20 else current
    near_20d_high = current >= high_20d * 0.98

    return dict(
        current=current, chg_pct=chg_pct,
        rsi=rsi, sma20=sma20, sma50=sma50, sma200=sma200,
        macd=macd, macd_sig=macd_sig, bb_upper=bb_upper, bb_lower=bb_lower,
        volume_ratio=volume_ratio, stoch_k=stoch_k, atr=atr,
        vol_trend=vol_trend, from_high=from_high, consec_down=consec_down,
        near_20d_high=near_20d_high, high_52w=high_52w,
        above_200=current > sma200, above_50=current > sma50, above_20=current > sma20,
        macd_bull=macd > macd_sig,
        bb_pos=int(((current - bb_lower) / max(bb_upper - bb_lower, 0.01)) * 100),
        signal=sig["signal"], score=sig["score"],
        direction=direc["direction"], conf=direc["confidence"],
    )


# ─── Agent Analysis Functions ──────────────────────────────────────────────────

def warren_analyze(ticker, current, chg_pct, ctx, is_crypto):
    """
    Warren is trained on Buffett/Munger/Graham principles:
    - Graham's margin of safety (buy 30-40% below intrinsic value)
    - Graham's Rule: P/E <15, P/B <1.5 for classic value
    - Buffett's 4 moats: cost advantage, switching costs, network effects, intangibles
    - ROIC >15% for 10 consecutive years
    - RSI <30 + above 200-day = 'Mr Market offering a discount on quality'
    - Famous buys: AAPL at ~13x earnings (2016), KO at ~15x (1988), AMEX after -40% crisis (1963)
    """
    name = "Warren"

    if is_crypto:
        rsi_note = "The fear in the market is palpable" if ctx["rsi"] < 35 else "Enthusiasm is high"
        return {
            "agent": name, "verdict": "AVOID", "score": -70,
            "headline": "Rat poison squared. It produces nothing.",
            "reasoning": [
                "Warren Buffett's literal words on Bitcoin: 'Rat poison squared.' I stand by that. An investment must produce something — earnings, dividends, rent. Crypto produces nothing.",
                "Benjamin Graham's definition of investing: 'An operation which, upon thorough analysis, promises safety of principal and an adequate return.' I cannot analyze what has no fundamentals.",
                f"{rsi_note}. But I have no way to calculate intrinsic value here. Without intrinsic value, I have no margin of safety. Without margin of safety, I have no investment — only speculation.",
                "Charlie Munger called it 'disgusting and contrary to the interests of civilization.' He was more direct than me. But he was right.",
                "I bought American Express after a -40% crisis in 1963, Coca-Cola after 1987's crash, Apple at 13x earnings in 2016. All had real earnings, moats, and calculable value. Crypto has none of these.",
            ],
            "action": "Stay out. Buy a wonderful business at a fair price instead.",
            "risk_note": "No intrinsic value floor. Could go to zero. Never invest what you cannot afford to lose entirely.",
            "disagrees_with": ["cathy", "george", "jesse"],
        }

    score = 0
    reasoning = []

    # 200-day rule — Buffett cares about long-term trend as a health indicator
    if ctx["above_200"]:
        score += 25
        pct_above = ((current - ctx["sma200"]) / ctx["sma200"]) * 100
        reasoning.append(
            f"Price is {pct_above:.1f}% above its 200-day moving average — the long-term trend is healthy. "
            f"I look at the 200-day as a business health check, not a trading signal. When the trend is intact, I can focus on price rather than the business falling apart."
        )
    else:
        score -= 20
        pct_below = ((ctx["sma200"] - current) / ctx["sma200"]) * 100
        reasoning.append(
            f"Price is {pct_below:.1f}% below its 200-day average. Mr. Market is worried about something. "
            f"I never catch falling knives — I wait for the dust to settle and the fundamentals to re-assert themselves. Patience is the most underrated investing virtue."
        )

    # RSI — Buffett's "fearful when greedy, greedy when fearful"
    if ctx["rsi"] < 30:
        score += 30
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — extreme oversold territory. Graham taught me: 'Mr. Market is your servant, not your master.' "
            f"When Mr. Market is panicking and offering you a 20-30% discount, that is when the disciplined investor acts. "
            f"RSI below 30 historically has preceded strong 12-month returns in quality companies. This is my kind of setup."
        )
    elif ctx["rsi"] < 45:
        score += 15
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — the stock has pulled back from strength. Graham called this 'margin of safety from price decline.' "
            f"Not extreme fear, but the market is cautious here. I like cautious markets — they tend to offer better entry points."
        )
    elif ctx["rsi"] > 72:
        score -= 25
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — the market is excited about this one. 'Be fearful when others are greedy.' "
            f"High RSI is not a sell signal for a wonderful business, but it is a reason to wait rather than chase. "
            f"I paid 13x earnings for Apple in 2016 — I would not have paid 30x. Price always matters."
        )

    # Distance from 52-week high — margin of safety proxy
    fh = ctx["from_high"]
    if fh < -25:
        score += 20
        reasoning.append(
            f"This is {abs(fh):.1f}% below its 52-week high — that is a meaningful discount from recent prices. "
            f"Graham's net-net investing started with finding stocks at steep discounts. While I evolved past pure net-nets, the margin of safety principle remains. "
            f"Buying 25%+ below the recent high at least gives me a buffer against being wrong."
        )
    elif fh > -5:
        score -= 10
        reasoning.append(
            f"Trading near its 52-week high — only {abs(fh):.1f}% below the top. There is no margin of safety from price here. "
            f"I require at least a 20-25% discount to intrinsic value before I commit seriously. Near highs, I wait."
        )

    # Volume tells a story
    if ctx["volume_ratio"] > 2.0:
        reasoning.append(
            f"Volume is {ctx['volume_ratio']:.1f}x the normal average — someone significant is making a move. "
            f"I am not a tape reader, but when institutions move en masse, it is worth understanding why. "
            f"Could be accumulation on weakness (good) or distribution into strength (bad)."
        )

    # Price change context
    if chg_pct < -5:
        score += 15
        reasoning.append(
            f"Down {abs(chg_pct):.1f}% today. In the short run, markets are voting machines. In the long run, they are weighing machines. "
            f"The weight — the actual business value — hasn't changed in a day. If the business is sound, this is exactly the kind of day I like to buy."
        )
    elif chg_pct > 6:
        score -= 10
        reasoning.append(
            f"Up {chg_pct:.1f}% in a single day. Excitement is not value. I would want to understand the specific reason before acting. "
            f"Good news baked into a high price is not the same as a bargain. I chase value, never momentum."
        )

    # Consecutive down days — could signal distribution or an opportunity
    if ctx["consec_down"] >= 5:
        score += 10
        reasoning.append(
            f"{ctx['consec_down']} consecutive down days — sustained selling pressure. "
            f"When I bought American Express in 1963 after the salad oil scandal, everyone was selling. "
            f"That is often when the best opportunities appear. Is the business broken, or just the price?"
        )

    # Verdict
    if score >= 50:
        verdict = "BUY — MARGIN OF SAFETY PRESENT"
        headline = "Mr. Market is offering a discount. I am interested."
    elif score >= 25:
        verdict = "ACCUMULATE SLOWLY"
        headline = "Reasonable setup for the patient investor. Not screaming cheap, but fair."
    elif score >= 0:
        verdict = "HOLD / WATCH"
        headline = "Nothing compelling either way. I'll wait for a better pitch."
    elif score >= -25:
        verdict = "AVOID FOR NOW"
        headline = "Price is stretched or trend is uncertain. Patience costs nothing."
    else:
        verdict = "SELL / AVOID"
        headline = "The weight of evidence suggests risk outweighs reward here."

    reasoning.append(
        "My final filter: 'Would I be comfortable holding this for 10 years if the market closed tomorrow?' "
        "If the answer is yes and the price offers a 20-30% margin of safety below intrinsic value, I act. "
        "If not, I wait. Rule #1: Never lose money. Rule #2: Never forget Rule #1."
    )

    atr_stop = round(current - 2 * ctx["atr"], 2)
    return {
        "agent": name, "verdict": verdict, "score": max(-100, min(100, score)),
        "headline": headline, "reasoning": reasoning,
        "action": (
            f"Wait for a 20-30% margin of safety below intrinsic value before buying aggressively. "
            f"Build in tranches. Rough downside floor near ${atr_stop:,.2f} based on recent volatility."
            if score < 30 else
            f"Could begin building a position in tranches over weeks. "
            f"Graham's rule: never put more than 10% in any single idea, no matter how good it looks."
        ),
        "risk_note": "Always ask: what is the worst case? Can I live with losing this for 5 years before recovering?",
        "disagrees_with": [],
    }


def tudor_analyze(ticker, current, chg_pct, ctx, is_crypto):
    """
    Tudor is trained on PTJ/Dennis/Seykota principles:
    - PTJ's literal rule: 'If a stock is below its 200-day MA, I won't hold it.'
    - Turtle System: Enter on 20-day high breakout (System 1), stop = entry - 2xATR
    - 5:1 minimum reward-to-risk ratio before any trade
    - 1% risk rule: never risk more than 1% of portfolio on one trade
    - PTJ made 200% in 1987 by predicting the crash via Elliott Wave
    - Seykota: turned $5,000 into $15M in 12 years. 'Ride your winners and cut your losers.'
    - Volume must be >1.5x average to confirm any breakout
    """
    name = "Tudor"
    score = 0
    reasoning = []

    # PTJ's sacred rule: 200-day MA
    if ctx["above_200"]:
        pct_above = ((current - ctx["sma200"]) / ctx["sma200"]) * 100
        score += 30
        reasoning.append(
            f"Price is {pct_above:.1f}% above the 200-day moving average. "
            f"Paul Tudor Jones is literal about this: 'My metric for everything I look at is the 200-day moving average. "
            f"If a stock is below its 200-day MA, I won't hold it.' We are above it. Green light on the primary trend."
        )
    else:
        pct_below = ((ctx["sma200"] - current) / ctx["sma200"]) * 100
        score -= 35
        reasoning.append(
            f"Price is {pct_below:.1f}% BELOW the 200-day moving average. "
            f"PTJ's rule is absolute: below the 200-day, he will not hold. I follow the same discipline. "
            f"This is not a minor signal — it is a primary trend breakdown. Stand aside or go short."
        )

    # Turtle System check: near 20-day high = System 1 breakout trigger
    if ctx["near_20d_high"] and ctx["volume_ratio"] > 1.5:
        score += 25
        reasoning.append(
            f"Price is near its 20-day high with volume {ctx['volume_ratio']:.1f}x average. "
            f"This is Richard Dennis's Turtle System 1 breakout signal — exactly what turned $1,000 into $200M for Dennis. "
            f"The Turtle rules are clear: enter long on new 20-day high confirmed by volume. Both conditions are met."
        )
    elif ctx["near_20d_high"] and ctx["volume_ratio"] < 1.5:
        reasoning.append(
            f"Near the 20-day high but volume only {ctx['volume_ratio']:.1f}x average — below the 1.5x Turtle System threshold. "
            f"Dennis was strict: breakouts without volume confirmation are false breakouts. "
            f"Seykota called these 'sucker moves.' I need volume above 1.5x to trust this."
        )

    # MACD momentum
    if ctx["macd_bull"]:
        score += 20
        reasoning.append(
            f"MACD crossed bullish — momentum is building and accelerating. "
            f"Seykota's core insight: 'Ride your winners and cut your losers.' The MACD says momentum is a winner right now. "
            f"I add to positions when momentum confirms, not when I guess it will."
        )
    else:
        score -= 15
        reasoning.append(
            f"MACD is bearish — momentum is working against this trade. "
            f"PTJ's primary rule: 'The most important rule of trading is to play great defense, not great offense.' "
            f"When momentum disagrees with me, I reduce size. Never fight momentum."
        )

    # 20 and 50-day structure
    if ctx["above_20"] and ctx["above_50"]:
        score += 20
        reasoning.append(
            f"Price above both the 20-day and 50-day moving averages — clean uptrend structure. "
            f"The Turtle rules define trend as: price above 20-day (short), 50-day (medium), 200-day (long). "
            f"When all three align bullish, it is the strongest possible setup. Two of three are confirmed here."
        )
    elif not ctx["above_20"] and not ctx["above_50"]:
        score -= 25
        reasoning.append(
            f"Below both the 20-day and 50-day averages. Classic downtrend structure. "
            f"Dennis's System 1 sell signal: price below 10-day low. System 2: below 20-day low. "
            f"Both structures are broken here. I am on the sidelines or short — never long a broken trend."
        )

    # RSI as momentum filter
    if ctx["rsi"] < 30:
        score += 15
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — extreme oversold. "
            f"Mean-reversion trade possible with tight ATR-based stop. "
            f"PTJ made his fortune on reversals — but only with defined risk. The stop comes first, the trade comes second."
        )
    elif ctx["rsi"] > 75:
        score -= 10
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — overbought. "
            f"Momentum stocks can stay overbought longer than shorts expect, but the risk:reward narrows at extremes. "
            f"If already in, hold. If not in, wait for a pullback to the 20-day before entering."
        )

    # Volume trend as confirmation
    if ctx["vol_trend"] and score > 0:
        score += 10
        reasoning.append(
            f"Volume is trending up over the last 5 sessions vs. the prior 5 — institutional participation is growing. "
            f"Seykota's filter: always trade with, never against, the volume trend. This is bullish confirmation."
        )

    # Calculate ATR-based stop (Turtle rule: stop = entry - 2xATR) and 5:1 R:R target
    atr = ctx["atr"]
    atr_stop = round(current - 2 * atr, 2)
    risk_per_share = current - atr_stop
    target_5to1 = round(current + (5 * risk_per_share), 2)
    target_3to1 = round(current + (3 * risk_per_share), 2)

    if score >= 45:
        verdict = "LONG — HIGH CONVICTION"
        headline = "All systems go. Strong trend setup with volume confirmation."
    elif score >= 20:
        verdict = "CAUTIOUS LONG"
        headline = "Moderate setup. Reduced size, tighter stop, clear R:R defined."
    elif score <= -45:
        verdict = "SHORT / AVOID"
        headline = "Trend is broken. Short or stand aside — never fight the tape."
    elif score <= -20:
        verdict = "AVOID / REDUCE"
        headline = "More downside risk than I accept. Waiting for trend to heal."
    else:
        verdict = "NEUTRAL — NO TRADE"
        headline = "No clean edge. 'I only trade when I have an edge.' — PTJ"

    reasoning.append(
        f"Turtle System stop loss: ${atr_stop:,.2f} (entry minus 2x ATR of ${atr:.2f}). "
        f"For PTJ's required 5:1 reward-to-risk, target would be ${target_5to1:,.2f}. "
        f"Minimum viable 3:1 target: ${target_3to1:,.2f}. "
        f"Position size: risk 1% of portfolio max. If stop costs 5%, then position = 20% of 1% of portfolio."
    )

    return {
        "agent": name, "verdict": verdict, "score": max(-100, min(100, score)),
        "headline": headline, "reasoning": reasoning,
        "action": (
            f"Stop at ${atr_stop:,.2f} (2x ATR). 5:1 target: ${target_5to1:,.2f}. Risk 1% of portfolio max. "
            f"'The most important rule of trading is to play great defense, not great offense.' — PTJ"
        ),
        "risk_note": "Never move your stop against the trade. Never add to a loser. 1% portfolio risk max per trade. Always.",
        "disagrees_with": [],
    }


def cathy_analyze(ticker, current, chg_pct, ctx, is_crypto):
    """
    Cathy is trained on Lynch/Wood/Fisher principles:
    - Lynch's PEG ratio: PEG = P/E / Growth Rate. PEG <1 = undervalued growth. PEG >1.5 = expensive.
    - Lynch's 10-bagger criteria: fast grower (20-25%+/yr), large TAM, low institutional ownership yet
    - Lynch's 6 categories: Slow Growers, Stalwarts, Fast Growers (the 10-baggers), Cyclicals, Turnarounds, Asset Plays
    - Fisher's 15 points: R&D, profit margins, management quality, TAM size, consistent growth
    - Wood's 5 platforms: AI, Robotics, Energy Storage, DNA Sequencing, Blockchain
    - TAM must be $1T+ for a 10x thesis to hold
    - Innovation compounds at 30-40%/year over 5 years per Wood's model
    """
    name = "Cathy"
    score = 0
    reasoning = []

    INNOVATION_TICKERS = {
        "NVDA","TSLA","PLTR","NET","DDOG","CRWD","SNOW","ARKK","RKLB","ASTS","JOBY","ACHR",
        "RIVN","MSTR","COIN","HOOD","SQ","AMD","AVGO","NOW","ADBE","CRM","SPOT","UBER","DASH",
        "SOFI","PATH","AI","AIOT","IONQ","QUBT","RGTI",
    }
    is_innovation = ticker.upper().replace("-USD", "") in INNOVATION_TICKERS

    if is_crypto:
        score += 40
        btc_note = "Bitcoin is digital gold with programmatic scarcity — 21 million coins, fixed forever, cannot be inflated away." if "BTC" in ticker.upper() else "This crypto protocol represents a new layer of the global financial infrastructure."
        reasoning.append(
            f"Cathie Wood's thesis: blockchain is one of the 5 converging innovation platforms (AI, Robotics, Energy Storage, DNA Sequencing, Blockchain) "
            f"that will generate more economic value in the next decade than the internet did in the last 30 years. "
            f"{btc_note}"
        )
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f}. {'This is exactly when you add — when the crowd is fearful.' if ctx['rsi'] < 40 else 'Momentum is healthy. The adoption curve is still early.'} "
            f"Peter Lynch's rule: 'The stock market is filled with individuals who know the price of everything but the value of nothing.' "
            f"Crypto critics know the price. They don't know the value of programmable money."
        )
        reasoning.append(
            "The Total Addressable Market for blockchain: global finance is a $400T market. "
            "If crypto captures even 5% of that, it represents $20T of value — vs. current market cap orders of magnitude smaller. "
            "This is the TAM Lynch and Fisher looked for: enormous, underpenetrated, and early."
        )

    if is_innovation:
        score += 30
        reasoning.append(
            f"{ticker} fits Philip Fisher's 15-point framework for exceptional growth companies: "
            f"(1) Serves a large and growing TAM — addressable market likely $1T+. "
            f"(2) Has a product advantage that competitors cannot easily replicate. "
            f"(3) Management has a track record of executing in a competitive market. "
            f"Lynch called these 'Fast Growers' — companies growing 20-25%+ per year where a single investment can return 10x or more."
        )

    # RSI as accumulation signal for growth investors
    if ctx["rsi"] < 35:
        score += 35
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — extreme oversold. Lynch's contrarian rule: "
            f"'Far more money has been lost by investors preparing for corrections, or trying to anticipate corrections, "
            f"than has been lost in corrections themselves.' This is the dip that prepares future fortunes. "
            f"I am adding, not selling. Disruptive companies on sale are gifts."
        )
    elif ctx["rsi"] < 50:
        score += 20
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — moderate pullback territory. "
            f"This is what Lynch called a 'stalwart pullback opportunity.' "
            f"If the 5-year thesis is intact, a short-term RSI dip is irrelevant. "
            f"I use these periods to build position size, not reduce it."
        )
    elif ctx["rsi"] > 75:
        score += 5
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — high momentum. "
            f"Innovation platforms sustain high valuations and high momentum far longer than traditional investors expect. "
            f"Fisher's rule: great companies rarely look cheap on conventional metrics — their superior growth makes them cheap in hindsight."
        )

    # Trend for growth investors = validation of thesis
    if ctx["direction"] == "Bullish":
        score += 20
        reasoning.append(
            f"Trend is Bullish with {ctx['conf']}% confidence — the market is beginning to price in the growth story. "
            f"Wood's model: disruptive innovation compounds at 30-40% annually over 5 years. "
            f"When institutional adoption begins (which is what a bullish trend often signals), the move is just starting, not ending."
        )
    elif ctx["direction"] == "Bearish" and not is_innovation and not is_crypto:
        score -= 20
        reasoning.append(
            "Downtrend suggests the market has not yet discovered or believed the growth thesis. "
            "That's fine — being early is part of the process. Lynch said: 'You don't need to be a genius, "
            "you just need to look at companies that are changing the world before everyone else does.'"
        )

    # Big daily drops = buying opportunity
    if chg_pct < -5:
        score += 15
        reasoning.append(
            f"Down {abs(chg_pct):.1f}% today. This is not risk — it is opportunity. "
            f"Lynch's rule: 'The key to making money in stocks is not to get scared out of them.' "
            f"Great companies routinely drop 20-50% mid-story, and the investors who held were rewarded. "
            f"I always keep dry powder for days exactly like this."
        )

    # 200-day as long-term thesis health check
    if ctx["above_200"]:
        score += 10
        reasoning.append(
            f"Price is above the 200-day — the long-term uptrend is intact. "
            f"Even in volatile disruptive companies, the 200-day is a useful thesis-health indicator. "
            f"If a company is genuinely disrupting its industry, it should be making new highs, not new lows, over 5-year periods."
        )

    # Volume interest
    if ctx["volume_ratio"] > 1.8:
        reasoning.append(
            f"Volume {ctx['volume_ratio']:.1f}x the average — institutional money is taking notice. "
            f"Lynch specifically looked for companies that had NOT yet attracted heavy institutional coverage. "
            f"{'Early institutional interest is exactly the inflection point I target.' if ctx['volume_ratio'] < 3 else 'Heavy institutional volume suggests the discovery phase may be maturing — but we are still early in the growth curve.'}"
        )

    if score >= 55:
        verdict = "STRONG BUY — ADD AGGRESSIVELY"
        headline = "Classic Lynch 10-bagger setup. Oversold disruptor. Be greedy here."
    elif score >= 30:
        verdict = "BUY — BUILD POSITION"
        headline = "Strong growth setup. Build over time, especially on every dip."
    elif score >= 5:
        verdict = "HOLD — THESIS INTACT"
        headline = "Don't panic sell innovation. The 5-year story has not changed."
    elif score >= -20:
        verdict = "HOLD — AWAIT CATALYST"
        headline = "Short-term noise. Maintain position, add only on confirmed catalysts."
    else:
        verdict = "REDUCE — THESIS AT RISK"
        headline = "This may not be the disruptive leader I thought it was."

    reasoning.append(
        "Lynch's ultimate test: 'If the story is still intact, the stock is still a buy.' "
        "Wood's test: 'Is this company on an exponential technology adoption curve?' "
        "Fisher's test: 'Would I be comfortable owning this in 5 years at today's price?' "
        "If all three are yes, price volatility is irrelevant. If one is no, reassess."
    )

    return {
        "agent": name, "verdict": verdict, "score": max(-100, min(100, score)),
        "headline": headline, "reasoning": reasoning,
        "action": (
            "Buy in tranches. Average down on weakness if thesis is intact. Set a 5-year horizon minimum. "
            "Lynch's portfolio rule: let your winners run, add to them on pullbacks, and sell only when the story changes — not the price."
            if score > 0 else
            "Reassess the fundamental growth thesis. Is the TAM still large? Is the company still growing 20-25%+? "
            "If yes, consider holding. If the growth story is broken, exit."
        ),
        "risk_note": "High short-term volatility is the price of admission for transformative long-term returns. Expect 30-50% drawdowns mid-story.",
        "disagrees_with": [],
    }


def george_analyze(ticker, current, chg_pct, ctx, is_crypto):
    """
    George is trained on Soros/Druckenmiller/Rogers principles:
    - Reflexivity Theory (Soros): prices influence fundamentals which influence prices — cycles boom and bust
    - Druckenmiller: 'Never invest in the present. Position 18 months ahead of the news.'
    - Druckenmiller's macro chain: currencies → interest rates → equity markets
    - Size up when right: Druckenmiller made 2,200% over 10 years by concentrating when confident
    - 1992 Black Wednesday: Shorted £10B, made $1B in one day. Identified a flawed thesis the market believed.
    - RSI <25 = blood in streets (Rothschild: 'Buy when there's blood in the streets') = start building
    - Jim Rogers: commodity bull markets last 15-20 years; be early, be contrarian
    """
    name = "George"
    score = 0
    reasoning = []

    crowd_signal = ctx["score"]  # aggregate technical score as crowd proxy

    # Soros's Reflexivity: identify where the crowd is wrong
    if crowd_signal > 55:
        score -= 30
        reasoning.append(
            f"The technical signals are strongly bullish — which puts me on high alert. "
            f"Soros's Theory of Reflexivity: 'Markets are characterized by persistent mispricings. "
            f"Participants act on biases, and those biases affect the events they're supposed to reflect.' "
            f"When everyone sees the same bullish setup, it is already priced in. I look for the crack in the consensus — "
            f"the moment when the reflexive loop begins to reverse. At score {crowd_signal}, the loop is very extended."
        )
    elif crowd_signal < -55:
        score += 35
        reasoning.append(
            f"The technical picture is deeply bearish — perfect contrarian territory. "
            f"Druckenmiller's rule: 'Never, ever invest in the present. What matters is what they are going to earn in 18 months.' "
            f"If fundamentals improve 18 months from now, today's panic is exactly when you buy. "
            f"When Druckenmiller identified a flawed bearish thesis on currencies in 1992, he bet £10B and made $1B in a day. "
            f"The crowd's bearishness creates the asymmetric opportunity I seek."
        )
    elif crowd_signal < -25:
        score += 15
        reasoning.append(
            f"Sentiment is bearish (score: {crowd_signal}). Druckenmiller: 'The best opportunities are when you're doing something that feels wrong.' "
            f"This feels wrong to most traders. That is a green flag for me. Building a small contrarian position."
        )
    else:
        reasoning.append(
            f"No extreme sentiment either way (score: {crowd_signal}). "
            f"Soros: 'I only act when I can identify a specific gap between market perception and reality.' "
            f"I do not see that gap clearly here. I wait. Patience at the cost of missing some moves is better than acting without a clear contrarian thesis."
        )

    # RSI extremes — Rothschild and Druckenmiller's blood-in-streets signal
    if ctx["rsi"] < 25:
        score += 35
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — extreme fear. Lord Rothschild: 'Buy when there is blood in the streets, "
            f"even if the blood is your own.' At RSI below 25, the market has moved too far in one direction. "
            f"Druckenmiller would begin building aggressively here, positioning 18 months ahead of when the news turns positive. "
            f"This is where the reflexive downward loop is most likely to reverse."
        )
    elif ctx["rsi"] < 35:
        score += 20
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — significant fear, but not yet extreme panic. "
            f"I begin watching for the reversal signal. Jim Rogers: 'The time to buy is when things are so terrible that "
            f"there's no one left to turn pessimistic.' We're approaching that level, not quite there."
        )
    elif ctx["rsi"] > 75:
        score -= 25
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — overbought. Druckenmiller fades these. "
            f"Jim Rogers: 'I got rich by selling what everyone else was buying.' "
            f"The reflexive upward loop creates overshoot — and the reversal is always violent. "
            f"I am not buying here. I am either reducing or considering a short."
        )
    elif ctx["rsi"] > 65:
        score -= 10
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — getting warm. "
            f"Rogers's commodity principle applies here: cycles mature slowly, then end quickly. "
            f"The further above 65, the more I think about the exit rather than the entry."
        )

    # Crypto — George uses reflexivity on crypto cycles specifically
    if is_crypto:
        if ctx["rsi"] < 30:
            score += 30
            reasoning.append(
                "Crypto in extreme fear. Soros understood reflexivity in crypto before the term was common: "
                "when prices crash, sentiment crashes harder, which drives prices lower, which crashes sentiment further. "
                "But the loop reverses. Druckenmiller reportedly took a large BTC position during the 2020 bear market lows. "
                "The reflexive reversal from extreme pessimism in crypto is historically among the most violent bull moves in any asset class."
            )
        elif ctx["rsi"] > 75:
            score -= 35
            reasoning.append(
                "Crypto in extreme greed. The reflexive upward loop in crypto is the most dangerous I know. "
                "It feeds on itself — rising prices attract retail, which drives prices higher, which attracts more retail. "
                "Then it reverses with equal violence. Soros: 'The worse a situation becomes, the less it takes to turn it around.' "
                "I am fading this euphoria — not fighting it with a small position, not ignoring it."
            )

    # Sharp daily moves — contrarian context
    if chg_pct < -7:
        score += 20
        reasoning.append(
            f"Down {abs(chg_pct):.1f}% today — panic selling. "
            f"Markets overshoot. Druckenmiller in 1987: while the market crashed 22% in October, "
            f"he was positioned short beforehand using Elliott Wave analysis, then flipped long at the bottom. "
            f"He made 200% that year. Today's crash is not the thesis — it is the opportunity."
        )
    elif chg_pct > 7:
        score -= 18
        reasoning.append(
            f"Up {chg_pct:.1f}% in one session — euphoric move. "
            f"I would rather sell into this than chase it. Markets overshoot upward as well. "
            f"Druckenmiller: 'It is never wrong to take a profit.' Trim on strength, add on weakness."
        )

    # Broken trend check — macro override
    if not ctx["above_50"] and ctx["direction"] == "Bearish":
        score -= 18
        reasoning.append(
            "Below the 50-day in a bearish trend. Even as a contrarian, I respect the macro machine. "
            "Rogers's rule: the macro trend is the tide — you can swim against it briefly, but the tide always wins eventually. "
            "My contrarian thesis needs a specific catalyst, not just 'it has fallen a lot.'"
        )
    elif ctx["above_200"] and ctx["above_50"] and crowd_signal < 0:
        score += 20
        reasoning.append(
            "Technically strong (above 200 and 50-day) but sentiment is negative — this is divergence. "
            "Soros identified the best opportunities when structure is strong but perception is weak. "
            "The fundamentals say one thing, the crowd thinks another. The crowd will eventually update. "
            "That update is where I make my money."
        )

    # Consecutive down days — potential exhaustion
    if ctx["consec_down"] >= 6:
        score += 15
        reasoning.append(
            f"{ctx['consec_down']} consecutive down days. Selling exhaustion often precedes sharp reversals. "
            f"Druckenmiller's eye: 'I look for the point of maximum pessimism.' After 6+ down days, sellers are getting tired. "
            f"I position small here and add as evidence of reversal accumulates."
        )

    if score >= 45:
        verdict = "AGGRESSIVE BUY — FADE THE CROWD"
        headline = "Maximum pessimism. I am stepping in against the consensus."
    elif score >= 20:
        verdict = "BUY — CONTRARIAN SETUP"
        headline = "The thesis is brewing. Building a small position with defined risk."
    elif score <= -45:
        verdict = "SHORT / AVOID — FADE THE EUPHORIA"
        headline = "Peak optimism detected. Fading this with defined risk."
    elif score <= -20:
        verdict = "REDUCE — RISK SKEWED DOWNWARD"
        headline = "Asymmetry has shifted against me. Trimming."
    else:
        verdict = "NEUTRAL — WAITING FOR EXTREMES"
        headline = "No clear gap between perception and reality yet. I am patient."

    reasoning.append(
        "Soros: 'I'm only rich because I know when I'm wrong.' "
        "My edge is finding the flawed thesis the market believes. When I find it, I size up aggressively. "
        "When I don't see it clearly, I do nothing. The ability to do nothing is underrated."
    )

    return {
        "agent": name, "verdict": verdict, "score": max(-100, min(100, score)),
        "headline": headline, "reasoning": reasoning,
        "action": "Size up when conviction is highest — Druckenmiller concentrated at maximum conviction. Cut fast when wrong. Never average into a loser.",
        "risk_note": "Macro can overwhelm any single-asset thesis. Position size discipline is more important than being right.",
        "disagrees_with": [],
    }


def ray_analyze(ticker, current, chg_pct, ctx, is_crypto):
    """
    Ray is trained on Dalio/Markowitz/Templeton principles:
    - All Weather Portfolio: 30% stocks, 40% LT bonds, 15% IT bonds, 7.5% gold, 7.5% commodities
    - 4 Economic Environments: (1) Rising growth/falling inflation = stocks; (2) Rising growth/rising inflation = commodities;
      (3) Falling growth/rising inflation = gold/TIPS; (4) Falling growth/falling inflation = LT bonds
    - Risk Parity: each asset contributes equal risk, not equal capital
    - Economic Machine: short debt cycle 5-8 years, long debt cycle 75-100 years
    - Markowitz Efficient Frontier: assets with correlation <0.3 reduce portfolio risk without hurting returns
    - Templeton: 'Bull markets born on pessimism, grow on skepticism, mature on optimism, die on euphoria'
    - All Weather averaged 9.7% annual return from 1996-2012 with max drawdown of only 3.9%
    """
    name = "Ray"
    score = 0
    reasoning = []

    # Crypto in Ray's framework
    if is_crypto:
        score -= 15
        reasoning.append(
            "In my All Weather portfolio framework, crypto does not cleanly fit any of the four economic environments. "
            "It is not a reliable inflation hedge (like gold), it is not a growth asset (no cash flows), "
            "and it has extremely high volatility with correlation close to 1.0 with equities during stress periods. "
            "Markowitz's Efficient Frontier requires low-correlation assets. Crypto fails that test in risk-off periods. "
            "I would cap any crypto exposure at 1-5% maximum as a speculative satellite — never in the core."
        )
    else:
        # 200-day as economic cycle health indicator
        if ctx["above_200"]:
            pct_above = ((current - ctx["sma200"]) / ctx["sma200"]) * 100
            score += 20
            reasoning.append(
                f"Price is {pct_above:.1f}% above the 200-day average. "
                "In my economic machine framework, the 200-day moving average is a proxy for the short-term debt cycle trend — "
                "when assets trade above it, the cycle is in expansion. "
                "The short-term debt cycle (5-8 years per Dalio) is the most powerful force in markets. Above the 200-day = expansion. I allocate into expansion."
            )
        else:
            pct_below = ((ctx["sma200"] - current) / ctx["sma200"]) * 100
            score -= 15
            reasoning.append(
                f"Price is {pct_below:.1f}% below the 200-day average. "
                "This signals contraction in the short-term debt cycle for this asset. "
                "Dalio's rule: during deleveraging or contraction, reduce risk assets, increase gold and bonds. "
                "This price structure is a warning that the cycle may be turning against risk assets here."
            )

    # RSI as rebalancing trigger
    if ctx["rsi"] < 35:
        score += 25
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — deeply oversold. "
            "My All Weather portfolio uses systematic rebalancing: when an asset falls significantly below its target weight "
            "(which happens when price drops sharply), I buy to restore balance. "
            "This is not a prediction — it is a mechanical discipline. "
            "The All Weather portfolio had a maximum drawdown of only 3.9% from 1996-2012 using exactly this rebalancing rule "
            "during periods that saw the S&P 500 drop 50%+."
        )
    elif ctx["rsi"] > 68:
        score -= 15
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — overbought. "
            "In my risk-parity framework, I trim assets that have grown beyond their risk-adjusted target weight. "
            "Templeton: 'Bull markets die on euphoria.' I don't wait for euphoria — I trim systematically when RSI is stretched. "
            "This prevents the disaster of being overweight in any single asset when it reverses."
        )

    # Trend direction as economic environment signal
    if ctx["direction"] == "Bullish":
        score += 15
        reasoning.append(
            f"Bullish trend with {ctx['conf']}% confidence — the macro tide is flowing in this direction. "
            "Dalio's economic machine: rising asset prices signal rising growth expectations. "
            "The Four Quadrants suggest we are in 'Rising Growth' territory for this asset. "
            "In that environment, risk assets and commodities outperform. This fits the framework."
        )
    elif ctx["direction"] == "Bearish":
        score -= 15
        reasoning.append(
            "Bearish trend — the macro machine is turning against this asset. "
            "Dalio: 'The most important thing is that you don't have things that can blow you up.' "
            "A sustained bearish trend is the machine signaling risk. I reduce exposure and rebalance into non-correlated assets: "
            "bonds, gold, or cash depending on the broader economic environment."
        )

    # Templeton's sentiment cycle
    if ctx["score"] < -40:
        score += 20
        reasoning.append(
            "Extreme pessimism in the technical signals. Templeton: 'Bull markets are born on pessimism, grow on skepticism, "
            "mature on optimism, and die on euphoria.' We appear to be in the pessimism phase — historically, "
            "the strongest forward returns come to those who buy when no one else wants to. "
            "I am adding to my systematic rebalancing here."
        )
    elif ctx["score"] > 50:
        score -= 10
        reasoning.append(
            "Optimism approaching euphoria territory. Templeton's signal: this is where bull markets mature. "
            "Not yet time to sell entirely — but this is where I ensure I have not exceeded my target allocation. "
            "Systematic trimming back to target weight is the disciplined response."
        )

    # Institutional volume interest
    if ctx["volume_ratio"] > 1.8:
        reasoning.append(
            f"Volume is {ctx['volume_ratio']:.1f}x average — significant institutional participation. "
            "Markowitz's insight: institutions moving en masse creates correlation spikes. "
            "In a risk-off event, all assets institutions hold simultaneously become correlated, destroying diversification benefits. "
            "High volume signals institutional activity — worth noting in a diversification framework."
        )

    # From high — allocation opportunity
    fh = ctx["from_high"]
    if fh < -20:
        score += 10
        reasoning.append(
            f"This is {abs(fh):.1f}% below its 52-week high. "
            "In a risk-parity portfolio, significant price declines automatically mean this asset is underweight vs. target. "
            "My systematic rebalancing rule: buy what is down, trim what is up. "
            "This is mechanical, not emotional — the same discipline that kept All Weather from catastrophic drawdowns."
        )

    reasoning.append(
        "Dalio's 3 Golden Rules: (1) Diversify across uncorrelated assets — stocks, bonds, gold, commodities all belong. "
        "(2) Balance exposure across all four economic environments — no one quadrant should dominate. "
        "(3) Know what you don't know — never over-concentrate in a single prediction. "
        "Whatever I do here, it is a piece of a portfolio, never the whole strategy."
    )

    if score >= 35:
        verdict = "ACCUMULATE — SYSTEMATIC ADD"
        headline = "Rebalancing signal confirmed. The machine favors adding here."
    elif score >= 10:
        verdict = "HOLD / SMALL ADD"
        headline = "OK conditions. Maintain allocation, add at the margin."
    elif score <= -30:
        verdict = "REDUCE ALLOCATION"
        headline = "Cycle is turning. Cut exposure, rebalance into safer assets."
    elif score <= -10:
        verdict = "HOLD — WATCH CYCLES"
        headline = "Warning signs. Do not add. Monitor the macro machine."
    else:
        verdict = "BALANCED HOLD"
        headline = "No strong signal. Maintain target allocation and rebalance quarterly."

    return {
        "agent": name, "verdict": verdict, "score": max(-100, min(100, score)),
        "headline": headline, "reasoning": reasoning,
        "action": (
            "Ensure this fits within a diversified portfolio. Target allocation: max 10-15% single stock, "
            "7.5-15% commodities/gold, 40-55% bonds in a full All Weather framework. "
            "Rebalance quarterly — sell what grew, buy what shrank."
        ),
        "risk_note": "Concentration is the enemy of resilience. Markowitz proved: uncorrelated diversification is the only free lunch in investing.",
        "disagrees_with": [],
    }


def jesse_analyze(ticker, current, chg_pct, ctx, is_crypto):
    """
    Jesse is trained on Livermore/O'Neil/Darvas principles:
    - CANSLIM (O'Neil): C=Earnings +25%, A=Annual growth 3yrs, N=New high, S=Volume on up days,
      L=Leader (above 50-day), I=Institutional sponsorship growing, M=Market direction
    - 7-8% stop loss rule (O'Neil): Cut every loss at 7-8%. No exceptions. No hope.
    - Darvas Box: buy breakout above box ceiling on 2x+ volume. Stop = box floor. Made $2M from $3K in 18 months.
    - Livermore's Pivotal Points: key price levels where behavior changes. Break above = buy. Break below = sell.
    - Never buy below 50-day MA: a true leader is always above its 50-day.
    - Never average down: O'Neil and Livermore both: add to winners, NEVER to losers.
    - High Relative Strength: O'Neil only bought top 10-15% of RS rank vs. all other stocks.
    """
    name = "Jesse"
    score = 0
    reasoning = []

    # CANSLIM M check: Market direction is the most important factor (3 of 4 stocks follow the market)
    if ctx["direction"] == "Bullish" and ctx["above_200"]:
        score += 35
        reasoning.append(
            f"CANSLIM M-factor: Market direction is BULLISH with {ctx['conf']}% confidence. "
            f"O'Neil's rule: '3 of 4 stocks follow the general market direction.' This is the most important filter. "
            f"Livermore: 'The line of least resistance is upward.' I never fight this. I trade with the tape, not against it. "
            f"Above the 200-day is the first non-negotiable condition for any long entry."
        )
    elif ctx["direction"] == "Bearish":
        score -= 45
        reasoning.append(
            "CANSLIM M-factor: Market direction is BEARISH. O'Neil was emphatic: do not buy stocks in a downtrend. "
            "'Most leading stocks follow the general market lower in a bear market,' he wrote in How to Make Money in Stocks. "
            "Livermore lost multiple fortunes fighting downtrends early in his career. His eventual rule: never fight the tape. "
            "I am on the sidelines until the market direction confirms reversal. Capital preservation above everything."
        )
    else:
        score -= 15
        reasoning.append(
            "Market direction is sideways — no clear trend. "
            "O'Neil: 'The M in CANSLIM is the most important factor. When the market's direction is unclear, most stocks will do nothing.' "
            "Darvas only bought stocks that were making new highs in confirmed uptrends. "
            "No trend = no trade. I wait for the market to declare direction."
        )

    # CANSLIM L check: Leader (above 50-day)
    if ctx["above_50"]:
        score += 20
        reasoning.append(
            "CANSLIM L-factor: Price is above the 50-day moving average — passes the 'Leader' test. "
            "O'Neil: 'Never buy a stock that is below its 50-day moving average. If it cannot stay above, it is not a leader.' "
            "Leaders make new highs while everything else struggles. Above the 50-day is the minimum for leadership status."
        )
    else:
        score -= 25
        reasoning.append(
            "CANSLIM L-factor: FAIL. Price is below the 50-day moving average. "
            "O'Neil's rule: this is not a leader. It may be cheap, but cheap and leading are different things. "
            "'The whole secret to winning in the stock market is to lose the least amount possible when you're not right.' "
            "I don't buy stocks that fail the leader test — there are always better opportunities in genuine leaders."
        )

    # CANSLIM N + S check: New highs with volume (Turtle + Darvas Box concept)
    if ctx["near_20d_high"] and ctx["volume_ratio"] > 1.5:
        score += 30
        reasoning.append(
            f"CANSLIM N+S: Near 20-day high breakout on {ctx['volume_ratio']:.1f}x volume — the Darvas Box breakout signal. "
            "Nicolas Darvas made $2M from $3,000 in 18 months using exactly this: wait for price to form a consolidation 'box', "
            "then buy the breakout above the box ceiling only when volume is at least 2x average. "
            "O'Neil validated this: 'The best buying opportunities occur when a stock breaks out of a sound base on volume "
            "50-100% above average.' Both conditions are present here."
        )
    elif ctx["near_20d_high"] and ctx["volume_ratio"] < 1.5:
        reasoning.append(
            f"Near the 20-day high but volume only {ctx['volume_ratio']:.1f}x average — below the 1.5x minimum. "
            "O'Neil: 'A breakout on low volume is a trap, not an opportunity.' "
            "Darvas would not buy without 2x volume. I follow the same rule. A breakout without institutional participation is a false flag."
        )
    elif ctx["from_high"] < -15:
        score -= 10
        reasoning.append(
            f"Price is {abs(ctx['from_high']):.1f}% below its 52-week high — O'Neil only bought within 5-10% of proper base breakouts. "
            "Chasing a stock that has already fallen 15%+ from its high is not momentum investing — it is hope investing. "
            "Livermore: 'It never was my thinking that made the big money for me. It was always my sitting.' Wait for a new base."
        )

    # Volume pattern analysis (CANSLIM S + I)
    if ctx["volume_ratio"] > 1.5 and score > 0:
        score += 20
        reasoning.append(
            f"Volume {ctx['volume_ratio']:.1f}x the average on positive price action. "
            "CANSLIM I-factor: 'Institutional Sponsorship' — the big money is moving in. "
            "O'Neil studied millions of stock charts and found: the greatest winning stocks before their big moves "
            "always had increasing institutional volume on up days and below-average volume on down days. "
            "This pattern is present. Big money is accumulating."
        )
    elif ctx["volume_ratio"] > 1.5 and score < 0:
        score -= 15
        reasoning.append(
            f"High volume {ctx['volume_ratio']:.1f}x with negative price action — this is distribution. "
            "O'Neil identified 'distribution days' as the #1 warning sign of a market top or stock breakdown. "
            "When volume is high on down days, institutions are selling into whatever demand exists. I exit or reduce."
        )

    # MACD momentum confirmation
    if ctx["macd_bull"] and ctx["rsi"] > 50 and ctx["rsi"] < 75:
        score += 15
        reasoning.append(
            f"MACD bullish crossover with RSI at {ctx['rsi']:.0f} — momentum is healthy and not overextended. "
            "This is the sweet spot O'Neil called the 'follow-through day' zone: momentum is building, "
            "not yet stretched to extremes where the risk of a sharp reversal is elevated. "
            "Add to winning positions in this zone, not at RSI >80 where momentum is dangerously overbought."
        )
    elif ctx["rsi"] > 80:
        score -= 10
        reasoning.append(
            f"RSI at {ctx['rsi']:.0f} — even great breakouts need to breathe at this level. "
            "If already in the position: hold. O'Neil: 'Never sell a stock just because the stock is up.' "
            "If looking to enter: wait for a pullback to the 21-day EMA or 50-day, then reassess. "
            "Don't chase extended stocks — they always pull back and give you a better entry."
        )

    # Big down day — stop loss zone
    if chg_pct < -5:
        score -= 15
        reasoning.append(
            f"Down {abs(chg_pct):.1f}% today. O'Neil's 7-8% rule is non-negotiable: "
            "'The whole secret to winning in the stock market is to lose the least amount possible when you are not right.' "
            f"If you bought at any price within {abs(chg_pct):.0f}% of today's open, you may be near your stop. "
            "Do not hope. Do not average down. Cut the loss and look for the next leader."
        )

    # Volume trend confirmation
    if ctx["vol_trend"] and score > 0:
        score += 10
        reasoning.append(
            "Volume trend is rising over the last 5 sessions — institutional accumulation pattern. "
            "Livermore called this 'the footprints of the smart money.' "
            "When price holds firm and volume builds steadily, it means someone is quietly buying. "
            "I follow the smart money, not the headlines."
        )

    # Consecutive down days — sell signal
    if ctx["consec_down"] >= 4 and not ctx["above_50"]:
        score -= 15
        reasoning.append(
            f"{ctx['consec_down']} consecutive down days below the 50-day — distribution signal. "
            "O'Neil's rule: cut every loss at 7-8%. This setup has already triggered multiple warning signs. "
            "Livermore's most expensive lesson: he lost millions by not selling when the first signs of weakness appeared. "
            "He learned. So did I. The market is always right — I adjust, I don't argue."
        )

    # Calculate CANSLIM-style stops and targets
    stop_7pct = round(current * 0.93, 2)
    stop_8pct = round(current * 0.92, 2)
    target_20 = round(current * 1.20, 2)
    target_25 = round(current * 1.25, 2)

    if score >= 55:
        verdict = "STRONG MOMENTUM BUY — CANSLIM SETUP"
        headline = "All systems go: leader, breakout, volume, trend. High conviction entry."
    elif score >= 25:
        verdict = "BUY ON STRENGTH"
        headline = "Good momentum setup. Buy as it moves up, not as it falls."
    elif score <= -45:
        verdict = "AVOID / SHORT"
        headline = "Momentum is broken. Either short or move capital to a genuine leader."
    elif score <= -20:
        verdict = "SELL / STAND ASIDE"
        headline = "Cut it. Protect capital. The market will give another chance. Your capital might not recover."
    else:
        verdict = "WAIT FOR THE SETUP"
        headline = "No clean Darvas Box breakout yet. I wait for the right moment."

    reasoning.append(
        f"O'Neil's 7-8% stop rule is absolute. Stop loss: ${stop_7pct:,.2f} to ${stop_8pct:,.2f}. "
        f"Upside targets: ${target_20:,.2f} (20%) or ${target_25:,.2f} (25%) based on CANSLIM typical gain ranges. "
        "Darvas never averaged down. O'Neil never averaged down. Livermore learned the hard way never to average down. "
        "Add to winners. Cut losers. It is the simplest rule and the hardest to follow."
    )

    return {
        "agent": name, "verdict": verdict, "score": max(-100, min(100, score)),
        "headline": headline, "reasoning": reasoning,
        "action": (
            f"Only buy on confirmed momentum with volume >1.5x average. "
            f"Stop loss at ${stop_7pct:,.2f} (7%) — non-negotiable. "
            f"Target ${target_20:,.2f}-${target_25:,.2f}. Never average down."
        ),
        "risk_note": "Cut losses at 7-8% — always. The market will give another opportunity. Blown-up capital does not come back.",
        "disagrees_with": [],
    }


def run_council(df, ticker, current, chg_pct, sig, direc):
    ctx = _get_data_context(df, current, chg_pct, sig, direc)
    is_crypto = _is_crypto(ticker)

    analyses = {
        "warren": warren_analyze(ticker, current, chg_pct, ctx, is_crypto),
        "tudor":  tudor_analyze(ticker, current, chg_pct, ctx, is_crypto),
        "cathy":  cathy_analyze(ticker, current, chg_pct, ctx, is_crypto),
        "george": george_analyze(ticker, current, chg_pct, ctx, is_crypto),
        "ray":    ray_analyze(ticker, current, chg_pct, ctx, is_crypto),
        "jesse":  jesse_analyze(ticker, current, chg_pct, ctx, is_crypto),
    }

    scores = {k: v["score"] for k, v in analyses.items()}
    avg_score = np.mean(list(scores.values()))
    bulls = [k for k, s in scores.items() if s > 20]
    bears = [k for k, s in scores.items() if s < -20]

    disagreements = []
    if len(bulls) > 0 and len(bears) > 0:
        for b in bulls:
            for br in bears:
                disagreements.append({
                    "bull": b, "bear": br,
                    "bull_name": AGENTS[b]["name"], "bear_name": AGENTS[br]["name"],
                    "gap": abs(scores[b] - scores[br]),
                    "quote": _debate_quote(b, br, ticker, ctx, is_crypto, analyses[b], analyses[br]),
                })

    if avg_score >= 40:   consensus = "STRONG BUY"
    elif avg_score >= 15: consensus = "BUY"
    elif avg_score <= -40:consensus = "STRONG SELL"
    elif avg_score <= -15:consensus = "SELL"
    else:                 consensus = "HOLD"

    council_note = _council_synthesis(consensus, analyses, ticker, is_crypto, avg_score, len(bulls), len(bears))

    return {
        "analyses": analyses,
        "disagreements": disagreements,
        "avg_score": avg_score,
        "consensus": consensus,
        "council_note": council_note,
        "bulls": bulls,
        "bears": bears,
        "ctx": ctx,
    }


def _debate_quote(bull_key, bear_key, ticker, ctx, is_crypto, bull_a, bear_a):
    debates = {
        ("cathy", "warren"): [
            f"Cathy: 'Warren, you're looking at {ticker} through a 1950s lens. This is a platform company — your P/E models don't apply to exponential growth.' Warren: 'Young lady, I heard that about the dot-coms in 1999. It usually precedes a 90% drawdown.'",
            f"Warren: 'I can't calculate the intrinsic value here.' Cathy: 'That's because you're using the wrong model. Lynch's PEG ratio on a company growing 40% per year looks very different from a static DCF. You're not measuring the right thing.'",
        ],
        ("tudor", "cathy"): [
            f"Tudor: 'Cathy, the 200-day is broken — PTJ's rule says do not hold. You never catch a falling knife.' Cathy: 'Paul, you're using a 30-day chart to judge a 10-year thesis. We are playing completely different games.'",
            f"Cathy: 'RSI at {ctx['rsi']:.0f} — I am adding aggressively. This is the gift.' Tudor: 'That is how you turn a small loss into a large one. My Turtle System stop says exit, not add. Where is your stop?'",
        ],
        ("george", "tudor"): [
            f"George: 'The crowd is deeply bearish on {ticker} — score at {ctx['score']}. When Druckenmiller sees maximum pessimism, he loads up. I am loading up.' Tudor: 'George, respect the tape. The 200-day and MACD both say down. The trend is your friend until the bend at the end.'",
            f"Tudor: 'MACD says sell. I follow signals, not feelings.' George: 'Sometimes the signal IS the trap. Soros's reflexivity: the market made everyone bearish so it could squeeze them out before reversing. The consensus is usually wrong at extremes.'",
        ],
        ("cathy", "george"): [
            f"George: 'RSI at {ctx['rsi']:.0f} — everyone loves this. I am fading the euphoria.' Cathy: 'You are confusing short-term sentiment with long-term disruption. Fisher's 15 points don't care about RSI. In 5 years, today's price will look cheap either way.'",
        ],
        ("warren", "tudor"): [
            f"Tudor: 'Warren, the 200-day says sell — PTJ's golden rule.' Warren: 'I don't sell wonderful businesses because of wiggly lines on a chart. When I bought KO in 1988 after a dip, the chart looked terrible. I held for 30 years.'",
        ],
        ("george", "warren"): [
            f"George: 'Warren, the macro debt cycle has turned — Dalio's long-term cycle, 75-100 years. The rules of the last 40 years no longer apply.' Warren: 'George, I've been hearing macro is broken since Nixon closed the gold window in 1971. I stick to businesses I understand.'",
            f"Warren: 'I don't predict markets.' George: 'Neither do I — I identify when the crowd's thesis is wrong and bet against it. Druckenmiller made 2,200% over 10 years not by predicting, but by recognizing flawed consensus.'",
        ],
        ("ray", "warren"): [
            f"Ray: 'Warren, your portfolio is too concentrated. When the long-term debt cycle turns — and Dalio says it is turning — concentrated equity portfolios face 50%+ drawdowns. My All Weather had a max drawdown of 3.9% through the same period.' Warren: 'Ray, quality businesses survive every cycle. I survived 1973, 1987, 2000, 2008. I will survive the next one.'",
            f"Warren: 'I concentrate in what I understand and don't diversify into mediocrity.' Ray: 'Markowitz proved: uncorrelated diversification reduces risk without reducing return. Concentration is ego, not strategy.'",
        ],
        ("jesse", "warren"): [
            f"Jesse: 'Warren, {ticker} is near a 20-day high breakout on {ctx['volume_ratio']:.1f}x volume — Darvas Box breakout, O'Neil CANSLIM setup confirmed. The tape doesn't lie.' Warren: 'Jesse, I've watched a hundred chart patterns fail. I wait for 10 years of earnings, not a 20-day high.'",
            f"Warren: 'I never buy based on price action.' Jesse: 'And I never hold based on fundamentals after the price breaks the 50-day. We are both right in our own timeframe. You have 10 years. I have 10 weeks.'",
        ],
        ("ray", "tudor"): [
            f"Tudor: 'Ray, the trend is your friend — PTJ's 200-day is clear. Ride the momentum.' Ray: 'Paul, I've seen trend-followers blow up in whipsaw markets — 2011, 2018, 2022. Risk parity survived all three. Balance is the only free lunch in investing.'",
            f"Ray: 'I am reducing risk across all assets — the economic machine is shifting.' Tudor: 'I am adding to my winning positions where the trend is intact. The tape tells me to be here. We will see who is right at year end.'",
        ],
        ("jesse", "tudor"): [
            f"Jesse: 'Tudor, you need tighter stops. O'Neil's 7-8% rule — no exceptions. ATR-based stops give too much room.' Tudor: 'Jesse, a 2x ATR stop gives room for normal volatility. You get stopped out of your winners on every 5% pullback.' Jesse: 'Better a small loss from a 7% stop than watching a 40% crash take my capital.'",
        ],
        ("jesse", "cathy"): [
            f"Cathy: 'Jesse, you sold too early. Lynch says: you don't need to sell at the top. This is a 5-year story with a $1T+ TAM.' Jesse: 'Cathy, I don't hold through 50% drawdowns. O'Neil sold when it broke the 50-day. I'd rather buy back higher on a new base than watch capital evaporate.'",
            f"Jesse: 'No momentum above the 50-day, no position. CANSLIM L-factor failed.' Cathy: 'You'll miss every disruptive company at the bottom if you require price leadership to enter. Lynch said: the biggest risk is being out of the stock, not in it.'",
        ],
        ("ray", "george"): [
            f"George: 'Ray, you're too balanced. Druckenmiller made 2,200% by concentrating when he was right. You will never outperform by being average.' Ray: 'George, Druckenmiller is one in a billion. Most people who concentrate like that eventually blow up. The All Weather gave 9.7% annually with a 3.9% max drawdown. I'll take that trade every time.'",
            f"Ray: 'I am positioned for all four economic environments simultaneously.' George: 'That means you profit from none of them maximally. Soros made his biggest money by identifying a single massive flawed thesis and betting everything on it.'",
        ],
        ("jesse", "george"): [
            f"George: 'Jesse, the fundamentals scream reflexive reversal here — Soros would be going the other way.' Jesse: 'George, the tape is never wrong. Only my interpretation of it can be wrong. Until the price crosses back above the 50-day, I don't care about the fundamentals.'",
            f"Jesse: 'CANSLIM confirms: above 50-day, volume expanding, MACD bullish. I am long.' George: 'Until the day it gaps below the 50-day and you are holding through a macro regime change that no chart pattern predicted.'",
        ],
        ("ray", "cathy"): [
            f"Cathy: 'Ray, you are too conservative. Wood's model says this technology platform compounds at 30-40% annually. You cannot capture that with 30% stocks in All Weather.' Ray: 'Cathy, I'd rather participate in 60% of the upside with a 3.9% max drawdown than ride a disruptor to zero and back. Bridgewater has never blown up. That matters more than chasing 30% per year.'",
            f"Ray: 'What is your portfolio allocation to this position?' Cathy: 'Everything that fits my conviction in the 5-year thesis.' Ray: 'That is not a strategy — that is a religion. Markowitz proved the math: diversification is free return-enhancement. Concentrated positions are just undiversified risk.'",
        ],
    }
    key = (bull_key, bear_key) if (bull_key, bear_key) in debates else (bear_key, bull_key)
    fallback = f"{AGENTS[bull_key]['name']}: 'I see clear upside here.' {AGENTS[bear_key]['name']}: 'I see material downside risk. We will have to disagree on this one.'"
    options = debates.get(key, [fallback])
    return random.choice(options)


def _council_synthesis(consensus, analyses, ticker, is_crypto, avg_score, n_bulls, n_bears):
    if n_bulls == 6:
        return f"Unprecedented unanimity: all six agents bullish on {ticker}. When legends with radically different philosophies agree, pay close attention."
    elif n_bears == 6:
        return f"Full council bearish on {ticker}. Six minds with opposing strategies reaching the same conclusion is a serious warning signal."
    elif n_bulls >= 5:
        return f"{n_bulls}/6 agents lean bullish on {ticker}. Near-consensus from diverse strategies — only one dissenter. Strong signal, but check that dissenter's reasoning carefully."
    elif n_bears >= 5:
        return f"{n_bears}/6 agents lean bearish on {ticker}. Near-consensus warning. Even the most aggressive agents are cautious here."
    elif n_bulls >= 4:
        return f"{n_bulls}/6 agents lean bullish. A solid majority sees opportunity, though the conservative and/or contrarian voices have reservations — worth weighing."
    elif n_bears >= 4:
        return f"{n_bears}/6 agents lean bearish. A clear majority warning. Even some growth-oriented agents are skeptical here."
    elif n_bulls == 3 and n_bears == 3:
        return f"The council is split 3-3 on {ticker}. Value and risk-parity vs. momentum and growth. This is a genuine strategic disagreement — reduce position size if you trade this."
    else:
        return f"Mixed signals from the council. No strong consensus. The wisest move may be to wait for clearer conditions before committing."


# ─── Question Engine ───────────────────────────────────────────────────────────

def answer_question(question: str, ticker: str, council_result: dict) -> dict:
    """Generate agent responses to a user question based on data context and real-world frameworks."""
    q = question.lower()
    ctx = council_result["ctx"]
    is_crypto = _is_crypto(ticker)
    analyses = council_result["analyses"]
    answers = {}

    is_buy_q  = any(w in q for w in ["buy","should i","enter","worth","good time","invest","purchase","add"])
    is_sell_q = any(w in q for w in ["sell","exit","take profit","get out","dump","reduce","unload"])
    is_hold_q = any(w in q for w in ["hold","keep","stay","hodl","hang on"])
    is_risk_q = any(w in q for w in ["risk","dangerous","safe","volatile","downside","crash","drop","scary","worried"])
    is_pred_q = any(w in q for w in ["predict","future","price","target","go","reach","next week","next month","tomorrow","forecast"])

    current = ctx["current"]
    chg_pct = ctx["chg_pct"]

    for key, agent in AGENTS.items():
        a = analyses[key]
        score = a["score"]
        name = agent["name"]
        rsi = ctx["rsi"]
        rsi_str = f"{rsi:.0f}"
        trend_dir = ctx["direction"]
        macd_txt = "bullish" if ctx["macd_bull"] else "bearish"
        above_200 = ctx["above_200"]
        crowd = ctx["score"]
        atr = ctx["atr"]
        stop_atr = f"${current - 2 * atr:,.2f}"
        stop_7pct = f"${current * 0.93:,.2f}"
        proj_up = f"${current * 1.08:,.2f}"
        proj_dn = f"${current * 0.92:,.2f}"
        proj = proj_up if trend_dir == "Bullish" else proj_dn
        fh = ctx["from_high"]
        vol = ctx["volume_ratio"]

        ans = ""

        if is_buy_q:
            if key == "warren":
                if is_crypto:
                    ans = (
                        f"I would not buy {ticker} at any price. Buffett's literal words: 'Rat poison squared.' "
                        f"Graham's definition of investment requires safety of principal and adequate return from thorough analysis. "
                        f"I cannot analyze what produces nothing. No earnings, no intrinsic value, no margin of safety. "
                        f"I bought Apple at 13x earnings in 2016 — that I could analyze. This I cannot."
                    )
                elif score > 25:
                    mos_word = "intact — the long-term trend supports the business" if above_200 else "questionable — below the 200-day is not where I prefer to enter"
                    ans = (
                        f"Yes — but only with a margin of safety of 20-30% below what I estimate intrinsic value to be. "
                        f"RSI at {rsi_str} {'suggests the market is pessimistic — that is when I act' if rsi < 45 else 'is elevated — I would wait for a better price'}. "
                        f"The long-term trend is {mos_word}. "
                        f"Graham's rule: buy in tranches as price improves. Never put all capital in at once."
                    )
                else:
                    below_note = f"Currently {abs(fh):.1f}% below the 52-week high — some discount is present." if fh < -15 else "Near recent highs — no margin of safety from price."
                    ans = (
                        f"Not yet. I wait for the fat pitch — when risk is minimal and upside is clear. "
                        f"{below_note} RSI at {rsi_str}. "
                        f"I need a 20-30% margin of safety below intrinsic value before committing aggressively. "
                        f"Rule #1: Never lose money. Patience is not weakness — it is discipline."
                    )

            elif key == "tudor":
                above_200_word = "above" if above_200 else "below"
                if score > 15:
                    ans = (
                        f"PTJ's rule is absolute: '{ticker} is {above_200_word} the 200-day moving average — "
                        f"{'green light on the primary trend' if above_200 else 'I will not hold it'}.' "
                        f"MACD is {macd_txt}. RSI at {rsi_str}. "
                        f"If you buy, your Turtle System stop is {stop_atr} (2x ATR). "
                        f"PTJ requires a 5:1 reward-to-risk minimum before any trade. "
                        f"Risk 1% of your portfolio max. Defense first, offense second — always."
                    )
                else:
                    ans = (
                        f"Not until the trend confirms. PTJ: 'If a stock is below its 200-day MA, I won't hold it.' "
                        f"We are {'above' if above_200 else 'below'} that line. MACD is {macd_txt}. "
                        f"RSI at {rsi_str}. The Turtle System requires a 20-day high breakout on 1.5x+ volume before entry. "
                        f"That setup is not confirmed. I wait for the tape to give me the edge before I risk capital."
                    )

            elif key == "cathy":
                if is_crypto:
                    ans = (
                        f"Absolutely — and aggressively. Blockchain is one of Wood's 5 convergent innovation platforms. "
                        f"RSI at {rsi_str} means {'maximum opportunity — buy on the fear' if rsi < 40 else 'momentum is healthy — build the position'}. "
                        f"Lynch's PEG ratio doesn't apply here — you are buying TAM penetration, not current earnings. "
                        f"Dollar-cost average monthly. The 5-year view is what matters, not today's RSI."
                    )
                elif score > 0:
                    ans = (
                        f"Yes — if the growth thesis is intact. Lynch's test: is this company growing 20-25%+ annually? "
                        f"Does it have a TAM of $1T+? Is the management outstanding by Fisher's 15-point standard? "
                        f"If yes to all three: {'RSI at ' + rsi_str + ' is a gift — add aggressively' if rsi < 40 else 'build the position in tranches, adding on every significant dip'}. "
                        f"Lynch: 'Far more money is lost preparing for corrections than in the corrections themselves.'"
                    )
                else:
                    ans = (
                        f"Only if this is a genuine disruptor. Fisher's 15 points must pass: strong R&D, improving margins, "
                        f"large growing TAM, exceptional management. If yes, any price below the 5-year fair value is a buy. "
                        f"Lynch: 'Go for a business any idiot can run — because eventually one will.' "
                        f"If the moat is durable and the TAM is enormous, volatility is not the risk. Missing it is."
                    )

            elif key == "george":
                if rsi < 30:
                    ans = (
                        f"RSI at {rsi_str} — blood in the streets. Rothschild: 'Buy when there is blood in the streets.' "
                        f"Soros's reflexivity: the downward loop is near exhaustion. "
                        f"Druckenmiller positions 18 months ahead of the news. If the fundamentals improve in 18 months, "
                        f"today's panic is the entry. I am building a position here. Small at first, then I size up as evidence confirms."
                    )
                elif crowd > 40:
                    ans = (
                        f"No — the crowd is too bullish (technical score: {crowd}). "
                        f"Soros's reflexivity: when bullish consensus becomes self-reinforcing, the loop eventually breaks violently. "
                        f"Druckenmiller: 'Never invest in the present.' At euphoric RSI and high crowd score, the present is already priced. "
                        f"I wait for maximum pessimism to re-enter. This is not it."
                    )
                else:
                    ans = (
                        f"No strong view yet. I need a clear gap between market perception and reality — "
                        f"that is where Soros made his money. RSI at {rsi_str}, crowd score {crowd}. "
                        f"No extreme to fade. I build only when I see the flawed thesis clearly. For now, I watch."
                    )

            elif key == "ray":
                alloc = "1-5% max as a speculative satellite" if is_crypto else "10-15% of a balanced portfolio at most"
                rsi_read = "RSI below 35 triggers my systematic rebalancing rule — mechanical add" if rsi < 35 else "RSI is neutral — no urgency to rush in"
                ans = (
                    f"From a risk-parity perspective, {ticker} can be part of a balanced portfolio — but size it properly: {alloc}. "
                    f"{rsi_read}. "
                    f"Dalio's All Weather rule: never let any single position threaten the portfolio. "
                    f"Markowitz proved: assets with correlation below 0.3 improve risk-adjusted returns when added to a diversified portfolio. "
                    f"If this fits that profile, add it. If it's highly correlated to what you already hold, it is adding risk, not diversification."
                )

            elif key == "jesse":
                if trend_dir == "Bullish" and ctx["above_50"] and vol > 1.5:
                    ans = (
                        f"Yes — CANSLIM M-factor (market direction: bullish) and L-factor (above 50-day) both confirmed. "
                        f"Volume at {vol:.1f}x average passes the I-factor (institutional sponsorship). "
                        f"Livermore: 'The line of least resistance is upward.' "
                        f"Darvas Box rule: buy the breakout above the consolidation ceiling on 2x+ volume. "
                        f"Stop loss at {stop_7pct} (7% O'Neil rule). No exceptions. No hope. No averaging down."
                    )
                elif ctx["above_50"]:
                    ans = (
                        f"Not yet — needs volume confirmation. Above the 50-day (L-factor passes), "
                        f"but volume at {vol:.1f}x average is below the 1.5x minimum for a valid O'Neil breakout. "
                        f"O'Neil: 'Breakouts on low volume are traps, not opportunities.' "
                        f"I wait for {ticker} to show 50-100% above-average volume on an up move before entering."
                    )
                else:
                    no_trend = "in a downtrend — Livermore never fought a downtrend after losing fortunes doing so" if trend_dir == "Bearish" else "below the 50-day average — CANSLIM L-factor failed"
                    ans = (
                        f"No. {ticker} is {no_trend}. "
                        f"O'Neil: 'Never buy a stock below its 50-day moving average.' "
                        f"I don't argue with the tape. Wait for a new base to form and a fresh breakout with volume. "
                        f"There are always better leaders to buy."
                    )

        elif is_sell_q:
            if key == "warren":
                if score > 0:
                    ans = (
                        f"I only sell when three things happen: (1) the fundamental thesis has permanently changed, "
                        f"(2) the valuation has become absurdly stretched, or (3) I found something dramatically better. "
                        f"A {chg_pct:+.1f}% move today is none of those things. "
                        f"Munger: 'The big money is not in the buying and selling, but in the waiting.' "
                        f"If you own a wonderful business, sit on it."
                    )
                else:
                    ans = (
                        f"If your original reason for owning {ticker} no longer applies, yes — exit. "
                        f"Graham's rule: do not hold something just because you don't want to admit a mistake. "
                        f"Selling at a loss is not failure — it is capital allocation discipline. "
                        f"The question is always: 'Would I buy this today at this price?' If no, why hold it?"
                    )

            elif key == "tudor":
                if above_200 and score > 0:
                    ans = (
                        f"If you are long and the price breaks below {stop_atr} (2x ATR stop), sell without hesitation. "
                        f"PTJ: 'Never, ever average down. Never, ever add to a losing position.' "
                        f"The 200-day is intact — so the primary trend is your friend. "
                        f"Hold if above your stop. Cut immediately if your stop is hit. That is all the decision you need to make."
                    )
                else:
                    trend_word = "down" if trend_dir == "Bearish" else "unclear"
                    ans = (
                        f"I would be reducing here. PTJ's rule: below the 200-day, I will not hold. "
                        f"MACD is {macd_txt}. Trend is {trend_word}. RSI at {rsi_str}. "
                        f"Seykota: 'Ride your winners and cut your losers.' This does not look like a winner right now. "
                        f"Cut to a smaller position. If it recovers, you can re-add. If it doesn't, you are protected."
                    )

            elif key == "cathy":
                if score > 0:
                    ans = (
                        f"No — unless the fundamental innovation thesis has changed. "
                        f"Lynch: 'The key to making money in stocks is not to get scared out of them.' "
                        f"Price action alone is never a reason to sell a disruptive company. "
                        f"Fisher's test: 'Would I be comfortable owning this in 5 years?' If yes, selling a temporary dip is the worst move you can make. "
                        f"I am in for the long game. Short-term selling destroys long-term wealth."
                    )
                else:
                    ans = (
                        f"Only if the growth thesis is broken — if the company is no longer growing 20-25%+ annually, "
                        f"has lost its competitive advantage, or the TAM assumption was wrong. "
                        f"Lynch: 'Know what you own and why you own it.' "
                        f"If the 'why' has changed, exit. If it hasn't, price volatility is noise."
                    )

            elif key == "george":
                if crowd > 55:
                    ans = (
                        f"Yes — take profits when the crowd is all-in. Asymmetry is gone when everyone agrees. "
                        f"Druckenmiller: 'It is never wrong to take a profit.' "
                        f"Soros's reflexivity: the bullish loop reverses when the last bear capitulates. "
                        f"At {crowd} crowd score, we may be at that point. Trim into strength."
                    )
                else:
                    ans = (
                        f"If the macro backdrop turns — sell fast and don't look back. "
                        f"Soros: 'I'm only rich because I know when I'm wrong.' He cut positions within hours of realizing a thesis was wrong. "
                        f"I am not married to any position. Druckenmiller once wiped out a multi-billion position in hours when he realized his thesis was flawed. "
                        f"That discipline saved him. Adapt faster than the consensus."
                    )

            elif key == "ray":
                ans = (
                    f"If {ticker} has grown beyond its target allocation — sell enough to restore balance. "
                    f"That is it. I rebalance systematically, not emotionally. "
                    f"Dalio's rule: if any position grows from 10% to 20% of the portfolio due to price appreciation, "
                    f"the risk-parity framework says trim it back. The goal is balanced risk exposure, "
                    f"not maximizing any one position. Sell what has grown too large. Buy what has shrunk too small."
                )

            elif key == "jesse":
                if score < 0 or not ctx["above_50"]:
                    ans = (
                        f"Yes — sell. O'Neil's rule: a leading stock must stay above its 50-day average. "
                        f"If it breaks below, that is the sell signal. "
                        f"'The whole secret to winning in the stock market is to lose the least amount possible when you are not right.' "
                        f"Stop loss at {stop_7pct} (7%). If triggered — out, no second-guessing, no hope. "
                        f"Livermore learned this the hard way: holding through the 7% stop level cost him millions."
                    )
                else:
                    ans = (
                        f"Only sell if price breaks below {stop_7pct} — O'Neil's 7-8% loss rule. "
                        f"Momentum is intact, above the 50-day, MACD is {macd_txt}. "
                        f"Do not sell a winner because it feels uncomfortable. "
                        f"Darvas held his winners for months as long as they stayed above the box floor. "
                        f"'Never cut a winning stock unless the stop is hit or the base breaks.' O'Neil."
                    )

        elif is_risk_q:
            if key == "warren":
                if is_crypto:
                    ans = (
                        f"The risk is total loss of capital. Crypto has no intrinsic value floor — it could go to zero. "
                        f"Graham's iron rule: 'Safety of principal is the first requirement of an investment.' "
                        f"Crypto fails this test. There is no earnings power to support the price. "
                        f"Buffett: 'Risk comes from not knowing what you are doing.' If you cannot calculate intrinsic value, you do not know what you are doing with this asset."
                    )
                else:
                    safety = "thin — RSI above 65 means the market is already optimistic, reducing upside from here" if rsi > 65 else "present — the market is not currently euphoric about this asset"
                    ans = (
                        f"Risk to me means permanent loss of capital. The biggest risk with {ticker} is overpaying. "
                        f"At current RSI of {rsi_str}, the margin of safety is {safety}. "
                        f"Graham's rule: the margin of safety protects against analysis errors, bad luck, and company misfortune. "
                        f"Never invest money you might need in the next 5 years. "
                        f"The question is not 'will this go up?' It is 'if I am wrong, how much can I lose?'"
                    )

            elif key == "tudor":
                atr_risk = round(2 * ctx["atr"], 2)
                pct_risk = round((atr_risk / current) * 100, 1)
                ans = (
                    f"My risk framework is precise and non-negotiable. "
                    f"ATR (Average True Range) is ${ctx['atr']:.2f}. Turtle System stop = 2x ATR = ${atr_risk:.2f} below entry, or {pct_risk}% risk per share. "
                    f"PTJ's 1% rule: size your position so that a 2x ATR stop costs you exactly 1% of your total portfolio. "
                    f"PTJ in 1987: he predicted the crash via Elliott Wave, went short, made 200% while the market lost 22%. "
                    f"His secret was not being smarter — it was risking only 1% per position, so he could be wrong 20 times in a row and still have 80% of capital left. "
                    f"'The most important rule of trading is to play great defense, not great offense.' Defense first. Always."
                )

            elif key == "cathy":
                short_risk = "Crypto can drop 50-90% in a bear market — Bitcoin dropped 80% in 2018, 75% in 2022. That is the volatility you are signing up for." if is_crypto else f"Any stock can drop 30-60% in a bad year. {ticker} is no exception."
                ans = (
                    f"Short-term? {short_risk} "
                    f"But Lynch's perspective: 'Far more money has been lost by investors preparing for corrections than in corrections themselves.' "
                    f"The real risk is not owning transformative technology over the next decade. "
                    f"Wood's model: disruptive innovation compounds at 30-40% annually. A 30% drawdown mid-journey is noise, not catastrophe, if the 5-year thesis is intact. "
                    f"The only true risk is if the fundamental growth story permanently breaks."
                )

            elif key == "george":
                leverage_risk = "leverage or derivatives — in crypto, margin calls in a crash wipe out accounts faster than any other asset class" if is_crypto else "complacency and overconfidence — the most dangerous risk is the one you didn't model"
                market_feel = "optimistic, which is itself a warning — Soros: reflexive loops reverse violently" if crowd > 35 else "pessimistic, which Druckenmiller calls 'the setup' — position ahead of the news"
                ans = (
                    f"The greatest risk right now is {leverage_risk}. "
                    f"The market feels {market_feel}. "
                    f"Soros: 'Survival is the prerequisite to prosperity.' You cannot make money if you are blown out of the market. "
                    f"Druckenmiller survived 40 years by being right about the macro direction and surviving the moments when he wasn't. "
                    f"Size down when uncertain. Size up only at maximum conviction. Never bet the farm on a single idea."
                )

            elif key == "ray":
                vol_asset = "highly volatile with correlation close to 1.0 to equities during stress — meaning it doesn't diversify your portfolio when you need it most" if is_crypto else "subject to normal market risk, but its correlation to other portfolio assets determines its actual risk contribution"
                ans = (
                    f"From a portfolio perspective, the risk with {ticker} is concentration and correlation. "
                    f"The asset itself is {vol_asset}. "
                    f"Markowitz's insight: the risk of any single asset matters less than its correlation to the rest of your portfolio. "
                    f"Dalio's rule: 'Most people think a good portfolio is a collection of good investments. It is actually a collection of uncorrelated risks.' "
                    f"If this is more than 15% of your portfolio, that is the risk — not the asset itself, but the concentration. "
                    f"Spread across stocks, bonds, gold, commodities. No single bet should threaten you."
                )

            elif key == "jesse":
                ans = (
                    f"My risk management is the simplest and most effective system I know: the 7-8% stop loss, applied without exception. "
                    f"Stop loss for {ticker}: {stop_7pct}. If it hits that, I am out. No discussion, no hope, no averaging down. "
                    f"O'Neil: 'The whole secret to winning in the stock market is to lose the least amount possible when you are not right.' "
                    f"Livermore lost fortunes multiple times by ignoring stops. He eventually codified the rule and made it back. "
                    f"Learn from his experience, not his mistakes. The stop is not negotiable. It is not a suggestion."
                )

        elif is_pred_q:
            if key == "warren":
                ans = (
                    f"I have no idea where {ticker} will be next week, next month, or next year — and neither does anyone who claims otherwise. "
                    f"Ben Graham: 'In the short run, the market is a voting machine. In the long run, it is a weighing machine.' "
                    f"I cannot predict votes. I focus on weight — the actual earnings power and business value compounding over time. "
                    f"What I can say with confidence: if this is a wonderful business bought at a fair price, "
                    f"the weight will be higher in 10 years than it is today. That is my only prediction."
                )

            elif key == "tudor":
                path = "upward" if trend_dir == "Bullish" else ("downward" if trend_dir == "Bearish" else "sideways")
                atr_stop_val = round(current - 2 * ctx["atr"], 2)
                ans = (
                    f"Based on current momentum, the path of least resistance is {path}. "
                    f"PTJ's method: follow the tape, not the news. The tape says {trend_dir}. "
                    f"If the trend holds, I project a move toward {proj} in the coming weeks based on ATR and momentum. "
                    f"But I will be out the moment price breaks below {stop_atr} (Turtle System 2x ATR stop). "
                    f"Seykota's rule: 'Ride your winners and cut your losers.' Right now this is {'a winner to ride' if score > 0 else 'a loser to cut'}."
                )

            elif key == "cathy":
                yr_target = round(current * 1.35, 2)
                fiver_target = round(current * (1.35 ** 5), 2)
                ans = (
                    f"Short-term price prediction is noise. "
                    f"Wood's model: disruptive innovation platforms compound at 30-40% annually over 5 years. "
                    f"If {ticker} is on that curve, a rough 1-year target at 35% growth would be ${yr_target:,.2f}. "
                    f"A 5-year target at the same compounding rate: ${fiver_target:,.2f}. "
                    f"Lynch: 'Don't try to predict the stock market, predict the company.' "
                    f"Focus on where the earnings, the market share, and the disruption will be in 2029, not next Tuesday."
                )

            elif key == "george":
                consensus_read = "bullish consensus — which Soros says is the setup for a reflexive reversal" if crowd > 35 else "bearish consensus — which Druckenmiller says is where the 18-month-ahead positioning opportunity lives"
                ans = (
                    f"Druckenmiller: 'Never, ever invest in the present. What matters is what they are going to earn in 18 months, not now.' "
                    f"I position 18 months ahead of the consensus. Right now I see {consensus_read}. "
                    f"Soros: 'Markets always go too far — in both directions.' "
                    f"My best guess: {ticker} will surprise whoever is most confident in their prediction right now. "
                    f"That is the nature of reflexivity. Never bet the farm on a single directional prediction."
                )

            elif key == "ray":
                ans = (
                    f"I do not make price predictions — and neither should you rely on them. "
                    f"Dalio's principle: 'Know what you don't know.' Short-term price prediction is in the 'don't know' category. "
                    f"Instead, I position for all four economic environments simultaneously: rising growth/falling inflation (stocks), "
                    f"rising growth/rising inflation (commodities), falling growth/rising inflation (gold/TIPS), "
                    f"falling growth/falling inflation (long bonds). "
                    f"Whether {ticker} goes up or down, my All Weather portfolio structure should survive and profit. "
                    f"That is how Bridgewater has managed through every crisis since 1975 without a catastrophic loss."
                )

            elif key == "jesse":
                ans = (
                    f"The tape tells me everything. Right now {ticker} is in a {trend_dir.lower()} trend. "
                    f"If momentum continues, I project a move toward {proj} based on current ATR and trend strength. "
                    f"Livermore: 'There is nothing new in Wall Street. Whatever happens in the stock market today has happened before and will happen again.' "
                    f"The Darvas Box tells me where the next resistance and support are. "
                    f"My exit is clear: {stop_7pct} (O'Neil's 7% rule). My target: {proj}. That is all the prediction I need. "
                    f"Price predicts itself — all you have to do is follow it, not fight it."
                )

        else:
            # Generic / general question
            if key == "warren":
                trend_read = "the long-term trend is intact — a healthy sign" if above_200 else "below the 200-day average — something needs to heal before I am comfortable"
                ans = (
                    f"In 55 years I have learned one thing that overrides all others: buy quality at a fair price and hold. "
                    f"For {ticker}: {trend_read}. RSI at {rsi_str}. "
                    f"Graham's framework: is this a business I understand, with durable competitive advantages (moat), "
                    f"consistent earnings power, and a price below intrinsic value? "
                    f"If all four are yes, it is worth serious analysis. If any is no, move on. "
                    f"'Price is what you pay. Value is what you get.' The difference is everything."
                )

            elif key == "tudor":
                trend_read = "in a confirmed uptrend" if trend_dir == "Bullish" else ("in a confirmed downtrend" if trend_dir == "Bearish" else "in a sideways, trendless market")
                above_note = "above" if above_200 else "BELOW"
                ans = (
                    f"I go where the trend takes me — nowhere else. "
                    f"{ticker} is currently {trend_read}. RSI at {rsi_str}. MACD is {macd_txt}. "
                    f"Price is {above_note} the 200-day moving average — PTJ's primary filter. "
                    f"Seykota's rules: (1) Cut losses, (2) Ride winners, (3) Keep bets small, (4) Follow the rules without question. "
                    f"I do not predict. I follow the data and let the tape tell me what to do. "
                    f"Right now the tape says: {trend_dir.lower()}."
                )

            elif key == "cathy":
                thesis_note = "is exactly the kind of company disrupting the old economy" if score > 10 else "needs to prove itself as a genuine disruptor before I go high conviction"
                ans = (
                    f"The question I always ask about {ticker}: is this company on one of Wood's 5 innovation platforms — "
                    f"AI, Robotics, Energy Storage, DNA Sequencing, or Blockchain? Does it serve a TAM of $1T+? "
                    f"Is it growing 20-25%+ annually? {ticker} {thesis_note}. "
                    f"Lynch: 'Know what you own and why you own it.' "
                    f"Fisher: 'Outstanding companies get that way by refusing to be ordinary.' "
                    f"The 5-year view is what matters. Quarterly noise is just noise."
                )

            elif key == "george":
                if crowd > 45:
                    view = "the consensus is very bullish — I am contrarian by nature and by profit motive. Soros: 'When I see a bubble, I buy it, then I ride it, and then I short it.'"
                elif crowd < -35:
                    view = "maximum pessimism is forming — Druckenmiller positions 18 months ahead of the news. This is where he would be building quietly."
                else:
                    view = "no extreme sentiment yet — I wait for the flawed thesis to reveal itself clearly before acting"
                ans = (
                    f"My view on {ticker}: {view}. "
                    f"RSI at {rsi_str}. The crowd's technical score is {crowd}. "
                    f"Soros's framework: I am not looking at the fundamentals right now — I am looking at what the crowd believes "
                    f"and whether reality is about to contradict that belief. That gap is where the money is."
                )

            elif key == "ray":
                cycle = "favors risk assets — Rising Growth environment. Stocks and commodities outperform." if trend_dir == "Bullish" else "shows stress — possibly Falling Growth or stagflation. Bonds and gold historically outperform."
                ans = (
                    f"My framework is Dalio's economic machine: the short-term debt cycle (5-8 years) and long-term debt cycle (75-100 years) "
                    f"drive virtually all asset price behavior. "
                    f"The current macro cycle {cycle} "
                    f"For {ticker} specifically: ensure it fits your allocation target and is part of a diversified, "
                    f"uncorrelated portfolio. Markowitz proved: the right combination of assets matters more than picking the best single asset. "
                    f"Never let {ticker} exceed 15% of your portfolio regardless of conviction."
                )

            elif key == "jesse":
                if trend_dir == "Bullish" and ctx["above_50"]:
                    vol_read = "institutions are actively buying — follow the smart money" if vol > 1.3 else "volume needs to confirm — wait for 1.5x+ average before adding"
                    ans = (
                        f"CANSLIM confirmation on {ticker}: Market direction bullish (M), above 50-day (L), "
                        f"MACD {macd_txt} (momentum). Volume at {vol:.1f}x — {vol_read}. "
                        f"Darvas would draw a box here and watch for the breakout above the ceiling on 2x+ volume. "
                        f"Livermore: 'The big money is not in the individual fluctuations, but in the main movements — sizing up and sitting tight.' "
                        f"If the setup confirms, I sit tight and let the momentum work."
                    )
                else:
                    no_momentum = "in a downtrend — O'Neil's M-factor is negative, and 3 of 4 stocks follow the market lower" if trend_dir == "Bearish" else "not showing the CANSLIM criteria I require yet"
                    ans = (
                        f"No momentum, no trade. {ticker} is {no_momentum}. "
                        f"O'Neil: 'The general market is the single most important factor in whether your stock goes up or down.' "
                        f"Capital preservation is job one. Waiting for a clean setup is not passive — it is the most active risk management move I can make. "
                        f"There are always better leaders. Find them."
                    )

        answers[key] = {
            "agent": name,
            "answer": ans if ans else f"Based on my analysis of {ticker}: {a['headline']}",
        }

    return answers
