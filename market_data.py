import yfinance as yf
import pandas as pd
import requests
from datetime import datetime, timedelta

POPULAR_STOCKS = {
    # Big Tech
    "Apple": "AAPL", "Microsoft": "MSFT", "NVIDIA": "NVDA", "Amazon": "AMZN",
    "Alphabet (Google)": "GOOGL", "Meta (Facebook)": "META", "Tesla": "TSLA",
    "Broadcom": "AVGO", "AMD": "AMD", "Intel": "INTC", "Qualcomm": "QCOM",
    "Netflix": "NFLX", "Salesforce": "CRM", "Adobe": "ADBE", "Oracle": "ORCL",
    "Palantir": "PLTR", "Snowflake": "SNOW", "CrowdStrike": "CRWD",
    "Cloudflare": "NET", "Datadog": "DDOG", "ServiceNow": "NOW",
    # Finance
    "JPMorgan Chase": "JPM", "Visa": "V", "Mastercard": "MA",
    "Berkshire Hathaway": "BRK-B", "Goldman Sachs": "GS", "Bank of America": "BAC",
    "American Express": "AXP", "BlackRock": "BLK", "Coinbase": "COIN",
    "Robinhood": "HOOD", "Block (Square)": "SQ", "PayPal": "PYPL",
    "MicroStrategy": "MSTR",
    # Healthcare
    "Johnson & Johnson": "JNJ", "UnitedHealth": "UNH", "Pfizer": "PFE",
    "Eli Lilly": "LLY", "AbbVie": "ABBV", "Moderna": "MRNA",
    # Consumer & Retail
    "Walmart": "WMT", "Nike": "NKE", "Starbucks": "SBUX", "McDonald's": "MCD",
    "Costco": "COST", "Home Depot": "HD", "Disney": "DIS",
    "Spotify": "SPOT", "Uber": "UBER", "Airbnb": "ABNB", "DoorDash": "DASH",
    # Energy
    "ExxonMobil": "XOM", "Chevron": "CVX", "ConocoPhillips": "COP",
    # Space & Defense (SpaceX is private — not tradeable)
    "Rocket Lab": "RKLB", "Intuitive Machines": "LUNR", "AST SpaceMobile": "ASTS",
    "Virgin Galactic": "SPCE", "Boeing": "BA", "Lockheed Martin": "LMT",
    "Northrop Grumman": "NOC", "Raytheon": "RTX",
    # EV & Future Mobility
    "Rivian": "RIVN", "Lucid": "LCID", "NIO": "NIO", "Li Auto": "LI",
    "Joby Aviation": "JOBY", "Archer Aviation": "ACHR",
    # Crypto miners (public)
    "Marathon Digital": "MARA", "Riot Platforms": "RIOT",
}

POPULAR_ETFS = {
    # Broad Market
    "S&P 500 (SPY)": "SPY", "S&P 500 (VOO)": "VOO", "Total Market (VTI)": "VTI",
    "Nasdaq 100 (QQQ)": "QQQ", "Dow Jones (DIA)": "DIA", "Russell 2000 (IWM)": "IWM",
    # Tech & Themes
    "Tech Sector (XLK)": "XLK", "ARK Innovation (ARKK)": "ARKK",
    "Semiconductors (SOXX)": "SOXX", "Cybersecurity (HACK)": "HACK",
    "AI & Robotics (BOTZ)": "BOTZ", "Clean Energy (ICLN)": "ICLN",
    "Cloud Computing (SKYY)": "SKYY",
    # Sectors
    "Healthcare (XLV)": "XLV", "Finance (XLF)": "XLF", "Energy (XLE)": "XLE",
    "Real Estate (VNQ)": "VNQ", "Consumer (XLY)": "XLY", "Utilities (XLU)": "XLU",
    "Industrials (XLI)": "XLI",
    # Commodities
    "Gold (GLD)": "GLD", "Silver (SLV)": "SLV", "Oil (USO)": "USO",
    # Bonds
    "Total Bond (AGG)": "AGG", "Long Treasury (TLT)": "TLT", "TIPS (TIP)": "TIP",
    # International
    "Europe (VGK)": "VGK", "Emerging Markets (EEM)": "EEM",
    "China (KWEB)": "KWEB", "India (INDA)": "INDA",
    # Crypto ETFs
    "Bitcoin ETF (IBIT)": "IBIT", "Ethereum ETF (ETHA)": "ETHA",
    # Leveraged (high risk)
    "3x Nasdaq Bull (TQQQ)": "TQQQ", "3x S&P Bull (UPRO)": "UPRO",
    "3x Nasdaq Bear (SQQQ)": "SQQQ",
}

POPULAR_CRYPTOS = {
    # Top
    "Bitcoin": "BTC-USD", "Ethereum": "ETH-USD", "BNB": "BNB-USD",
    "Solana": "SOL-USD", "XRP": "XRP-USD",
    # Mid cap
    "Cardano": "ADA-USD", "Avalanche": "AVAX-USD", "Dogecoin": "DOGE-USD",
    "Chainlink": "LINK-USD", "Polkadot": "DOT-USD", "Litecoin": "LTC-USD",
    "Tron": "TRX-USD", "SHIB": "SHIB-USD",
    # DeFi
    "Uniswap": "UNI-USD", "Aave": "AAVE-USD", "Maker": "MKR-USD",
    # Layer 2 & Alt L1
    "Arbitrum": "ARB-USD", "Optimism": "OP-USD", "Sui": "SUI-USD",
    "Aptos": "APT-USD", "Near": "NEAR-USD", "Cosmos": "ATOM-USD",
    "Stellar": "XLM-USD", "Algorand": "ALGO-USD",
    # Meme
    "Pepe": "PEPE-USD", "Bonk": "BONK-USD", "Floki": "FLOKI-USD",
}


def get_asset_data(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        if df.empty:
            return pd.DataFrame()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.index = pd.to_datetime(df.index)
        df = df.dropna()
        return df
    except Exception:
        return pd.DataFrame()


def get_asset_info(ticker: str) -> dict:
    try:
        t = yf.Ticker(ticker)
        info = t.info
        return {
            "name": info.get("longName") or info.get("shortName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
            "avg_volume": info.get("averageVolume"),
            "description": info.get("longBusinessSummary", ""),
        }
    except Exception:
        return {}


def get_multiple_quotes(tickers: list) -> pd.DataFrame:
    rows = []
    for t in tickers:
        try:
            data = yf.download(t, period="2d", interval="1d", progress=False, auto_adjust=True)
            if len(data) >= 2:
                prev = float(data["Close"].iloc[-2])
                curr = float(data["Close"].iloc[-1])
                change_pct = ((curr - prev) / prev) * 100
                rows.append({
                    "Ticker": t,
                    "Price": curr,
                    "Change %": change_pct,
                    "Prev Close": prev,
                })
        except Exception:
            continue
    return pd.DataFrame(rows)


def get_crypto_fear_greed() -> dict:
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=5)
        data = r.json()["data"][0]
        return {"value": int(data["value"]), "classification": data["value_classification"]}
    except Exception:
        return {"value": 50, "classification": "Neutral"}


_POS_WORDS = {"bullish","surge","gain","gains","rise","beat","beats","strong","growth","record",
              "rally","upgrade","profit","high","soar","jump","boost","positive","outperform","buy"}
_NEG_WORDS = {"bearish","fall","drop","miss","misses","weak","loss","losses","decline","crash",
              "downgrade","risk","warn","warning","cut","cuts","layoff","lawsuit","negative","sell","underperform"}


def get_ticker_news(ticker: str, limit: int = 12) -> list:
    try:
        t = yf.Ticker(ticker)
        raw = t.news or []
        results = []
        for item in raw[:limit]:
            # yfinance >= 0.2.50 wraps in 'content'
            content = item.get("content", {})
            title   = content.get("title", "") or item.get("title", "")
            summary = content.get("summary", "") or item.get("summary", "")
            link    = (content.get("canonicalUrl", {}) or {}).get("url", "") or item.get("link", "")
            pub     = content.get("pubDate", "") or str(item.get("providerPublishTime", ""))
            source  = (content.get("provider", {}) or {}).get("displayName", "") or item.get("publisher", "")
            if not title:
                continue
            text  = (title + " " + summary).lower()
            score = sum(1 for w in _POS_WORDS if w in text) - sum(1 for w in _NEG_WORDS if w in text)
            results.append({
                "title":     title,
                "summary":   summary[:240] if summary else "",
                "link":      link,
                "pub_date":  pub[:10] if pub else "",
                "source":    source,
                "sentiment": "positive" if score > 0 else "negative" if score < 0 else "neutral",
                "score":     score,
            })
        return results
    except Exception:
        return []


def get_earnings_date(ticker: str) -> str:
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if ed:
                return str(ed[0] if isinstance(ed, list) else ed)[:10]
        elif cal is not None and hasattr(cal, "empty") and not cal.empty:
            return str(cal.iloc[0, 0])[:10]
        return "N/A"
    except Exception:
        return "N/A"


def get_sector_performance() -> list:
    sectors = {
        "XLK": "Tech", "XLF": "Finance", "XLV": "Health",
        "XLE": "Energy", "XLY": "Cons Disc", "XLU": "Utilities",
        "XLI": "Industrials", "XLB": "Materials", "VNQ": "Real Estate",
        "XLC": "Comm Svcs", "XLP": "Staples",
    }
    quotes = get_multiple_quotes(list(sectors.keys()))
    results = []
    if not quotes.empty:
        for _, row in quotes.iterrows():
            results.append({
                "name":   sectors.get(row["Ticker"], row["Ticker"]),
                "ticker": row["Ticker"],
                "change": row["Change %"],
                "price":  row["Price"],
            })
    return sorted(results, key=lambda x: x["change"], reverse=True)
