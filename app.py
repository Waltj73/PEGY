import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(
    page_title="PEGY Dual Engine & Speculative Radar",
    page_icon="🏛️",
    layout="wide",
)

# =====================================================================
# UNIVERSES
# =====================================================================
CORE_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO", "TSM",
    "FORM", "ONTO", "COHU", "PLTR", "URI", "COST", "V", "MA",
    "UNH", "LLY", "JPM", "CAT", "DE", "ETN", "PANW", "CRWD",
]

SPECULATIVE_WATCHLIST = [
    "FRVO", "BLZE", "RCAT", "BLDP", "IREN", "SOUN", "BBAI",
    "RKLB", "LUNR", "ASTS", "IONQ", "RGTI", "QBTS", "SMR", "OKLO", "ACHR", "JOBY",
]

# =====================================================================
# DATA & CALCULATION HELPERS
# =====================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def get_spy_60d_return() -> float:
    try:
        spy = yf.Ticker("SPY").history(period="6mo")
        if spy.empty or len(spy) < 61:
            return 0.0
        return float(((spy["Close"].iloc[-1] / spy["Close"].iloc[-61]) - 1.0) * 100.0)
    except Exception:
        return 0.0


def safe_float(val, default=np.nan):
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        return float(val)
    except Exception:
        return default


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ticker_metrics(ticker: str, spy_60d: float) -> dict:
    """Fetches price history & fundamentals safely for a single ticker."""
    ticker = ticker.strip().upper()
    row = {
        "Ticker": ticker,
        "Price": np.nan,
        "Avg Vol (M)": 0.0,
        "Rel Vol": 0.0,
        "ATR %": np.nan,
        "52W High": np.nan,
        "52W Low": np.nan,
        "% Off 52W High": np.nan,
        "% Off 52W Low": np.nan,
        "EMA 21": np.nan,
        "SMA 50": np.nan,
        "SMA 200": np.nan,
        "Above 21 EMA": False,
        "Above 50 SMA": False,
        "Squeeze": False,
        "trend_aligned": False,
        "RS vs SPY 60D (%)": 0.0,
        "P/E": np.nan,
        "Div Yield (%)": 0.0,
        "EPS Velocity (%)": np.nan,
        "Lynch PEGY": np.nan,
        "FCF Yield (%)": np.nan,
        "Market Cap ($B)": np.nan,
        "Equity Grade": "⚪ WATCHLIST",
        "Setup": "Basing / Watch",
        "Sector": "N/A",
    }

    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period="1y")
        if hist.empty or len(hist) < 25:
            return row

        close = hist["Close"]
        last_close = float(close.iloc[-1])
        row["Price"] = round(last_close, 2)

        # Volume
        avg_vol_20 = float(hist["Volume"].tail(20).mean())
        row["Avg Vol (M)"] = round(avg_vol_20 / 1_000_000.0, 2)
        row["Rel Vol"] = round(float(hist["Volume"].iloc[-1]) / avg_vol_20, 2) if avg_vol_20 > 0 else 0.0

        # 52W Range
        h52 = float(hist["High"].max())
        l52 = float(hist["Low"].min())
        row["52W High"] = round(h52, 2)
        row["52W Low"] = round(l52, 2)
        row["% Off 52W High"] = round(((h52 - last_close) / h52) * 100.0, 1) if h52 > 0 else np.nan
        row["% Off 52W Low"] = round(((last_close - l52) / l52) * 100.0, 1) if l52 > 0 else np.nan

        # Moving Averages
        ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
        sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else np.nan
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else np.nan
        row["EMA 21"] = round(ema21, 2)
        row["SMA 50"] = round(sma50, 2) if not np.isnan(sma50) else np.nan
        row["SMA 200"] = round(sma200, 2) if not np.isnan(sma200) else np.nan

        above_21 = last_close > ema21
        above_50 = (not np.isnan(sma50)) and (last_close > sma50)
        sma50_rising = (
            len(close) >= 60
            and float(close.rolling(50).mean().iloc[-1]) > float(close.rolling(50).mean().iloc[-10])
        )
        above_200 = (not np.isnan(sma200)) and (last_close > sma200)
        row["Above 21 EMA"] = above_21
        row["Above 50 SMA"] = above_50
        row["trend_aligned"] = bool(above_50 and above_200 and sma50_rising)

        # RS vs SPY (60D)
        if len(close) >= 61:
            stock_60d = ((last_close / float(close.iloc[-61])) - 1.0) * 100.0
            row["RS vs SPY 60D (%)"] = round(stock_60d - spy_60d, 2)

        # ATR % (14)
        tr = np.maximum(
            hist["High"] - hist["Low"],
            np.maximum(
                (hist["High"] - close.shift(1)).abs(),
                (hist["Low"] - close.shift(1)).abs(),
            ),
        )
        atr14 = float(tr.rolling(14).mean().iloc[-1])
        row["ATR %"] = round((atr14 / last_close) * 100.0, 2) if last_close > 0 else np.nan

        # Bollinger Band Squeeze (20D)
        if len(close) >= 60:
            sma20 = close.rolling(20).mean()
            std20 = close.rolling(20).std()
            bb_w = ((sma20 + 2 * std20) - (sma20 - 2 * std20)) / sma20
            row["Squeeze"] = bool(bb_w.iloc[-1] <= bb_w.tail(60).quantile(0.25))

        # Setup classification (for OTM & Speculative tabs)
        if above_21 and above_50 and row["Rel Vol"] >= 1.2:
            row["Setup"] = "Stage 2 Momentum"
        elif above_21 and not np.isnan(row["% Off 52W High"]) and row["% Off 52W High"] >= 45:
            row["Setup"] = "21 EMA Reversal"
        elif row["Squeeze"]:
            row["Setup"] = "Volatility Coil"
        else:
            row["Setup"] = "Basing / Watch"

        # Fundamentals (safe info lookup)
        info = tk.info or {}
        row["Sector"] = info.get("sector", "N/A")
        mcap = safe_float(info.get("marketCap"))
        if not np.isnan(mcap):
            row["Market Cap ($B)"] = round(mcap / 1e9, 2)

        pe = safe_float(info.get("forwardPE"))
        if np.isnan(pe) or pe <= 0:
            pe = safe_float(info.get("trailingPE"))
        row["P/E"] = round(pe, 2) if (not np.isnan(pe) and pe > 0) else np.nan

        div_yield = safe_float(info.get("dividendYield"), 0.0)
        # yfinance sometimes returns dividendYield as decimal (0.025) or percentage (2.5)
        if div_yield and div_yield > 0 and div_yield < 0.25:
            div_yield_pct = div_yield * 100.0
        else:
            div_yield_pct = div_yield if div_yield >= 0 else 0.0
        row["Div Yield (%)"] = round(div_yield_pct, 2)

        eg = safe_float(info.get("earningsGrowth"))
        if np.isnan(eg):
            eg = safe_float(info.get("earningsQuarterlyGrowth"))
        if np.isnan(eg):
            eg = safe_float(info.get("revenueGrowth"))
        eps_vel_pct = eg * 100.0 if not np.isnan(eg) else np.nan
        row["EPS Velocity (%)"] = round(eps_vel_pct, 2) if not np.isnan(eps_vel_pct) else np.nan

        # Lynch PEGY = P/E / (EPS Growth % + Div Yield %)
        if (not np.isnan(pe)) and pe > 0 and (not np.isnan(eps_vel_pct)):
            denom = eps_vel_pct + div_yield_pct
            if denom > 0:
                row["Lynch PEGY"] = round(pe / denom, 2)

        fcf = safe_float(info.get("freeCashflow"))
        if not np.isnan(fcf) and not np.isnan(mcap) and mcap > 0:
            row["FCF Yield (%)"] = round((fcf / mcap) * 100.0, 2)

        # Equity Grade
        pegy_val = row["Lynch PEGY"]
        if (
            not np.isnan(pegy_val)
            and 0 < pegy_val <= 1.25
            and not np.isnan(eps_vel_pct)
            and eps_vel_pct >= 10
            and row["trend_aligned"]
            and row["RS vs SPY 60D (%)"] > 0
        ):
            row["Equity Grade"] = "🟢 CORE BUY CANDIDATE"
        elif not np.isnan(pegy_val) and 0 < pegy_val <= 1.5 and row["Above 50 SMA"]:
            row["Equity Grade"] = "🟡 GARP / PULLBACK WATCH"
        else:
            row["Equity Grade"] = "⚪ WATCHLIST"

    except Exception:
        pass

    return row


def run_batch_scan(tickers: list[str]) -> tuple[pd.DataFrame, dict]:
    spy_60d = get_spy_60d_return()
    rows = []
    deep_dive_data = {}
    progress = st.progress(0, text="Scanning tickers...")
    total = max(len(tickers), 1)
    for i, t in enumerate(tickers):
        clean_t = t.strip().upper()
        if not clean_t:
            continue
        metrics = fetch_ticker_metrics(clean_t, spy_60d)
        rows.append(metrics)
        deep_dive_data[clean_t] = {
            "trend_aligned": metrics["trend_aligned"],
            "rs_vs_spy_60d": metrics["RS vs SPY 60D (%)"],
            "above_21": metrics["Above 21 EMA"],
            "above_50": metrics["Above 50 SMA"],
            "squeeze": metrics["Squeeze"],
        }
        progress.progress((i + 1) / total, text=f"Scanning {clean_t} ({i + 1}/{total})")
    progress.empty()
    df = pd.DataFrame(rows)
    return df, deep_dive_data


# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.header("Scanner Universe")
    custom_tickers = st.text_area(
        "Core / OTM Tickers (comma-separated)",
        ", ".join(CORE_WATCHLIST),
        height=110,
    )
    spec_tickers_input = st.text_area(
        "Speculative Swing Tickers (comma-separated)",
        ", ".join(SPECULATIVE_WATCHLIST),
        height=90,
    )
    if st.button("Refresh Cached Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

core_list = [t.strip().upper() for t in custom_tickers.split(",") if t.strip()]
spec_list = [t.strip().upper() for t in spec_tickers_input.split(",") if t.strip()]

# =====================================================================
# TABS
# =====================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🏛️ Core Equity Stock Picker (GARP + Trend)",
    "⚡ Monthly OTM Breakout Radar",
    "🛡️ Fundamental Pre-Flight (Go / No-Go)",
    "🔥 Speculative Swing Scanner",
])

# ---------------------------------------------------------------------
# TAB 1: CORE EQUITY STOCK PICKER
# ---------------------------------------------------------------------
with tab1:
    st.header("🏛️ Core Equity Stock Picker (GARP + Institutional Trend)")
    st.caption(
        "Common-Share Stock Selection System: Combines Peter Lynch PEGY & Free Cash Flow "
        "with Rising 50/200 SMA Uptrends and Relative Strength vs. SPY."
    )

    with st.expander("📘 The 4-Pillar Equity Selection Rules (No Expiring Options)"):
        st.markdown(
            """
            1. **Valuation (Lynch PEGY):** `P/E ÷ (EPS Growth % + Dividend Yield %) <= 1.25`
            2. **Earnings Velocity:** Positive and accelerating EPS growth (`>= 10%`)
            3. **Institutional Trend:** Price above rising **50 SMA** and **200 SMA**
            4. **Relative Strength:** 60-day return outperforming **SPY** (`RS vs SPY 60D > 0%`)
            """
        )

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 1])
    with c1:
        max_pegy_eq = st.slider("Max Lynch PEGY", 0.25, 3.0, 1.25, 0.05)
    with c2:
        min_vel_eq = st.slider("Min EPS Velocity (%)", -20, 60, 10, 5)
    with c3:
        require_uptrend = st.checkbox("Require Price > Rising 50 & 200 SMA", value=True)
    with c4:
        require_rs_pos = st.checkbox("Require Outperforming SPY (60D)", value=True)

    df_core, deep_dive_data = run_batch_scan(core_list)

    if not df_core.empty:
        eq_df = df_core.copy()
        eq_df["PEGY_num"] = pd.to_numeric(eq_df["Lynch PEGY"], errors="coerce")
        eq_df["Vel_num"] = pd.to_numeric(eq_df["EPS Velocity (%)"], errors="coerce")
        eq_df["RS_num"] = pd.to_numeric(eq_df["RS vs SPY 60D (%)"], errors="coerce")

        eq_filtered = eq_df[
            (eq_df["PEGY_num"].notna())
            & (eq_df["PEGY_num"] > 0)
            & (eq_df["PEGY_num"] <= max_pegy_eq)
            & (eq_df["Vel_num"] >= min_vel_eq)
        ]

        if require_uptrend and "Ticker" in eq_filtered.columns:
            eq_filtered = eq_filtered[
                eq_filtered["Ticker"].map(
                    lambda x: deep_dive_data.get(x, {}).get("trend_aligned", False)
                )
            ]

        if require_rs_pos and "RS_num" in eq_filtered.columns:
            eq_filtered = eq_filtered[eq_filtered["RS_num"] > 0]

        sort_cols = [c for c in ["Equity Grade", "RS vs SPY 60D (%)", "Lynch PEGY"] if c in eq_filtered.columns]
        sort_asc = [c != "RS vs SPY 60D (%)" for c in sort_cols]
        if sort_cols and not eq_filtered.empty:
            eq_filtered = eq_filtered.sort_values(by=sort_cols, ascending=sort_asc).reset_index(drop=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Passing Equity Candidates", len(eq_filtered))
        m2.metric(
            "🟢 Core Buy Candidates",
            int((eq_filtered["Equity Grade"] == "🟢 CORE BUY CANDIDATE").sum()) if not eq_filtered.empty else 0,
        )
        m3.metric(
            "Avg Lynch PEGY",
            f"{eq_filtered['PEGY_num'].mean():.2f}" if not eq_filtered.empty else "-",
        )
        m4.metric(
            "Avg 60D RS vs SPY",
            f"{eq_filtered['RS_num'].mean():+.2f}%" if not eq_filtered.empty else "-",
        )

        display_cols = [
            "Ticker", "Equity Grade", "Price", "Lynch PEGY", "P/E",
            "EPS Velocity (%)", "Div Yield (%)", "FCF Yield (%)",
            "RS vs SPY 60D (%)", "EMA 21", "SMA 50", "SMA 200", "Market Cap ($B)",
        ]
        if not eq_filtered.empty:
            st.dataframe(eq_filtered[display_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No tickers passed all strict filters right now. Showing full unfiltered universe below.")
            st.dataframe(eq_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.warning("Could not load ticker data from Yahoo Finance. Check your ticker list or try again shortly.")

# ---------------------------------------------------------------------
# TAB 2: MONTHLY OTM BREAKOUT RADAR
# ---------------------------------------------------------------------
with tab2:
    st.header("⚡ Monthly OTM Breakout Radar (21–35 DTE)")
    st.caption("Identifies volatility squeezes, 21 EMA reclaim setups, and relative-volume breakouts.")

    if not df_core.empty:
        otm_df = df_core.copy()
        otm_df["Squeeze Flag"] = otm_df["Squeeze"].map(lambda x: "🔥" if x else "-")
        otm_cols = [
            "Ticker", "Setup", "Price", "ATR %", "Rel Vol", "Avg Vol (M)",
            "RS vs SPY 60D (%)", "% Off 52W High", "Above 21 EMA", "Above 50 SMA", "Squeeze Flag",
        ]
        st.dataframe(
            otm_df[otm_cols].sort_values(by=["Rel Vol", "ATR %"], ascending=False),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("No data available.")

# ---------------------------------------------------------------------
# TAB 3: FUNDAMENTAL PRE-FLIGHT (GO / NO-GO)
# ---------------------------------------------------------------------
with tab3:
    st.header("🛡️ Fundamental Pre-Flight (Go / No-Go)")
    preflight_ticker = st.text_input("Enter any ticker to run a quick Go / No-Go check:", value="BLZE").strip().upper()
    if preflight_ticker:
        pf = fetch_ticker_metrics(preflight_ticker, get_spy_60d_return())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Price", f"${pf['Price']:.2f}" if pd.notna(pf["Price"]) else "N/A")
        c2.metric("Lynch PEGY", f"{pf['Lynch PEGY']:.2f}" if pd.notna(pf["Lynch PEGY"]) else "N/A")
        c3.metric("RS vs SPY (60D)", f"{pf['RS vs SPY 60D (%)']:+.2f}%")
        c4.metric("Grade", pf["Equity Grade"])

        st.markdown(
            f"""
            * **Setup:** {pf['Setup']} | **Sector:** {pf['Sector']} | **Market Cap:** ${pf['Market Cap ($B)']}B
            * **Moving Averages:** 21 EMA `${pf['EMA 21']}` | 50 SMA `${pf['SMA 50']}` | 200 SMA `${pf['SMA 200']}`
            * **52-Week Range:** `${pf['52W Low']}` – `${pf['52W High']}` (`{pf['% Off 52W High']}%` off high, `+{pf['% Off 52W Low']}%` off low)
            * **Liquidity & Juice:** `{pf['Avg Vol (M)']}M` avg vol | `{pf['Rel Vol']}x` rel vol | `{pf['ATR %']}%` ATR
            """
        )

# ---------------------------------------------------------------------
# TAB 4: SPECULATIVE SWING SCANNER
# ---------------------------------------------------------------------
with tab4:
    st.header("🔥 Speculative Common Stock Breakout & Reversal Scanner")
    st.caption("Hunts liquid, high-beta common stocks recovering off deep drawdowns (e.g., FRVO, BLZE, RCAT, BLDP).")

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        min_price = st.number_input("Min Price ($)", value=1.0, step=0.5)
    with sc2:
        max_price = st.number_input("Max Price ($)", value=40.0, step=5.0)
    with sc3:
        min_avg_vol = st.number_input("Min Avg Vol (M)", value=0.5, step=0.25)
    with sc4:
        min_drawdown = st.slider("Min % Off 52W High", 0, 90, 35)

    df_spec, _ = run_batch_scan(spec_list)
    if not df_spec.empty:
        sp = df_spec.copy()
        sp = sp[
            (sp["Price"].notna())
            & (sp["Price"] >= min_price)
            & (sp["Price"] <= max_price)
            & (sp["Avg Vol (M)"] >= min_avg_vol)
            & (sp["% Off 52W High"].fillna(0) >= min_drawdown)
        ]
        sp["Squeeze Flag"] = sp["Squeeze"].map(lambda x: "🔥" if x else "-")
        sp_cols = [
            "Ticker", "Setup", "Price", "ATR %", "Rel Vol", "Avg Vol (M)",
            "% Off 52W High", "% Off 52W Low", "RS vs SPY 60D (%)",
            "Above 21 EMA", "Above 50 SMA", "Squeeze Flag",
        ]
        if not sp.empty:
            st.dataframe(
                sp[sp_cols].sort_values(by=["Rel Vol", "ATR %"], ascending=False),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("No speculative tickers matched your current filters. Try lowering Min Avg Vol or Min % Off 52W High.")
