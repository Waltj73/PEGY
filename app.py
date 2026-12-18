import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import math
from datetime import datetime

st.set_page_config(
    page_title="PEGY Dual Engine & Traffic Light Radar",
    page_icon="🚦",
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
# SWING TARGET PRO V4.3 + STOCHASTIC PULLBACK ENGINES
# =====================================================================
def finite_upper_hit_probability(
    lower_barrier: float,
    upper_barrier: float,
    drift: float,
    volatility: float,
    time_years: float,
) -> float:
    """Exact Python port of ThinkScript FiniteUpperHitProbability (n=1..60)."""
    pi = math.pi
    width = upper_barrier - lower_barrier
    start_distance = -lower_barrier
    variance = volatility ** 2

    if not (width > 0 and start_distance > 0 and start_distance < width and variance > 0 and time_years > 0):
        return np.nan

    diffusion_rate = variance * (pi ** 2) / (2.0 * (width ** 2))
    drift_rate = (drift ** 2) / (2.0 * variance)

    series_sum = 0.0
    for n in range(1, 61):
        sign = -1.0 if (n % 2 == 0) else 1.0
        lam = diffusion_rate * (n * n) + drift_rate
        series_sum += (
            sign
            * n
            * math.sin(n * pi * start_distance / width)
            * (1.0 - math.exp(-lam * time_years))
            / lam
        )

    raw_prob = (variance * pi / (width ** 2)) * math.exp(drift * upper_barrier / variance) * series_sum
    return float(min(1.0, max(0.0, raw_prob)))


@st.cache_data(ttl=900, show_spinner=False)
def run_traffic_light_check(
    ticker: str,
    projection_days: int = 30,
    atr_stop_mult: float = 1.50,
    min_prob: float = 0.40,
    min_rr: float = 1.50,
    min_trend_score: int = 2,
    min_prob_edge: float = 0.05,
    bull_pull_low: float = 40.0,
    bull_pull_high: float = 55.0,
    k_len: int = 14,
    d_len: int = 3,
    slowing: int = 3,
    planned_entry: float = 0.0,
) -> dict:
    """Runs both the 14,3,3 Bull Pullback Stochastic and Swing Target Pro V4.3."""
    ticker = ticker.strip().upper()
    try:
        tk = yf.Ticker(ticker)
        df = tk.history(period="1y")
        if df.empty or len(df) < 65:
            return {"error": f"Not enough price history for {ticker}."}

        close = df["Close"].astype(float)
        high = df["High"].astype(float)
        low = df["Low"].astype(float)

        # ---- 1. STOCHASTIC FULL (14, 3, 3 Slowed EMA Engine) ----
        lowest_low = low.rolling(k_len).min()
        highest_high = high.rolling(k_len).max()
        denom = (highest_high - lowest_low).replace(0, np.nan)
        raw_k = ((close - lowest_low) / denom * 100.0).fillna(0.0)

        full_k = raw_k.ewm(span=slowing, adjust=False).mean()
        full_d = full_k.ewm(span=d_len, adjust=False).mean()

        k_now, k_prev = float(full_k.iloc[-1]), float(full_k.iloc[-2])
        d_now, d_prev = float(full_d.iloc[-1]), float(full_d.iloc[-2])

        crossed_up = (k_prev <= d_prev) and (k_now > d_now)
        in_bull_zone = bull_pull_low <= k_now <= bull_pull_high
        bull_trigger = bool(crossed_up and in_bull_zone)

        # Check if it fired within the last 3 bars (helpful for EOD swing scanning)
        recent_trigger = False
        for i in range(-1, -4, -1):
            ck = float(full_k.iloc[i])
            pk = float(full_k.iloc[i - 1])
            cd = float(full_d.iloc[i])
            pd_ = float(full_d.iloc[i - 1])
            if (pk <= pd_) and (ck > cd) and (bull_pull_low <= ck <= bull_pull_high):
                recent_trigger = True
                break

        if bull_trigger:
            stoch_status = "TRIGGERED TODAY (Cross Up in 40–55 Zone)"
        elif recent_trigger and k_now > d_now:
            stoch_status = "RECENT TRIGGER (Last 3 Bars, Bullish)"
        elif in_bull_zone and k_now > d_now:
            stoch_status = "IN BULL ZONE & RISING (K > D)"
        elif in_bull_zone:
            stoch_status = "WATCHING IN 40–55 ZONE (Wait for K > D)"
        elif k_now >= 80:
            stoch_status = "OVERBOUGHT (≥80)"
        elif k_now <= 20:
            stoch_status = "OVERSOLD (≤20)"
        else:
            stoch_status = "OUTSIDE PULLBACK ZONE"

        # ---- 2. VOLATILITY ENGINE (HV20 / HV60, matches ThinkScript fallback) ----
        log_ret = np.log(close / close.shift(1))
        hv20 = float(log_ret.rolling(20).std().iloc[-1] * math.sqrt(252))
        hv60 = float(log_ret.rolling(60).std().iloc[-1] * math.sqrt(252))
        effective_vol = (0.50 * hv20 + 0.30 * hv60) / 0.80

        # ---- 3. TREND / DRIFT ENGINE ----
        ema_fast = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        ema_slow = float(close.ewm(span=50, adjust=False).mean().iloc[-1])

        log_c = np.log(close.tail(20).values)
        x = np.arange(len(log_c))
        slope_daily = float(np.polyfit(x, log_c, 1)[0])
        reg_slope = slope_daily * 252.0

        if ema_fast > ema_slow and reg_slope > 0:
            trend_mult = 1.0
        elif ema_fast < ema_slow and reg_slope < 0:
            trend_mult = 1.0
        else:
            trend_mult = 0.25

        trend_candidate = reg_slope * 0.15 * trend_mult
        drift_limit = min(0.10, effective_vol * 0.15)
        est_drift = max(-drift_limit, min(drift_limit, trend_candidate))

        # ---- 4. PROJECTION & ATR ----
        T = projection_days / 252.0
        sigma_t = effective_vol * math.sqrt(T)
        drift_t = est_drift * T

        anchor_price = float(close.iloc[-1])
        tr = np.maximum(
            high - low,
            np.maximum((high - close.shift(1)).abs(), (low - close.shift(1)).abs()),
        )
        active_atr = float(tr.rolling(14).mean().iloc[-1])

        up80 = anchor_price * math.exp(drift_t + 0.253347 * sigma_t)
        up50 = anchor_price * math.exp(drift_t + 0.674490 * sigma_t)
        up20 = anchor_price * math.exp(drift_t + 1.281552 * sigma_t)
        dn80 = anchor_price * math.exp(drift_t - 0.253347 * sigma_t)
        dn50 = anchor_price * math.exp(drift_t - 0.674490 * sigma_t)
        dn20 = anchor_price * math.exp(drift_t - 1.281552 * sigma_t)

        # ---- 5. LONG / SHORT BARRIER PROBABILITIES ----
        entry = planned_entry if planned_entry > 0 else anchor_price

        long_target = up50
        long_stop = entry - active_atr * atr_stop_mult
        long_reward = long_target - entry
        long_risk = entry - long_stop
        long_rr = (long_reward / long_risk) if long_risk > 0 else np.nan
        long_trend_score = int(anchor_price > ema_fast) + int(ema_fast > ema_slow) + int(reg_slope > 0)
        long_prob = (
            finite_upper_hit_probability(
                math.log(long_stop / entry),
                math.log(long_target / entry),
                est_drift,
                effective_vol,
                T,
            )
            if (entry > 0 and long_target > entry and long_stop > 0 and long_stop < entry)
            else np.nan
        )
        long_ev = (long_prob * long_reward - (1.0 - long_prob) * long_risk) if not np.isnan(long_prob) else np.nan

        short_target = dn50
        short_stop = entry + active_atr * atr_stop_mult
        short_reward = entry - short_target
        short_risk = short_stop - entry
        short_rr = (short_reward / short_risk) if short_risk > 0 else np.nan
        short_trend_score = int(anchor_price < ema_fast) + int(ema_fast < ema_slow) + int(reg_slope < 0)
        short_prob = (
            finite_upper_hit_probability(
                math.log(entry / short_stop),
                math.log(entry / short_target),
                -est_drift,
                effective_vol,
                T,
            )
            if (entry > 0 and short_target > 0 and short_target < entry and short_stop > entry)
            else np.nan
        )
        short_ev = (short_prob * short_reward - (1.0 - short_prob) * short_risk) if not np.isnan(short_prob) else np.nan

        long_qual = (
            not np.isnan(long_prob)
            and long_prob >= min_prob
            and not np.isnan(long_rr)
            and long_rr >= min_rr
            and long_trend_score >= min_trend_score
        )
        short_qual = (
            not np.isnan(short_prob)
            and short_prob >= min_prob
            and not np.isnan(short_rr)
            and short_rr >= min_rr
            and short_trend_score >= min_trend_score
        )

        prob_edge = (long_prob - short_prob) if (not np.isnan(long_prob) and not np.isnan(short_prob)) else 0.0
        if long_qual and not short_qual:
            decision = 1
        elif short_qual and not long_qual:
            decision = -1
        elif long_qual and short_qual and prob_edge >= min_prob_edge:
            decision = 1
        elif long_qual and short_qual and prob_edge <= -min_prob_edge:
            decision = -1
        else:
            decision = 0

        # ---- 6. TRAFFIC LIGHT ALIGNMENT ----
        stoch_bullish_ok = bull_trigger or (recent_trigger and k_now > d_now) or (in_bull_zone and k_now > d_now)
        if decision == 1 and stoch_bullish_ok:
            light = "GREEN"
            headline = "🟢 GREEN LIGHT — Full Alignment (Long Probability + Bull Pullback)"
        elif decision == -1:
            light = "RED"
            headline = "🔴 RED LIGHT — Short Favored / Avoid Long Entry"
        elif decision == 1 or stoch_bullish_ok:
            light = "YELLOW"
            headline = "🟡 YELLOW LIGHT — Partial Alignment (One Script Ready, Wait for Other)"
        else:
            light = "RED"
            headline = "🔴 RED LIGHT — No Alignment (Neutral Probabilities & Outside Bull Pullback)"

        return {
            "ticker": ticker,
            "light": light,
            "headline": headline,
            "decision": decision,
            "price": anchor_price,
            "entry": entry,
            "vol": effective_vol,
            "drift": est_drift,
            "atr": active_atr,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "k_now": k_now,
            "d_now": d_now,
            "bull_trigger": bull_trigger,
            "recent_trigger": recent_trigger,
            "in_bull_zone": in_bull_zone,
            "stoch_status": stoch_status,
            "up80": up80, "up50": up50, "up20": up20,
            "dn80": dn80, "dn50": dn50, "dn20": dn20,
            "long_stop": long_stop, "long_rr": long_rr, "long_prob": long_prob,
            "long_ev": long_ev, "long_trend_score": long_trend_score, "long_qual": long_qual,
            "short_stop": short_stop, "short_rr": short_rr, "short_prob": short_prob,
            "short_ev": short_ev, "short_trend_score": short_trend_score, "short_qual": short_qual,
        }
    except Exception as e:
        return {"error": str(e)}


# =====================================================================
# ORIGINAL SCANNER HELPERS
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
    ticker = ticker.strip().upper()
    row = {
        "Ticker": ticker, "Price": np.nan, "Avg Vol (M)": 0.0, "Rel Vol": 0.0,
        "ATR %": np.nan, "52W High": np.nan, "52W Low": np.nan,
        "% Off 52W High": np.nan, "% Off 52W Low": np.nan,
        "EMA 21": np.nan, "SMA 50": np.nan, "SMA 200": np.nan,
        "Above 21 EMA": False, "Above 50 SMA": False, "Squeeze": False,
        "trend_aligned": False, "RS vs SPY 60D (%)": 0.0,
        "P/E": np.nan, "Div Yield (%)": 0.0, "EPS Velocity (%)": np.nan,
        "Lynch PEGY": np.nan, "FCF Yield (%)": np.nan, "Market Cap ($B)": np.nan,
        "Equity Grade": "⚪ WATCHLIST", "Setup": "Basing / Watch", "Sector": "N/A",
    }
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period="1y")
        if hist.empty or len(hist) < 25:
            return row

        close = hist["Close"]
        last_close = float(close.iloc[-1])
        row["Price"] = round(last_close, 2)

        avg_vol_20 = float(hist["Volume"].tail(20).mean())
        row["Avg Vol (M)"] = round(avg_vol_20 / 1_000_000.0, 2)
        row["Rel Vol"] = round(float(hist["Volume"].iloc[-1]) / avg_vol_20, 2) if avg_vol_20 > 0 else 0.0

        h52, l52 = float(hist["High"].max()), float(hist["Low"].min())
        row["52W High"], row["52W Low"] = round(h52, 2), round(l52, 2)
        row["% Off 52W High"] = round(((h52 - last_close) / h52) * 100.0, 1) if h52 > 0 else np.nan
        row["% Off 52W Low"] = round(((last_close - l52) / l52) * 100.0, 1) if l52 > 0 else np.nan

        ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
        sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else np.nan
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else np.nan
        row["EMA 21"] = round(ema21, 2)
        row["SMA 50"] = round(sma50, 2) if not np.isnan(sma50) else np.nan
        row["SMA 200"] = round(sma200, 2) if not np.isnan(sma200) else np.nan

        above_21 = last_close > ema21
        above_50 = (not np.isnan(sma50)) and (last_close > sma50)
        sma50_rising = len(close) >= 60 and float(close.rolling(50).mean().iloc[-1]) > float(close.rolling(50).mean().iloc[-10])
        above_200 = (not np.isnan(sma200)) and (last_close > sma200)
        row["Above 21 EMA"], row["Above 50 SMA"] = above_21, above_50
        row["trend_aligned"] = bool(above_50 and above_200 and sma50_rising)

        if len(close) >= 61:
            row["RS vs SPY 60D (%)"] = round(((last_close / float(close.iloc[-61])) - 1.0) * 100.0 - spy_60d, 2)

        tr = np.maximum(hist["High"] - hist["Low"], np.maximum((hist["High"] - close.shift(1)).abs(), (hist["Low"] - close.shift(1)).abs()))
        row["ATR %"] = round((float(tr.rolling(14).mean().iloc[-1]) / last_close) * 100.0, 2) if last_close > 0 else np.nan

        if len(close) >= 60:
            sma20, std20 = close.rolling(20).mean(), close.rolling(20).std()
            bb_w = ((sma20 + 2 * std20) - (sma20 - 2 * std20)) / sma20
            row["Squeeze"] = bool(bb_w.iloc[-1] <= bb_w.tail(60).quantile(0.25))

        if above_21 and above_50 and row["Rel Vol"] >= 1.2:
            row["Setup"] = "Stage 2 Momentum"
        elif above_21 and not np.isnan(row["% Off 52W High"]) and row["% Off 52W High"] >= 45:
            row["Setup"] = "21 EMA Reversal"
        elif row["Squeeze"]:
            row["Setup"] = "Volatility Coil"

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
        div_yield_pct = div_yield * 100.0 if (0 < div_yield < 0.25) else (div_yield if div_yield >= 0 else 0.0)
        row["Div Yield (%)"] = round(div_yield_pct, 2)

        eg = safe_float(info.get("earningsGrowth"))
        if np.isnan(eg):
            eg = safe_float(info.get("earningsQuarterlyGrowth"))
        if np.isnan(eg):
            eg = safe_float(info.get("revenueGrowth"))
        eps_vel_pct = eg * 100.0 if not np.isnan(eg) else np.nan
        row["EPS Velocity (%)"] = round(eps_vel_pct, 2) if not np.isnan(eps_vel_pct) else np.nan

        if (not np.isnan(pe)) and pe > 0 and (not np.isnan(eps_vel_pct)) and (eps_vel_pct + div_yield_pct) > 0:
            row["Lynch PEGY"] = round(pe / (eps_vel_pct + div_yield_pct), 2)

        fcf = safe_float(info.get("freeCashflow"))
        if not np.isnan(fcf) and not np.isnan(mcap) and mcap > 0:
            row["FCF Yield (%)"] = round((fcf / mcap) * 100.0, 2)

        pegy_val = row["Lynch PEGY"]
        if (not np.isnan(pegy_val)) and 0 < pegy_val <= 1.25 and (not np.isnan(eps_vel_pct)) and eps_vel_pct >= 10 and row["trend_aligned"] and row["RS vs SPY 60D (%)"] > 0:
            row["Equity Grade"] = "🟢 CORE BUY CANDIDATE"
        elif (not np.isnan(pegy_val)) and 0 < pegy_val <= 1.5 and row["Above 50 SMA"]:
            row["Equity Grade"] = "🟡 GARP / PULLBACK WATCH"
    except Exception:
        pass
    return row


def run_batch_scan(tickers: list[str]) -> tuple[pd.DataFrame, dict]:
    spy_60d = get_spy_60d_return()
    rows, deep_dive = [], {}
    prog = st.progress(0, text="Scanning tickers...")
    total = max(len(tickers), 1)
    for i, t in enumerate(tickers):
        ct = t.strip().upper()
        if not ct:
            continue
        m = fetch_ticker_metrics(ct, spy_60d)
        rows.append(m)
        deep_dive[ct] = {"trend_aligned": m["trend_aligned"], "rs_vs_spy_60d": m["RS vs SPY 60D (%)"]}
        prog.progress((i + 1) / total, text=f"Scanning {ct} ({i + 1}/{total})")
    prog.empty()
    return pd.DataFrame(rows), deep_dive


# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.header("Scanner Universe")
    custom_tickers = st.text_area("Core / OTM Tickers", ", ".join(CORE_WATCHLIST), height=100)
    spec_tickers_input = st.text_area("Speculative Swing Tickers", ", ".join(SPECULATIVE_WATCHLIST), height=90)
    if st.button("Refresh Cached Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

core_list = [t.strip().upper() for t in custom_tickers.split(",") if t.strip()]
spec_list = [t.strip().upper() for t in spec_tickers_input.split(",") if t.strip()]

# =====================================================================
# TABS
# =====================================================================
tab_tl, tab1, tab2, tab3, tab4 = st.tabs([
    "🚦 Traffic Light Check",
    "🏛️ Core Equity Stock Picker",
    "⚡ Monthly OTM Breakout Radar",
    "🛡️ Fundamental Pre-Flight",
    "🔥 Speculative Swing Scanner",
])

# ---------------------------------------------------------------------
# TAB 0: TRAFFIC LIGHT ALIGNMENT CHECK
# ---------------------------------------------------------------------
with tab_tl:
    st.header("🚦 Single-Ticker Traffic Light Alignment Check")
    st.caption("Checks your **14, 3, 3 Full Stochastic Bull Pullback (40–55)** and **Swing Target Pro V4.3 (Finite-Horizon Probabilities)**.")

    tc1, tc2, tc3 = st.columns([1.5, 1, 1])
    with tc1:
        tl_ticker = st.text_input("Enter Ticker Symbol:", value="BLZE").strip().upper()
    with tc2:
        proj_days = st.selectbox("Projection Horizon (Trading Days)", [15, 21, 30, 45, 60], index=2)
    with tc3:
        planned_entry = st.number_input("Planned Entry (0 = Last Close)", value=0.0, step=0.5)

    if tl_ticker:
        res = run_traffic_light_check(
            tl_ticker,
            projection_days=proj_days,
            planned_entry=planned_entry,
        )
        if "error" in res:
            st.error(res["error"])
        else:
            if res["light"] == "GREEN":
                st.success(f"### {res['headline']}")
            elif res["light"] == "YELLOW":
                st.warning(f"### {res['headline']}")
            else:
                st.error(f"### {res['headline']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Last Price", f"${res['price']:.2f}")
            m2.metric("Effective Vol (HV20/60)", f"{res['vol']*100:.1f}%")
            m3.metric("Estimated Drift", f"{res['drift']*100:+.1f}%")
            m4.metric("14D ATR", f"${res['atr']:.2f}")

            st.divider()
            col_s, col_p = st.columns(2)

            with col_s:
                st.subheader("1️⃣ Bull Pullback Stochastic (14, 3, 3)")
                st.markdown(f"**Status:** `{res['stoch_status']}`")
                sc1, sc2 = st.columns(2)
                sc1.metric("FullK", f"{res['k_now']:.1f}")
                sc2.metric("FullD", f"{res['d_now']:.1f}")
                st.caption(f"Bull Pullback Zone: **40 – 55** | 20 EMA: **${res['ema_fast']:.2f}** | 50 EMA: **${res['ema_slow']:.2f}**")

            with col_p:
                st.subheader(f"2️⃣ Swing Target Pro V4.3 ({proj_days}D)")
                dec_txt = "LONG FAVORED" if res["decision"] == 1 else ("SHORT FAVORED" if res["decision"] == -1 else "NEUTRAL")
                st.markdown(f"**Decision:** `{dec_txt}`")
                pc1, pc2 = st.columns(2)
                pc1.metric("Long Prob / R:R", f"{res['long_prob']*100:.1f}% / {res['long_rr']:.2f}x" if not np.isnan(res["long_prob"]) else "N/A")
                pc2.metric("Short Prob / R:R", f"{res['short_prob']*100:.1f}% / {res['short_rr']:.2f}x" if not np.isnan(res["short_prob"]) else "N/A")
                st.caption(
                    f"Long Trend: **{res['long_trend_score']}/3** (EV **${res['long_ev']:.2f}**) | "
                    f"Short Trend: **{res['short_trend_score']}/3** (EV **${res['short_ev']:.2f}**)"
                )

            st.divider()
            st.subheader("Target & Stop Levels")
            lv1, lv2, lv3, lv4 = st.columns(4)
            lv1.metric("80% / 50% UP", f"${res['up80']:.2f} / ${res['up50']:.2f}")
            lv2.metric("Long Stop (1.5 ATR)", f"${res['long_stop']:.2f}")
            lv3.metric("80% / 50% DN", f"${res['dn80']:.2f} / ${res['dn50']:.2f}")
            lv4.metric("Short Stop (1.5 ATR)", f"${res['short_stop']:.2f}")

# ---------------------------------------------------------------------
# TAB 1: CORE EQUITY STOCK PICKER
# ---------------------------------------------------------------------
with tab1:
    st.header("🏛️ Core Equity Stock Picker (GARP + Institutional Trend)")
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
            (eq_df["PEGY_num"].notna()) & (eq_df["PEGY_num"] > 0)
            & (eq_df["PEGY_num"] <= max_pegy_eq) & (eq_df["Vel_num"] >= min_vel_eq)
        ]
        if require_uptrend and "Ticker" in eq_filtered.columns:
            eq_filtered = eq_filtered[eq_filtered["Ticker"].map(lambda x: deep_dive_data.get(x, {}).get("trend_aligned", False))]
        if require_rs_pos and "RS_num" in eq_filtered.columns:
            eq_filtered = eq_filtered[eq_filtered["RS_num"] > 0]

        display_cols = [
            "Ticker", "Equity Grade", "Price", "Lynch PEGY", "P/E",
            "EPS Velocity (%)", "Div Yield (%)", "FCF Yield (%)",
            "RS vs SPY 60D (%)", "EMA 21", "SMA 50", "SMA 200", "Market Cap ($B)",
        ]
        st.dataframe(eq_filtered[display_cols] if not eq_filtered.empty else eq_df[display_cols], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# TAB 2: MONTHLY OTM BREAKOUT RADAR
# ---------------------------------------------------------------------
with tab2:
    st.header("⚡ Monthly OTM Breakout Radar (21–35 DTE)")
    if not df_core.empty:
        otm_df = df_core.copy()
        otm_df["Squeeze Flag"] = otm_df["Squeeze"].map(lambda x: "🔥" if x else "-")
        otm_cols = [
            "Ticker", "Setup", "Price", "ATR %", "Rel Vol", "Avg Vol (M)",
            "RS vs SPY 60D (%)", "% Off 52W High", "Above 21 EMA", "Above 50 SMA", "Squeeze Flag",
        ]
        st.dataframe(otm_df[otm_cols].sort_values(by=["Rel Vol", "ATR %"], ascending=False), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# TAB 3: FUNDAMENTAL PRE-FLIGHT
# ---------------------------------------------------------------------
with tab3:
    st.header("🛡️ Fundamental Pre-Flight (Go / No-Go)")
    pf_t = st.text_input("Enter any ticker for a quick Go / No-Go check:", value="BLZE").strip().upper()
    if pf_t:
        pf = fetch_ticker_metrics(pf_t, get_spy_60d_return())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Price", f"${pf['Price']:.2f}" if pd.notna(pf["Price"]) else "N/A")
        c2.metric("Lynch PEGY", f"{pf['Lynch PEGY']:.2f}" if pd.notna(pf["Lynch PEGY"]) else "N/A")
        c3.metric("RS vs SPY (60D)", f"{pf['RS vs SPY 60D (%)']:+.2f}%")
        c4.metric("Grade", pf["Equity Grade"])

# ---------------------------------------------------------------------
# TAB 4: SPECULATIVE SWING SCANNER
# ---------------------------------------------------------------------
with tab4:
    st.header("🔥 Speculative Common Stock Breakout & Reversal Scanner")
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
        sp = df_spec[
            (df_spec["Price"].notna()) & (df_spec["Price"] >= min_price)
            & (df_spec["Price"] <= max_price) & (df_spec["Avg Vol (M)"] >= min_avg_vol)
            & (df_spec["% Off 52W High"].fillna(0) >= min_drawdown)
        ].copy()
        sp["Squeeze Flag"] = sp["Squeeze"].map(lambda x: "🔥" if x else "-")
        sp_cols = [
            "Ticker", "Setup", "Price", "ATR %", "Rel Vol", "Avg Vol (M)",
            "% Off 52W High", "% Off 52W Low", "RS vs SPY 60D (%)",
            "Above 21 EMA", "Above 50 SMA", "Squeeze Flag",
        ]
        st.dataframe(sp[sp_cols].sort_values(by=["Rel Vol", "ATR %"], ascending=False) if not sp.empty else df_spec[sp_cols], use_container_width=True, hide_index=True)
