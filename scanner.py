import io
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# CONFIGURATION (Weinstein + User Rules)
# ==========================================
MIN_PRICE = 5.00
MIN_AVG_WEEKLY_VOL = 100_000
MIN_PIOTROSKI_SCORE = 7
MAX_NEARBY_RESISTANCE_PCT = 15.0  # Discard if heavy resistance within 15% overhead
BATCH_SIZE = 150
OUTPUT_DIR = "data"

US_BENCHMARK = "^GSPC"
CA_BENCHMARK = "^GSPTSE"

MARKET_INDICES = {
    "^GSPC": "S&P 500 (US)",
    "^DJI": "Dow Jones Industrial Average (US)",
    "^GSPTSE": "S&P/TSX Composite (CA)",
}

SECTOR_ETFS = {
    "XLK": ("Technology", "US"),
    "XLE": ("Energy", "US"),
    "XLF": ("Financials", "US"),
    "XLV": ("Healthcare", "US"),
    "XLI": ("Industrials", "US"),
    "XLY": ("Consumer Discretionary", "US"),
    "XLP": ("Consumer Staples", "US"),
    "XLU": ("Utilities", "US"),
    "XLB": ("Materials", "US"),
    "XLRE": ("Real Estate", "US"),
    "XLC": ("Communication Services", "US"),
    "XEG.TO": ("Energy (CA)", "CA"),
    "XFN.TO": ("Financials (CA)", "CA"),
    "XMA.TO": ("Materials (CA)", "CA"),
    "XIT.TO": ("Technology (CA)", "CA"),
    "XUT.TO": ("Utilities (CA)", "CA"),
    "XRE.TO": ("Real Estate (CA)", "CA"),
}


# ==========================================
# 1. TICKER UNIVERSE DISCOVERY (US + CA)
# ==========================================
def get_us_tickers():
    tickers = {}
    urls = [
        ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", "NASDAQ"),
        ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", "OTHER"),
    ]
    exch_map = {"N": "NYSE", "A": "AMEX", "P": "NYSE ARCA", "Z": "BATS"}

    for url, kind in urls:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text), sep="|").iloc[:-1]
            df = df[(df["Test Issue"] == "N") & (df["ETF"] == "N")]
            if kind == "NASDAQ":
                for sym in df["Symbol"].dropna():
                    sym = str(sym).strip()
                    if sym.isalpha() and len(sym) <= 5:
                        tickers[sym] = "NASDAQ"
            else:
                for _, row in df.iterrows():
                    sym = str(row["ACT Symbol"]).strip()
                    exch = exch_map.get(str(row["Exchange"]).strip(), "NYSE")
                    if sym.isalpha() and len(sym) <= 5:
                        tickers[sym] = exch
        except Exception as e:
            print(f"[WARN] Failed to fetch {kind} list: {e}")
    return tickers


def get_ca_tickers():
    tickers = {}
    tmx_urls = [
        ("https://www.tsx.com/json/company-directory/search/tsx/.*", ".TO", "TSX"),
        ("https://www.tsx.com/json/company-directory/search/tsxv/.*", ".V", "TSXV"),
    ]
    headers = {"User-Agent": "Mozilla/5.0"}

    for url, suffix, exch in tmx_urls:
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            for item in resp.json().get("results", []):
                sym = str(item.get("symbol", "")).strip()
                if sym and all(c.isalnum() or c == "." for c in sym):
                    tickers[sym.replace(".", "-") + suffix] = exch
        except Exception as e:
            print(f"[WARN] Failed to fetch {exch} list: {e}")
    return tickers


# ==========================================
# 2. WEINSTEIN TECHNICAL MATH & RANKING
# ==========================================
def drop_incomplete_week(df):
    """If running Mon-Thu (or Friday before market close), drop the partial current week bar."""
    if df.empty:
        return df
    now_utc = datetime.now(timezone.utc)
    # Market week closes Friday ~21:00 UTC
    is_midweek = (now_utc.weekday() < 4) or (now_utc.weekday() == 4 and now_utc.hour < 21)
    if is_midweek:
        monday = (now_utc - timedelta(days=now_utc.weekday())).date()
        last_bar_date = pd.Timestamp(df.index[-1]).date()
        if last_bar_date >= monday:
            return df.iloc[:-1]
    return df


def calc_wma(series, period=30):
    weights = np.arange(1, period + 1, dtype=float)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def calc_mansfield_rs(stock_close, bench_close):
    aligned = pd.concat([stock_close, bench_close], axis=1, join="inner").dropna()
    if len(aligned) < 60:
        return pd.Series(dtype=float)
    rs_raw = aligned.iloc[:, 0] / aligned.iloc[:, 1]
    rs_base = rs_raw.rolling(52).mean()
    return ((rs_raw / rs_base) - 1.0) * 100.0


def round_number_stop(price):
    if price < 20:
        return round((math.floor(price * 2) / 2.0) - 0.12, 2)
    return round(math.floor(price) - 0.12, 2)


def measure_base_weeks(df, base_resistance, base_support):
    """Count consecutive weeks prior to breakout spent inside the Stage 1 base range."""
    weeks = 0
    for i in range(len(df) - 2, max(0, len(df) - 105), -1):
        c = float(df["Close"].iloc[i])
        if base_support * 0.96 <= c <= base_resistance * 1.02:
            weeks += 1
        else:
            break
    return weeks


def calc_overhead_headroom(high_series, curr_price):
    """Find % headroom to nearest prior 2.5-year peak above current price."""
    recent_highs = high_series.iloc[-130:-1] if len(high_series) > 130 else high_series.iloc[:-1]
    above = recent_highs[recent_highs > curr_price * 1.01]
    if above.empty:
        return None  # Clear 2.5-year high
    nearest_peak = float(above.min())
    return round(((nearest_peak - curr_price) / curr_price) * 100.0, 1)


def score_weinstein_setup(virgin_10y, clear_2_5y, headroom_pct, vol_ratio, vol_buildup_ok,
                          curr_rs, rs_improving, rs_crossed_zero, base_weeks):
    """100-Point Weinstein Ranking Rubric (A+ / A / B+ / B)."""
    # 1. Overhead Resistance (30 pts)
    if virgin_10y:
        pts_res = 30
    elif clear_2_5y:
        pts_res = 22
    elif headroom_pct is not None and headroom_pct > 30:
        pts_res = 15
    else:
        pts_res = 8

    # 2. Volume Confirmation (25 pts)
    if vol_ratio >= 3.5:
        pts_vol = 25
    elif vol_ratio >= 2.5:
        pts_vol = 20
    elif vol_ratio >= 2.0 or vol_buildup_ok:
        pts_vol = 14
    else:
        pts_vol = 0

    # 3. Mansfield Relative Strength (25 pts)
    if rs_crossed_zero:
        pts_rs = 25
    elif curr_rs > 0 and rs_improving:
        pts_rs = 20
    elif rs_improving:
        pts_rs = 12
    else:
        pts_rs = 0

    # 4. Base Size / Duration (20 pts)
    if base_weeks >= 52:
        pts_base = 20
    elif base_weeks >= 26:
        pts_base = 15
    elif base_weeks >= 12:
        pts_base = 10
    else:
        pts_base = 5

    total = pts_res + pts_vol + pts_rs + pts_base
    if total >= 85:
        grade = "A+"
    elif total >= 70:
        grade = "A"
    elif total >= 55:
        grade = "B+"
    else:
        grade = "B"
    return total, grade


def analyze_weinstein(df_weekly, bench_close):
    df = drop_incomplete_week(df_weekly.dropna(subset=["Close", "High", "Low", "Volume"]).copy())
    if len(df) < 60:
        return None

    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    curr_price = float(close.iloc[-1])
    avg_vol_10w = float(vol.iloc[-10:].mean())

    if curr_price < MIN_PRICE or avg_vol_10w < MIN_AVG_WEEKLY_VOL:
        return None

    wma30 = calc_wma(close, 30)
    sma10 = close.rolling(10).mean()
    mrs = calc_mansfield_rs(close, bench_close)

    if wma30.isna().iloc[-6:].any() or len(mrs) < 6:
        return None

    curr_wma = float(wma30.iloc[-1])
    prev_wma_4w = float(wma30.iloc[-5])
    wma_slope_pct = ((curr_wma - prev_wma_4w) / prev_wma_4w) * 100.0
    wma_trend = "Rising" if wma_slope_pct > 0.4 else ("Declining" if wma_slope_pct < -0.4 else "Flat")

    # Base window (prior 25 weeks excluding breakout week)
    base_window = df.iloc[-26:-1]
    base_resistance = float(base_window["High"].max())
    base_support = float(base_window["Low"].min())
    prior_close = float(close.iloc[-2])

    # Volume confirmation: >= 2x 4-week avg OR 3-4w buildup >= 2x prior 8w baseline + breakout increase
    avg_vol_4w = float(vol.iloc[-5:-1].mean())
    vol_ratio = float(vol.iloc[-1] / avg_vol_4w) if avg_vol_4w > 0 else 0.0
    avg_vol_prior8 = float(vol.iloc[-13:-5].mean()) if len(vol) >= 13 else avg_vol_4w
    vol_buildup_ok = (
        avg_vol_prior8 > 0
        and (avg_vol_4w / avg_vol_prior8) >= 2.0
        and float(vol.iloc[-1]) > float(vol.iloc[-2])
    )
    volume_confirmed = (vol_ratio >= 2.0) or vol_buildup_ok

    # Mansfield RS
    curr_rs = float(mrs.iloc[-1])
    prev_rs_4w = float(mrs.iloc[-5])
    rs_improving = curr_rs > prev_rs_4w
    rs_crossed_zero = (curr_rs > 0) and (float(mrs.iloc[-5:-1].min()) <= 0)
    rs_disqualified = (curr_rs < 0) and (not rs_improving)

    # Overhead Resistance & Virgin Territory
    max_2_5y = float(high.iloc[-130:-1].max()) if len(high) > 130 else float(high.iloc[:-1].max())
    max_10y = float(high.iloc[:-1].max())
    virgin_territory = curr_price >= max_10y * 0.99
    clear_2_5y = curr_price >= max_2_5y * 0.99
    headroom_pct = calc_overhead_headroom(high, curr_price)
    heavy_nearby_resistance = (not clear_2_5y) and (headroom_pct is not None) and (headroom_pct < MAX_NEARBY_RESISTANCE_PCT)

    # Stage Classification
    raw_breakout = (
        curr_price > base_resistance
        and prior_close <= base_resistance * 1.01
        and curr_price > curr_wma
        and wma_trend in ("Flat", "Rising")
        and volume_confirmed
    )

    is_qualified_breakout = raw_breakout and (not heavy_nearby_resistance) and (not rs_disqualified)

    if is_qualified_breakout:
        stage, stage_num = "Stage 1->2 Breakout", 2
    elif curr_price > curr_wma and wma_trend == "Rising":
        stage, stage_num = "Stage 2", 2
    elif curr_price < curr_wma and wma_trend == "Declining":
        stage, stage_num = "Stage 4", 4
    else:
        prior_26w_wma = float(wma30.iloc[-26]) if len(wma30) >= 26 else curr_wma
        stage, stage_num = ("Stage 1", 1) if curr_wma < prior_26w_wma else ("Stage 3", 3)

    base_weeks = measure_base_weeks(df, base_resistance, base_support)
    base_swing_pct = ((base_resistance - base_support) / base_support) * 100.0 if base_support > 0 else 0.0
    triple_confirmation = bool(is_qualified_breakout and vol_ratio >= 2.0 and rs_crossed_zero and base_swing_pct >= 40.0)

    w_score, w_grade = score_weinstein_setup(
        virgin_territory, clear_2_5y, headroom_pct, vol_ratio, vol_buildup_ok,
        curr_rs, rs_improving, rs_crossed_zero, base_weeks
    )

    recent_low = float(low.iloc[-8:].min())
    initial_stop = round_number_stop(recent_low)
    downside_risk_pct = round(((curr_price - initial_stop) / curr_price) * 100.0, 2)
    buy_stop = round(base_resistance + 0.12, 2)
    buy_limit = round(buy_stop + (0.25 if avg_vol_10w >= 500_000 else 0.50), 2)

    return {
        "price": round(curr_price, 2),
        "stage": stage,
        "stage_num": stage_num,
        "is_breakout": is_qualified_breakout,
        "wma30": round(curr_wma, 2),
        "sma10": round(float(sma10.iloc[-1]), 2),
        "wma_trend": wma_trend,
        "wma_slope_pct": round(wma_slope_pct, 2),
        "base_resistance": round(base_resistance, 2),
        "base_support": round(base_support, 2),
        "base_weeks": base_weeks,
        "headroom_pct": headroom_pct,
        "vol_ratio": round(vol_ratio, 2),
        "avg_weekly_vol": int(avg_vol_10w),
        "mansfield_rs": round(curr_rs, 2),
        "rs_improving": bool(rs_improving),
        "rs_crossed_zero": bool(rs_crossed_zero),
        "virgin_territory": bool(virgin_territory),
        "no_recent_resistance": bool(clear_2_5y),
        "triple_confirmation": triple_confirmation,
        "weinstein_score": w_score,
        "weinstein_grade": w_grade,
        "buy_stop": buy_stop,
        "buy_limit": buy_limit,
        "initial_sell_stop": initial_stop,
        "downside_risk_pct": downside_risk_pct,
    }


# ==========================================
# 3. PIOTROSKI F-SCORE (PASS 2)
# ==========================================
def safe_get(df, keys, col_idx):
    for k in keys:
        if k in df.index:
            val = df.loc[k].iloc[col_idx]
            if pd.notna(val):
                return float(val)
    return None


def calc_piotroski_f_score(ticker_symbol):
    try:
        t = yf.Ticker(ticker_symbol)
        fin, bs, cf = t.financials, t.balance_sheet, t.cashflow
        if fin is None or bs is None or cf is None:
            return None, {}
        if fin.shape[1] < 2 or bs.shape[1] < 2 or cf.shape[1] < 2:
            return None, {}

        ni_0 = safe_get(fin, ["Net Income", "Net Income Common Stockholders"], 0)
        ni_1 = safe_get(fin, ["Net Income", "Net Income Common Stockholders"], 1)
        rev_0 = safe_get(fin, ["Total Revenue", "Operating Revenue"], 0)
        rev_1 = safe_get(fin, ["Total Revenue", "Operating Revenue"], 1)
        gp_0 = safe_get(fin, ["Gross Profit"], 0)
        gp_1 = safe_get(fin, ["Gross Profit"], 1)

        ta_0 = safe_get(bs, ["Total Assets"], 0)
        ta_1 = safe_get(bs, ["Total Assets"], 1)
        ltd_0 = safe_get(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"], 0) or 0.0
        ltd_1 = safe_get(bs, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"], 1) or 0.0
        ca_0 = safe_get(bs, ["Current Assets", "Total Current Assets"], 0)
        ca_1 = safe_get(bs, ["Current Assets", "Total Current Assets"], 1)
        cl_0 = safe_get(bs, ["Current Liabilities", "Total Current Liabilities"], 0)
        cl_1 = safe_get(bs, ["Current Liabilities", "Total Current Liabilities"], 1)
        sh_0 = safe_get(bs, ["Ordinary Shares Number", "Share Issued"], 0)
        sh_1 = safe_get(bs, ["Ordinary Shares Number", "Share Issued"], 1)
        ocf_0 = safe_get(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"], 0)

        if None in (ni_0, ni_1, ta_0, ta_1, ocf_0, rev_0, rev_1) or ta_0 == 0 or ta_1 == 0:
            return None, {}

        roa_0, roa_1 = ni_0 / ta_0, ni_1 / ta_1
        breakdown = {
            "roa_positive": 1 if roa_0 > 0 else 0,
            "ocf_positive": 1 if ocf_0 > 0 else 0,
            "roa_increasing": 1 if roa_0 > roa_1 else 0,
            "ocf_gt_ni": 1 if ocf_0 > ni_0 else 0,
            "leverage_decreasing": 1 if (ltd_0 / ta_0) <= (ltd_1 / ta_1) else 0,
            "liquidity_increasing": 1 if (None not in (ca_0, cl_0, ca_1, cl_1) and cl_0 > 0 and cl_1 > 0 and (ca_0 / cl_0) > (ca_1 / cl_1)) else 0,
            "no_dilution": 1 if (sh_0 is not None and sh_1 is not None and sh_0 <= sh_1) else 0,
            "gross_margin_increasing": 1 if (None not in (gp_0, gp_1) and rev_0 > 0 and rev_1 > 0 and (gp_0 / rev_0) > (gp_1 / rev_1)) else 0,
            "asset_turnover_increasing": 1 if (rev_0 / ta_0) > (rev_1 / ta_1) else 0,
        }
        info = t.info or {}
        meta = {
            "name": info.get("shortName", ticker_symbol),
            "sector": info.get("sector", "Unknown"),
            "industry": info.get("industry", "Unknown"),
            "market_cap": info.get("marketCap", 0),
        }
        return sum(breakdown.values()), {"breakdown": breakdown, "meta": meta}
    except Exception:
        return None, {}


# ==========================================
# 4. MAIN PIPELINE
# ==========================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[{datetime.now(timezone.utc).isoformat()}] Starting Weinstein Stage Scanner...")

    bench_tickers = list(MARKET_INDICES.keys()) + list(SECTOR_ETFS.keys())
    bench_data = yf.download(
        bench_tickers, period="10y", interval="1wk", group_by="ticker", progress=False, threads=True
    )

    us_bench_close = drop_incomplete_week(bench_data[US_BENCHMARK]["Close"].dropna())
    ca_bench_close = drop_incomplete_week(bench_data[CA_BENCHMARK]["Close"].dropna())

    market_summary = {}
    for sym, label in MARKET_INDICES.items():
        b_close = ca_bench_close if sym == CA_BENCHMARK else us_bench_close
        res = analyze_weinstein(bench_data[sym], b_close)
        if res:
            res["name"] = label
            market_summary[sym] = res

    sector_summary = {}
    for sym, (name, region) in SECTOR_ETFS.items():
        b_close = ca_bench_close if region == "CA" else us_bench_close
        res = analyze_weinstein(bench_data[sym], b_close)
        if res:
            res["name"] = name
            res["region"] = region
            sector_summary[sym] = res

    us_map = get_us_tickers()
    ca_map = get_ca_tickers()
    all_tickers = {**us_map, **ca_map}
    ticker_list = sorted(all_tickers.keys())
    print(f"Total universe: {len(ticker_list)} tickers (US: {len(us_map)}, CA: {len(ca_map)})")

    stage_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    breakout_candidates = []

    for i in range(0, len(ticker_list), BATCH_SIZE):
        batch = ticker_list[i : i + BATCH_SIZE]
        try:
            data = yf.download(
                batch, period="10y", interval="1wk", group_by="ticker", progress=False, threads=True
            )
        except Exception as e:
            print(f"[WARN] Batch {i} failed: {e}")
            continue

        for sym in batch:
            try:
                df_sym = data[sym] if len(batch) > 1 else data
                exch = all_tickers[sym]
                b_close = ca_bench_close if exch in ("TSX", "TSXV") else us_bench_close
                res = analyze_weinstein(df_sym, b_close)
                if not res:
                    continue

                stage_counts[res["stage_num"]] += 1
                if res["is_breakout"]:
                    res["ticker"] = sym
                    res["exchange"] = exch
                    res["country"] = "CA" if exch in ("TSX", "TSXV") else "US"
                    breakout_candidates.append(res)
            except Exception:
                continue

        if (i // BATCH_SIZE) % 5 == 0:
            print(f"Scanned {min(i + BATCH_SIZE, len(ticker_list))}/{len(ticker_list)} | Qualified Breakouts: {len(breakout_candidates)}")

    print(f"Running Pass 2 (Piotroski F-Score) on {len(breakout_candidates)} technical breakouts...")
    qualified_stocks = []
    for item in breakout_candidates:
        score, details = calc_piotroski_f_score(item["ticker"])
        if score is not None and score >= MIN_PIOTROSKI_SCORE:
            item["piotroski_score"] = score
            item["piotroski_breakdown"] = details.get("breakdown", {})
            item.update(details.get("meta", {}))
            qualified_stocks.append(item)
        time.sleep(0.15)

    # Rank by Weinstein 100-Point Score -> Triple Confirmation -> Piotroski Score
    qualified_stocks.sort(
        key=lambda x: (x["weinstein_score"], x["triple_confirmation"], x["piotroski_score"], x["mansfield_rs"]),
        reverse=True,
    )

    total_scanned = sum(stage_counts.values())
    pct_stage_1_2 = round(((stage_counts[1] + stage_counts[2]) / total_scanned) * 100.0, 2) if total_scanned else 0.0
    now_iso = datetime.now(timezone.utc).isoformat()

    with open(os.path.join(OUTPUT_DIR, "market_health.json"), "w") as f:
        json.dump({
            "updated_at": now_iso,
            "universe_passing_liquidity": total_scanned,
            "stage_counts": stage_counts,
            "pct_stage_1_and_2": pct_stage_1_2,
            "indices": market_summary,
            "sectors": sector_summary,
        }, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, "screener_data.json"), "w") as f:
        json.dump({
            "updated_at": now_iso,
            "filters": {
                "min_price": MIN_PRICE,
                "min_avg_weekly_vol": MIN_AVG_WEEKLY_VOL,
                "min_piotroski": MIN_PIOTROSKI_SCORE,
            },
            "total_breakouts_before_piotroski": len(breakout_candidates),
            "qualified_count": len(qualified_stocks),
            "stocks": qualified_stocks,
        }, f, indent=2)

    print(f"Done! {len(qualified_stocks)} stocks passed Stage 1->2 + Piotroski {MIN_PIOTROSKI_SCORE}-9.")


if __name__ == "__main__":
    main()
