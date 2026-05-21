import json
import os
import time
from datetime import datetime

import pandas as pd
import streamlit as st
import yfinance as yf


STOCK_DATA_DIR = "stock_data"
RESULTS_CSV = "results.csv"


def ensure_dirs():
    os.makedirs(STOCK_DATA_DIR, exist_ok=True)


def read_symbols(csv_path="nifty500.csv"):
    df = pd.read_csv(csv_path)
    possible_columns = [c for c in df.columns if str(c).strip().lower() in {"symbol", "ticker", "stock", "code"}]
    if not possible_columns:
        # try to auto-detect a ticker-like column
        for c in df.columns:
            values = df[c].dropna().astype(str).str.strip()
            if values.empty:
                continue
            candidate = values.iloc[0]
            # ticker-like heuristics: uppercase alphanumerics, short length, no spaces
            if candidate.isalnum() and candidate.upper() == candidate and len(candidate) <= 10:
                sample_ok = values.head(5).apply(lambda x: str(x).strip().isalnum() and str(x).strip().upper() == str(x).strip() and len(str(x).strip()) <= 10)
                if sample_ok.all():
                    possible_columns = [c]
                    break
    if not possible_columns:
        raise ValueError(
            "CSV must contain a symbol column like 'Symbol', 'symbol', 'Ticker', or 'Code'. "
            f"Found columns: {list(df.columns)}"
        )
    symbols = df[possible_columns[0]].dropna().astype(str).str.strip().unique().tolist()
    # append .NS for Yahoo India
    return [s + ".NS" for s in symbols]


def fetch_history(ticker_sym, period="6y"):
    t = yf.Ticker(ticker_sym)
    # history includes dividends as a column when actions=True
    hist = t.history(period=period, actions=True, auto_adjust=False)
    # save raw history
    return hist, t


def compute_annual_dividends(history):
    if history is None or history.empty:
        return pd.Series(dtype=float)
    if "Dividends" not in history.columns:
        return pd.Series(dtype=float)
    divs = history[history["Dividends"] > 0]["Dividends"]
    if divs.empty:
        return pd.Series(dtype=float)
    annual = divs.groupby(divs.index.year).sum()
    annual.index = annual.index.astype(int)
    return annual


def extract_annual_series(df, row_keywords):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    row_candidates = [r for r in df.index if any(k in str(r).strip().lower() for k in row_keywords)]
    if not row_candidates:
        return pd.Series(dtype=float)
    # prefer exact matches or first candidate
    row = row_candidates[0]
    ser = df.loc[row].dropna()
    result = {}
    for col, value in ser.items():
        if pd.isna(value):
            continue
        year = None
        try:
            year = pd.to_datetime(col).year
        except Exception:
            try:
                year = int(str(col)[:4])
            except Exception:
                continue
        result[year] = float(value)
    if not result:
        return pd.Series(dtype=float)
    return pd.Series(result).sort_index(ascending=False)


def compute_eps_from_income_stmt(income_df):
    return extract_annual_series(income_df, ["diluted eps", "basic eps"])


def compute_revenue_from_income_stmt(income_df):
    return extract_annual_series(income_df, ["total revenue", "operating revenue", "revenue"])


def compute_net_income_from_income_stmt(income_df):
    return extract_annual_series(income_df, ["net income", "net income common stockholders"])


def safe_get_info(ticker_obj, key, default=None):
    try:
        return ticker_obj.info.get(key, default)
    except Exception:
        return default


def compute_ratios(ticker_sym):
    hist, t = fetch_history(ticker_sym)
    # save history raw to CSV
    filename = os.path.join(STOCK_DATA_DIR, f"{ticker_sym.replace('.', '_')}.csv")
    try:
        hist.to_csv(filename)
    except Exception:
        pass

    dividends_by_year = compute_annual_dividends(hist)

    income_df = None
    try:
        income_df = t.income_stmt.copy()
    except Exception:
        income_df = None

    eps_by_year = compute_eps_from_income_stmt(income_df)
    revenue_by_year = compute_revenue_from_income_stmt(income_df)
    net_income_by_year = compute_net_income_from_income_stmt(income_df)

    # compute payout ratio per year where possible
    payout = {}
    years = sorted(set(dividends_by_year.index).union(set(eps_by_year.index)), reverse=True)
    for y in years:
        dps = float(dividends_by_year.get(y, 0.0)) if y in dividends_by_year.index else 0.0
        eps = float(eps_by_year.get(y, float('nan'))) if y in eps_by_year.index else float('nan')
        if pd.isna(eps) or eps == 0:
            payout[y] = None
        else:
            payout[y] = (dps / eps) * 100.0

    # compute 3-year average payout using the most recent 3 years with data
    payout_series = pd.Series({k: v for k, v in payout.items() if v is not None})
    payout_series.index = payout_series.index.astype(int)
    payout_series = payout_series.sort_index(ascending=False)
    avg_payout_3yr = None
    if not payout_series.empty:
        top3 = payout_series.head(3)
        if len(top3) == 3:
            avg_payout_3yr = float(top3.mean())

    # Optional quality anchors
    roe_series = pd.Series(dtype=float)
    try:
        bs = t.balance_sheet
        equity_series = extract_annual_series(bs, ["stockholders equity", "common stock equity", "total equity", "total equity gross minority interest", "shareholders equity"])
        if not net_income_by_year.empty and not equity_series.empty:
            for y in set(net_income_by_year.index).intersection(equity_series.index):
                eq = equity_series.get(y)
                ni = net_income_by_year.get(y)
                if ni is not None and eq is not None and eq != 0:
                    roe_series.at[int(y)] = float(ni) / float(eq) * 100.0
    except Exception:
        roe_series = pd.Series(dtype=float)

    avg_roe_3yr = None
    if not roe_series.empty:
        top3r = roe_series.sort_index(ascending=False).head(3)
        if len(top3r) == 3:
            avg_roe_3yr = float(top3r.mean())

    # Debt to equity: try to compute latest
    debt_to_equity = None
    try:
        bs = t.balance_sheet
        debt = None
        candidates = [r for r in bs.index if "debt" in str(r).lower()]
        if candidates:
            row = candidates[0]
            col = bs.columns[0]
            debt = bs.loc[row, col]
        else:
            longs = [r for r in bs.index if "long" in str(r).lower() and "debt" in str(r).lower()]
            shorts = [r for r in bs.index if "short" in str(r).lower() and "debt" in str(r).lower()]
            debt = 0
            found = False
            for r in longs + shorts:
                debt += bs.loc[r, bs.columns[0]]
                found = True
            if not found:
                debt = None

        equity = None
        equity_candidates = [r for r in bs.index if "equity" in str(r).lower()]
        if equity_candidates:
            equity = bs.loc[equity_candidates[0], bs.columns[0]]

        if debt is not None and equity is not None and equity != 0:
            debt_to_equity = float(debt) / float(equity)
    except Exception:
        debt_to_equity = None

    sales_cagr_3yr = None
    try:
        if not revenue_by_year.empty:
            rev = revenue_by_year.sort_index()
            if len(rev) >= 4:
                last = rev.iloc[-1]
                three_ago = rev.iloc[-4]
                if three_ago > 0:
                    sales_cagr_3yr = (float(last) / float(three_ago)) ** (1.0 / 3.0) - 1.0
    except Exception:
        sales_cagr_3yr = None

    payout_by_year_json = json.dumps({str(k): v for k, v in payout.items() if v is not None})
    summary = {
        "symbol": ticker_sym,
        "avg_payout_3yr": avg_payout_3yr,
        "payout_by_year_json": payout_by_year_json,
        "avg_roe_3yr": avg_roe_3yr,
        "debt_to_equity": debt_to_equity,
        "sales_cagr_3yr": sales_cagr_3yr,
    }

    summary_filename = os.path.join(STOCK_DATA_DIR, f"{ticker_sym.replace('.', '_')}_summary.csv")
    try:
        pd.DataFrame([summary]).to_csv(summary_filename, index=False)
    except Exception:
        pass

    return summary


def scan_universe(symbols, progress_callback=None):
    results = []
    total = len(symbols)
    for i, s in enumerate(symbols, start=1):
        try:
            if progress_callback:
                progress_callback(i, total, s)
            r = compute_ratios(s)
            results.append(r)
        except Exception as e:
            results.append({"symbol": s, "error": str(e)})
    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)
    return df


def filter_results(df):
    # apply filters: avg_payout_3yr > 20, avg_roe_3yr > 15, debt_to_equity < 1
    cond = (
        (df["avg_payout_3yr"] > 20) &
        (df["avg_roe_3yr"] > 15) &
        (df["debt_to_equity"] < 1)
    )
    try:
        return df[cond]
    except Exception:
        return pd.DataFrame(columns=df.columns)


def main():
    st.set_page_config(page_title="Dividend Payout Scanner", layout="wide")
    st.title("Dividend Payout Scanner")

    st.markdown("""
    Upload `nifty500.csv` with a symbol column such as `Symbol`, `symbol`, `Ticker`, or `Code`, or place it in the app folder.
    Click **Fetch & Scan** to download data, compute ratios, and save per-symbol CSVs into `stock_data/`.
    """)

    ensure_dirs()

    uploaded = st.file_uploader("Upload nifty500.csv (optional)", type=["csv"])
    if uploaded is not None:
        df_sym = pd.read_csv(uploaded)
        st.write(df_sym.head())
        # save a local copy for reproducibility
        df_sym.to_csv("nifty500.csv", index=False)

    run = st.button("Fetch & Scan")

    if run:
        with st.spinner("Reading symbols..."):
            symbols = None
            try:
                symbols = read_symbols("nifty500.csv")
            except Exception as e:
                sample_path = "sample_nifty500.csv"
                if os.path.exists(sample_path):
                    st.warning(
                        "Default nifty500.csv is not a valid symbol file. "
                        "Using sample_nifty500.csv instead."
                    )
                    symbols = read_symbols(sample_path)
                else:
                    st.error(
                        f"Error reading nifty500.csv: {e}. "
                        "Upload a valid symbol CSV or add sample_nifty500.csv."
                    )
                    return

        progress_bar = st.progress(0)
        status_text = st.empty()

        def progress_cb(i, total, sym):
            pct = int((i / total) * 100)
            progress_bar.progress(pct)
            status_text.text(f"Processing {sym} ({i}/{total})")

        st.info(f"Starting scan of {len(symbols)} symbols. This may take some time.")
        df = scan_universe(symbols, progress_callback=progress_cb)
        progress_bar.progress(100)

        st.success("Scan complete. Results saved to results.csv")
        st.dataframe(df)

        filtered = filter_results(df)
        st.subheader("Filtered Candidates")
        st.dataframe(filtered)

        with st.expander("Download results"):
            st.download_button("Download results.csv", data=open(RESULTS_CSV, "rb"), file_name=RESULTS_CSV)


if __name__ == "__main__":
    main()
