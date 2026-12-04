from datetime import datetime, timedelta
import json
import os
import time

from google import genai
from google.genai import errors
from nselib import capital_market
import pandas as pd
import requests

INSTITUTIONAL_KEYWORDS = (
    "MUTUAL FUND",
    "MF",
    "AMC",
    "ASSET MANAGEMENT",
    "FII",
    "FPI",
    "FOREIGN PORTFOLIO",
    "FOREIGN INSTITUTIONAL",
    "INSURANCE",
    "LIFE INSURANCE",
    "GENERAL INSURANCE",
    "PENSION",
    "PROVIDENT FUND",
    "AIF",
    "ALTERNATIVE INVESTMENT",
    "VENTURE",
    "CAPITAL PARTNERS",
    "INVESTMENT",
    "HOLDINGS",
    "BANK",
    "TRUST",
    "SOVEREIGN",
    "NOMURA",
    "GOLDMAN",
    "MORGAN STANLEY",
    "CITIGROUP",
    "SOCIETE GENERALE",
    "BNP PARIBAS",
    "VANGUARD",
    "BLACKROCK",
    "FIDELITY",
    "SBI",
    "HDFC",
    "ICICI",
    "NIPPON",
    "KOTAK",
    "AXIS",
    "UTI",
    "MIRAE",
    "MOTILAL",
    "EDELWEISS",
    "DSP",
    "FRANKLIN",
    "INVESCO",
    "TATA",
    "ADITYA BIRLA",
    "QUANT",
    "PPFAS",
    "PARAG PARIKH",
)

HFT_ALGO_KEYWORDS = (
    "HFT",
    "ALGO",
    "HRT",
    "HRTI",
    "JUMP TRADING",
    "ALGOCORE",
    "GRAVITON",
    "NK SECURITIES",
    "OPTIVER",
    "JANE STREET",
    "TOWER RESEARCH",
    "DRW",
    "VIRTU",
    "QUADEYE",
    "MILLENNIUM",
    "CITADEL",
    "IMC TRADING",
)


def _clean_num(series: pd.Series) -> pd.Series:
  return pd.to_numeric(
      series.astype(str).str.replace(",", "", regex=False).str.strip(),
      errors="coerce",
  ).fillna(0.0)


def _parse_dates(series: pd.Series) -> pd.Series:
  cleaned = series.astype(str).str.strip()
  for fmt in ("%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
    parsed = pd.to_datetime(cleaned, format=fmt, errors="coerce")
    if parsed.notna().sum() > 0:
      rem = parsed.isna()
      if rem.any():
        parsed.loc[rem] = pd.to_datetime(
            cleaned.loc[rem], dayfirst=True, errors="coerce"
        )
      return parsed.dt.strftime("%Y-%m-%d")
  return pd.to_datetime(cleaned, dayfirst=True, errors="coerce").dt.strftime(
      "%Y-%m-%d"
  )


def _classify_client(name: str) -> str:
  u = name.upper()
  if any(k in u for k in HFT_ALGO_KEYWORDS):
    return "HFT_ALGO"
  if any(k in u for k in INSTITUTIONAL_KEYWORDS):
    return "INSTITUTION_MF_FII"
  return "BIG_PLAYER_OTHER"


def _fetch_nse_delivery_history(days_back: int = 35) -> pd.DataFrame:
  """Fetches NSE full bhavcopy with delivery across recent trading sessions."""
  frames = []
  end_dt = datetime.now().date()

  for offset in range(days_back + 1):
    dt = end_dt - timedelta(days=offset)
    if dt.weekday() >= 5:
      continue
    dt_str = dt.strftime("%d-%m-%Y")
    try:
      raw = capital_market.bhav_copy_with_delivery(dt_str)
      if raw is None or raw.empty:
        continue
      df = raw.copy()
      rename_map = {}
      for col in df.columns:
        c = col.strip().upper()
        if c in ("SYMBOL", "TCKRSYMBL"):
          rename_map[col] = "symbol"
        elif c in ("SERIES", "SCTYSRS"):
          rename_map[col] = "series"
        elif "DATE" in c or c == "TRADDT":
          rename_map[col] = "deal_date"
        elif "ISIN" in c:
          rename_map[col] = "isin"
        elif "PREV" in c and "CLOSE" in c:
          rename_map[col] = "prev_close"
        elif "CLOSE" in c or c == "CLSPRIC":
          rename_map[col] = "close_price"
        elif "TTL_TRD_QNTY" in c or ("TOTAL" in c and "QTY" in c) or c == "TOTTRDQTY":
          rename_map[col] = "traded_qty"
        elif "DELIV_QTY" in c or ("DELIV" in c and "QTY" in c) or c == "DLVRYQTY":
          rename_map[col] = "deliv_qty"
        elif "DELIV_PER" in c or ("% DLY" in c) or ("DELIV" in c and "%" in c):
          rename_map[col] = "deliv_pct"
        elif "TURNOVER" in c or c == "TTL_TRD_VAL" or c == "TOTTRDVAL":
          rename_map[col] = "turnover_val"

      df = df.rename(columns=rename_map)
      if "series" in df.columns:
        df = df[df["series"].astype(str).str.strip().str.upper() == "EQ"]
      if not {"symbol", "deliv_qty"}.issubset(df.columns):
        continue

      if "deal_date" in df.columns:
        df["deal_date"] = _parse_dates(df["deal_date"])
      else:
        df["deal_date"] = dt.strftime("%Y-%m-%d")

      df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
      df["isin"] = (
          df["isin"].astype(str).str.strip().str.upper()
          if "isin" in df.columns
          else ""
      )
      df["close_price"] = (
          _clean_num(df["close_price"]) if "close_price" in df.columns else 0.0
      )
      df["prev_close"] = (
          _clean_num(df["prev_close"])
          if "prev_close" in df.columns
          else df["close_price"]
      )
      df["traded_qty"] = (
          _clean_num(df["traded_qty"]) if "traded_qty" in df.columns else 0.0
      )
      df["deliv_qty"] = _clean_num(df["deliv_qty"])

      if "deliv_pct" in df.columns:
        df["deliv_pct"] = _clean_num(df["deliv_pct"])
      else:
        df["deliv_pct"] = (
            (df["deliv_qty"] / df["traded_qty"].replace(0, pd.NA)) * 100
        ).fillna(0.0)

      df["deliv_cr"] = (df["deliv_qty"] * df["close_price"]) / 1e7
      df["ret_pct"] = (
          ((df["close_price"] - df["prev_close"]) / df["prev_close"].replace(0, pd.NA))
          * 100
      ).fillna(0.0)
      df["exchange"] = "NSE"

      frames.append(
          df[[
              "deal_date",
              "symbol",
              "isin",
              "exchange",
              "close_price",
              "ret_pct",
              "traded_qty",
              "deliv_qty",
              "deliv_pct",
              "deliv_cr",
          ]]
      )
    except Exception:
      continue

  if not frames:
    return pd.DataFrame()
  out = pd.concat(frames, ignore_index=True)
  out = out.dropna(subset=["deal_date", "symbol"])
  return out


def _fetch_bse_delivery_history(days_back: int = 35) -> pd.DataFrame:
  """Attempts BSE delivery / bhavcopy endpoints over recent sessions."""
  frames = []
  end_dt = datetime.now().date()
  session = requests.Session()
  session.headers.update({
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      ),
      "Accept": "application/json, text/plain, */*",
      "Referer": "https://www.bseindia.com/",
  })

  for offset in range(days_back + 1):
    dt = end_dt - timedelta(days=offset)
    if dt.weekday() >= 5:
      continue
    d_str = dt.strftime("%Y%m%d")
    try:
      resp = session.get(
          "https://api.bseindia.com/BseIndiaAPI/api/MktCap/w",
          params={"date": d_str},
          timeout=12,
      )
      if resp.status_code != 200:
        continue
      payload = resp.json()
      rows = (
          payload.get("Table")
          or payload.get("Data")
          or (payload if isinstance(payload, list) else [])
      )
      if not rows:
        continue
      df = pd.DataFrame(rows)
      rename_map = {}
      for col in df.columns:
        c = col.strip().lower()
        if any(k in c for k in ("scrip id", "scrip_id", "security id", "symbol")):
          rename_map[col] = "symbol"
        elif "isin" in c:
          rename_map[col] = "isin"
        elif "close" in c or "ltp" in c:
          rename_map[col] = "close_price"
        elif "deliv" in c and ("qty" in c or "sh" in c):
          rename_map[col] = "deliv_qty"
        elif "deliv" in c and ("%" in c or "per" in c):
          rename_map[col] = "deliv_pct"
      df = df.rename(columns=rename_map)
      if not {"symbol", "deliv_qty"}.issubset(df.columns):
        continue
      df["deal_date"] = dt.strftime("%Y-%m-%d")
      df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
      df["isin"] = (
          df["isin"].astype(str).str.strip().str.upper()
          if "isin" in df.columns
          else ""
      )
      df["close_price"] = (
          _clean_num(df["close_price"]) if "close_price" in df.columns else 0.0
      )
      df["prev_close"] = df["close_price"]
      df["traded_qty"] = 0.0
      df["deliv_qty"] = _clean_num(df["deliv_qty"])
      df["deliv_pct"] = (
          _clean_num(df["deliv_pct"]) if "deliv_pct" in df.columns else 0.0
      )
      df["deliv_cr"] = (df["deliv_qty"] * df["close_price"]) / 1e7
      df["ret_pct"] = 0.0
      df["exchange"] = "BSE"
      frames.append(
          df[[
              "deal_date",
              "symbol",
              "isin",
              "exchange",
              "close_price",
              "ret_pct",
              "traded_qty",
              "deliv_qty",
              "deliv_pct",
              "deliv_cr",
          ]]
      )
    except Exception:
      continue

  if not frames:
    return pd.DataFrame()
  return pd.concat(frames, ignore_index=True)


def _normalize_deals(
    raw_df: pd.DataFrame, exchange: str, deal_type: str
) -> pd.DataFrame:
  if raw_df is None or raw_df.empty:
    return pd.DataFrame()
  df = raw_df.copy()
  rename_map = {}
  for col in df.columns:
    c = col.strip().lower()
    if "date" in c:
      rename_map[col] = "deal_date"
    elif any(k in c for k in ("symbol", "scrip id", "scrip_id", "security id")):
      rename_map[col] = "symbol"
    elif "client" in c:
      rename_map[col] = "client_name"
    elif any(
        k in c for k in ("buy/sell", "buy / sell", "side", "type", "action")
    ):
      rename_map[col] = "side"
    elif any(k in c for k in ("qty", "quantity")):
      rename_map[col] = "qty"
    elif any(k in c for k in ("price", "rate", "wght. avg")):
      rename_map[col] = "price"

  df = df.rename(columns=rename_map)
  if not {"deal_date", "symbol", "client_name", "side", "qty", "price"}.issubset(
      df.columns
  ):
    return pd.DataFrame()

  df["deal_date"] = _parse_dates(df["deal_date"])
  df = df.dropna(subset=["deal_date", "symbol"])
  df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
  df = df[df["symbol"] != ""]
  df["exchange"] = exchange.upper()
  df["deal_type"] = deal_type.upper()
  df["source_tag"] = f"{exchange.upper()}-{deal_type.upper()}"
  df["client_name"] = (
      df["client_name"].astype(str).str.split().str.join(" ").str.upper()
  )
  df["client_bucket"] = df["client_name"].map(_classify_client)
  df["side"] = (
      df["side"]
      .astype(str)
      .str.strip()
      .str.upper()
      .map(
          lambda x: (
              "BUY"
              if x in ("B", "BUY") or "BUY" in x
              else ("SELL" if x in ("S", "SELL") or "SELL" in x else x)
          )
      )
  )
  df = df[df["side"].isin(["BUY", "SELL"])]
  df["qty"] = _clean_num(df["qty"])
  df["price"] = _clean_num(df["price"])
  df["val_cr"] = (df["qty"] * df["price"]) / 1e7
  return df[[
      "deal_date",
      "symbol",
      "exchange",
      "deal_type",
      "source_tag",
      "client_name",
      "client_bucket",
      "side",
      "qty",
      "price",
      "val_cr",
  ]]


def _fetch_reference_deals_1m() -> pd.DataFrame:
  """Fetches NSE + BSE bulk/block deals as reference only for named accumulators/sellers."""
  frames = []
  for fetch_fn, dtype in [
      (capital_market.bulk_deal_data, "BULK"),
      (capital_market.block_deals_data, "BLOCK"),
  ]:
    try:
      frames.append(_normalize_deals(fetch_fn(period="1M"), "NSE", dtype))
    except Exception as exc:
      print(f"[Ref NSE-{dtype}] warning: {exc}")

  end_dt = datetime.now().date()
  start_dt = end_dt - timedelta(days=31)
  session = requests.Session()
  session.headers.update({
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      ),
      "Accept": "application/json, text/plain, */*",
      "Referer": (
          "https://www.bseindia.com/markets/equity/eqreports/bulknblockdeals?flag=1"
      ),
  })
  try:
    session.get(
        "https://www.bseindia.com/markets/equity/eqreports/bulknblockdeals?flag=1",
        timeout=15,
    )
  except Exception:
    pass

  for url, dtype in [
      ("https://api.bseindia.com/BseIndiaAPI/api/BulkDeal/w", "BULK"),
      ("https://api.bseindia.com/BseIndiaAPI/api/BlockDeal/w", "BLOCK"),
  ]:
    try:
      resp = session.get(
          url,
          params={
              "fromdate": start_dt.strftime("%Y%m%d"),
              "todate": end_dt.strftime("%Y%m%d"),
              "scripcode": "",
              "segment": "C",
          },
          timeout=20,
      )
      if resp.status_code == 200:
        payload = resp.json()
        rows = (
            payload.get("Table")
            or payload.get("Data")
            or (payload if isinstance(payload, list) else [])
        )
        if rows:
          frames.append(_normalize_deals(pd.DataFrame(rows), "BSE", dtype))
    except Exception as exc:
      print(f"[Ref BSE-{dtype}] warning: {exc}")

  valid = [f for f in frames if not f.empty]
  return pd.concat(valid, ignore_index=True) if valid else pd.DataFrame()


def _build_deal_reference_map(
    deals_df: pd.DataFrame, latest_date_str: str, week_start_str: str
) -> dict[str, dict]:
  if deals_df.empty or not latest_date_str:
    return {}

  win_df = deals_df[deals_df["deal_date"] <= latest_date_str].copy()
  # Exclude pure HFT/algo names so reference highlights real institutions/big players
  non_hft = win_df[win_df["client_bucket"] != "HFT_ALGO"].copy()
  if non_hft.empty:
    non_hft = win_df.copy()

  ref_map = {}
  for sym, grp in non_hft.groupby("symbol"):
    w_grp = grp[grp["deal_date"] >= week_start_str]

    def _top_names(sub: pd.DataFrame, side: str, limit: int = 3) -> list[str]:
      s_df = sub[sub["side"] == side]
      if s_df.empty:
        return []
      by_client = (
          s_df.groupby(["client_name", "client_bucket"], as_index=False)
          .agg(
              val_cr=("val_cr", "sum"),
              tx_count=("deal_date", "count"),
              days_count=("deal_date", "nunique"),
          )
          .sort_values(["val_cr", "days_count"], ascending=False)
      )
      out = []
      for r in by_client.head(limit).itertuples(index=False):
        tag = "MF/FII/Inst" if r.client_bucket == "INSTITUTION_MF_FII" else "BigPlayer"
        span = f"{r.days_count}d/₹{round(r.val_cr, 1)}Cr"
        out.append(f"{r.client_name} [{tag}, {span}]")
      return out

    ref_map[sym] = {
        "ref_buyers_1m": _top_names(grp, "BUY", limit=3),
        "ref_sellers_1m": _top_names(grp, "SELL", limit=3),
        "ref_buyers_1w": _top_names(w_grp, "BUY", limit=2),
        "ref_sellers_1w": _top_names(w_grp, "SELL", limit=2),
        "ref_sources_1m": sorted(set(grp["source_tag"])),
    }
  return ref_map


def compute_delivery_priority_scan(top_n: int = 50) -> dict:
  nse_df = _fetch_nse_delivery_history(days_back=35)
  bse_df = _fetch_bse_delivery_history(days_back=35)
  print(f"[Delivery] NSE rows: {len(nse_df)} | BSE rows: {len(bse_df)}")

  parts = [p for p in (nse_df, bse_df) if not p.empty]
  if not parts:
    return {"date": None, "week_from": None, "stocks": []}

  raw_all = pd.concat(parts, ignore_index=True)

  # Combine NSE + BSE per (deal_date, symbol) so dual-listed delivery adds up
  combined = raw_all.groupby(["deal_date", "symbol"], as_index=False).agg(
      exchanges=("exchange", lambda s: "+".join(sorted(set(s)))),
      close_price=("close_price", "max"),
      ret_pct=("ret_pct", "mean"),
      traded_qty=("traded_qty", "sum"),
      deliv_qty=("deliv_qty", "sum"),
      deliv_cr=("deliv_cr", "sum"),
      deliv_pct=("deliv_pct", "mean"),
  )

  dates_sorted = sorted(combined["deal_date"].unique())
  if not dates_sorted:
    return {"date": None, "week_from": None, "stocks": []}

  latest_date = dates_sorted[-1]
  week_dates = set(dates_sorted[-5:]) if len(dates_sorted) >= 5 else set(dates_sorted)
  month_dates = (
      set(dates_sorted[-20:]) if len(dates_sorted) >= 20 else set(dates_sorted)
  )
  week_from = min(week_dates) if week_dates else latest_date

  deals_df = _fetch_reference_deals_1m()
  deal_ref = _build_deal_reference_map(deals_df, latest_date, week_from)

  records = []
  for sym, grp in combined.groupby("symbol"):
    grp = grp.sort_values("deal_date")
    today_rows = grp[grp["deal_date"] == latest_date]
    if today_rows.empty:
      continue
    today_row = today_rows.iloc[-1]

    # Minimum liquidity filter so micro/penny junk doesn't crowd top delivery list
    if today_row["deliv_cr"] < 1.0 and today_row["deliv_qty"] <= 0:
      continue

    m_grp = grp[grp["deal_date"].isin(month_dates)]
    w_grp = grp[grp["deal_date"].isin(week_dates)]

    avg_deliv_qty_20d = float(m_grp["deliv_qty"].mean()) if not m_grp.empty else 0.0
    avg_deliv_pct_20d = float(m_grp["deliv_pct"].mean()) if not m_grp.empty else 0.0
    avg_deliv_cr_20d = float(m_grp["deliv_cr"].mean()) if not m_grp.empty else 0.0

    spike_ratio = (
        round(float(today_row["deliv_qty"]) / avg_deliv_qty_20d, 2)
        if avg_deliv_qty_20d > 0
        else 1.0
    )

    deliv_cr_1d = round(float(today_row["deliv_cr"]), 2)
    deliv_cr_1w = round(float(w_grp["deliv_cr"].sum()), 2)
    deliv_cr_1m = round(float(m_grp["deliv_cr"].sum()), 2)

    deliv_qty_1d = int(round(float(today_row["deliv_qty"])))
    deliv_qty_1w = int(round(float(w_grp["deliv_qty"].sum())))
    deliv_qty_1m = int(round(float(m_grp["deliv_qty"].sum())))

    deliv_pct_1d = round(float(today_row["deliv_pct"]), 1)
    deliv_pct_1w = round(float(w_grp["deliv_pct"].mean()), 1) if not w_grp.empty else deliv_pct_1d
    deliv_pct_1m = round(float(m_grp["deliv_pct"].mean()), 1) if not m_grp.empty else deliv_pct_1d

    ret_1d = round(float(today_row["ret_pct"]), 2)
    ret_1w = round(float(w_grp["ret_pct"].sum()), 2)
    ret_1m = round(float(m_grp["ret_pct"].sum()), 2)

    # Primary sort key: descending delivery strength (combines 1D & 1W/1M delivery value + spike)
    delivery_rank_score = (
        deliv_cr_1d
        + (0.35 * deliv_cr_1w)
        + (0.10 * deliv_cr_1m)
    ) * max(0.5, min(spike_ratio, 5.0))

    if ret_1d > 0.2 and spike_ratio >= 1.3:
      flow_signal = "DELIVERY_ACCUMULATION"
    elif ret_1d < -0.2 and spike_ratio >= 1.3:
      flow_signal = "DELIVERY_DISTRIBUTION"
    else:
      flow_signal = "STEADY_DELIVERY"

    ref = deal_ref.get(
        sym,
        {
            "ref_buyers_1m": [],
            "ref_sellers_1m": [],
            "ref_buyers_1w": [],
            "ref_sellers_1w": [],
            "ref_sources_1m": [],
        },
    )

    records.append({
        "symbol": sym,
        "exchanges": today_row["exchanges"],
        "flow_signal": flow_signal,
        "delivery_rank_score": round(delivery_rank_score, 2),
        "close_price": round(float(today_row["close_price"]), 2),
        "delivery_cr": {
            "today_1d": deliv_cr_1d,
            "week_1w": deliv_cr_1w,
            "month_1m": deliv_cr_1m,
            "avg_20d": round(avg_deliv_cr_20d, 2),
        },
        "delivery_qty": {
            "today_1d": deliv_qty_1d,
            "week_1w": deliv_qty_1w,
            "month_1m": deliv_qty_1m,
            "spike_vs_20d_avg": spike_ratio,
        },
        "delivery_pct": {
            "today_1d": deliv_pct_1d,
            "week_1w": deliv_pct_1w,
            "month_1m": deliv_pct_1m,
            "avg_20d": round(avg_deliv_pct_20d, 1),
        },
        "price_change_pct": {
            "today_1d": ret_1d,
            "week_1w": ret_1w,
            "month_1m": ret_1m,
        },
        "block_deal_reference": ref,
    })

  records.sort(key=lambda x: x["delivery_rank_score"], reverse=True)
  return {
      "date": latest_date,
      "week_from": week_from,
      "stocks": records[:top_n],
  }


def summarize_with_gemini(payload: dict) -> str:
  client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
  prompt = (
      "You are a concise, structured equity research formatter for a swing "
      "trader. Using ONLY the JSON data below, format a Telegram digest ordered "
      "STRICTLY in the given stocks array order (descending delivery priority).\n\n"
      "Strict Rules:\n"
      "- Keep the EXACT stock order in `stocks` (highest delivery priority first).\n"
      "- Do NOT invent or alter numbers. Copy values faithfully.\n"
      "- Treat `block_deal_reference` strictly as secondary reference context "
      "showing named MFs, FIIs, or big players accumulating/selling over 1W/1M.\n"
      "- If `ref_buyers_1m` or `ref_buyers_1w` has names, highlight them clearly "
      "as long-term/swing accumulators; if empty, write 'None disclosed in bulk/block'.\n"
      "- For EVERY stock, output compact mobile-friendly lines:\n"
      "  * #RANK SYMBOL [exchanges | flow_signal | CMP ₹<close_price>]\n"
      "  * Delivery ₹Cr: 1D ₹<delivery_cr.today_1d> Cr | 1W ₹<delivery_cr.week_1w> Cr | 1M ₹<delivery_cr.month_1m> Cr (20D Avg ₹<delivery_cr.avg_20d> Cr)\n"
      "  * Deliv % & Spike: 1D <delivery_pct.today_1d>% | 1W <delivery_pct.week_1w>% | 1M <delivery_pct.month_1m>% (20D Avg <delivery_pct.avg_20d>%) | Spike <delivery_qty.spike_vs_20d_avg>x\n"
      "  * Price %: 1D <price_change_pct.today_1d>% | 1W <price_change_pct.week_1w>% | 1M <price_change_pct.month_1m>%\n"
      "  * Block/Bulk Ref (1W/1M): Buyers: <ref_buyers_1m or 'None disclosed in bulk/block'> | Sellers: <ref_sellers_1m or 'None disclosed in bulk/block'>\n\n"
      f"JSON Data:\n{json.dumps(payload, indent=2)}"
  )

  models_to_try = [
      "gemini-3.8-flash",
      "gemini-4-hydrogen",
      "gemini-3.5-flash-lite",
  ]
  last_err = None

  for model_name in models_to_try:
    for attempt in range(3):
      try:
        resp = client.models.generate_content(model=model_name, contents=prompt)
        text = (resp.text or "").strip()
        if text:
          print(f"Formatted report with {model_name}")
          return text
      except errors.ServerError as exc:
        last_err = exc
        if exc.code == 503 and attempt < 2:
          time.sleep(2 * (attempt + 1))
          continue
        break
      except Exception as exc:
        last_err = exc
        break

  raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")


def send_telegram(text: str):
  token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
  chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
  if not token or not chat_id:
    raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")

  url = f"https://api.telegram.org/bot{token}/sendMessage"
  for idx, i in enumerate(range(0, len(text), 4000), start=1):
    chunk = text[i : i + 4000]
    r = requests.post(
        url, json={"chat_id": chat_id, "text": chunk}, timeout=30
    )
    if not r.ok:
      raise RuntimeError(f"Telegram failed (HTTP {r.status_code}): {r.text}")
    print(f"Telegram chunk {idx} sent.")


def main():
  data = compute_delivery_priority_scan(top_n=50)
  stocks = data.get("stocks", [])
  print(f"Session: {data.get('date')} | Ranked delivery stocks: {len(stocks)}")

  if not stocks:
    send_telegram(
        "Delivery Accumulation Scanner: No delivery data found for the latest"
        " session."
    )
    return

  summary = summarize_with_gemini(data)
  header = (
      "NSE + BSE Delivery Priority Scan (Descending)\n"
      f"Session: {data['date']} | 1W since {data['week_from']} | 1M | Bulk/Block = Ref\n\n"
  )
  send_telegram(header + summary)


if __name__ == "__main__":
  main()
