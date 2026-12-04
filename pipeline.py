from datetime import datetime, timedelta
import json
import os
import time

from google import genai
from google.genai import errors
from nselib import capital_market
import pandas as pd
import requests


def _clean_num(series: pd.Series) -> pd.Series:
  return pd.to_numeric(
      series.astype(str).str.replace(",", "", regex=False).str.strip(),
      errors="coerce",
  ).fillna(0.0)


def _parse_deal_dates(series: pd.Series) -> pd.Series:
  cleaned = series.astype(str).str.strip()
  for fmt in ("%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
    parsed = pd.to_datetime(cleaned, format=fmt, errors="coerce")
    if parsed.notna().sum() > 0:
      remaining = parsed.isna()
      if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            cleaned.loc[remaining], dayfirst=True, errors="coerce"
        )
      return parsed.dt.strftime("%Y-%m-%d")
  return pd.to_datetime(cleaned, dayfirst=True, errors="coerce").dt.strftime(
      "%Y-%m-%d"
  )


def _normalize(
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
  required = {"deal_date", "symbol", "client_name", "side", "qty", "price"}
  if not required.issubset(df.columns):
    return pd.DataFrame()

  df["deal_date"] = _parse_deal_dates(df["deal_date"])
  df = df.dropna(subset=["deal_date", "symbol"])

  df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
  df = df[df["symbol"] != ""]
  df["exchange"] = exchange.upper()
  df["deal_type"] = deal_type.upper()
  df["source_tag"] = f"{exchange.upper()}-{deal_type.upper()}"
  df["client_name"] = (
      df["client_name"].astype(str).str.split().str.join(" ").str.upper()
  )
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
  df["buy_cr"] = df["val_cr"].where(df["side"] == "BUY", 0.0)
  df["sell_cr"] = df["val_cr"].where(df["side"] == "SELL", 0.0)
  df["net_cr"] = df["buy_cr"] - df["sell_cr"]
  df["net_qty"] = df["qty"].where(df["side"] == "BUY", -df["qty"])
  return df[[
      "deal_date",
      "symbol",
      "exchange",
      "deal_type",
      "source_tag",
      "client_name",
      "side",
      "qty",
      "price",
      "buy_cr",
      "sell_cr",
      "net_cr",
      "net_qty",
  ]]


def _fetch_bse_deals_1m(days_back: int = 31) -> list[pd.DataFrame]:
  """Fetches BSE bulk and block deals across recent days using BSE API/report endpoints."""
  results = []
  end_dt = datetime.now().date()
  start_dt = end_dt - timedelta(days=days_back)

  session = requests.Session()
  session.headers.update({
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      ),
      "Accept": "application/json, text/plain, */*",
      "Referer": "https://www.bseindia.com/markets/equity/eqreports/bulknblockdeals?flag=1",
  })

  # Warm up session cookies on BSE reports page
  try:
    session.get(
        "https://www.bseindia.com/markets/equity/eqreports/bulknblockdeals?flag=1",
        timeout=20,
    )
  except Exception:
    pass

  # Try range / batch BSE API query first
  from_str = start_dt.strftime("%Y%m%d")
  to_str = end_dt.strftime("%Y%m%d")

  endpoints = [
      (
          "https://api.bseindia.com/BseIndiaAPI/api/BulkDeal/w",
          {
              "fromdate": from_str,
              "todate": to_str,
              "scripcode": "",
              "segment": "C",
          },
          "BULK",
      ),
      (
          "https://api.bseindia.com/BseIndiaAPI/api/BlockDeal/w",
          {
              "fromdate": from_str,
              "todate": to_str,
              "scripcode": "",
              "segment": "C",
          },
          "BLOCK",
      ),
  ]

  for url, params, dtype in endpoints:
    try:
      resp = session.get(url, params=params, timeout=25)
      if resp.status_code != 200:
        continue
      payload = resp.json()
      rows = (
          payload.get("Table")
          or payload.get("Data")
          or (payload if isinstance(payload, list) else [])
      )
      if rows:
        raw_df = pd.DataFrame(rows)
        norm_df = _normalize(raw_df, "BSE", dtype)
        if not norm_df.empty:
          results.append(norm_df)
    except Exception as exc:
      print(f"[BSE-{dtype}] fetch warning: {exc}")

  return results


def _window_net_map(sub_df: pd.DataFrame) -> dict[str, dict]:
  if sub_df.empty:
    return {}
  agg = sub_df.groupby("symbol", as_index=False).agg(
      net_cr=("net_cr", "sum"),
      net_qty=("net_qty", "sum"),
      buy_cr=("buy_cr", "sum"),
      sell_cr=("sell_cr", "sum"),
      active_days=("deal_date", "nunique"),
  )
  return {
      r.symbol: {
          "buy_cr": round(r.buy_cr, 2),
          "sell_cr": round(r.sell_cr, 2),
          "net_cr": round(r.net_cr, 2),
          "net_qty": int(round(r.net_qty)),
          "active_days": int(r.active_days),
      }
      for r in agg.itertuples(index=False)
  }


def _top_repeat_clients(
    month_stock_df: pd.DataFrame, side: str, limit: int = 3
) -> list[str]:
  side_df = month_stock_df[month_stock_df["side"] == side]
  if side_df.empty:
    return []
  counts = side_df["client_name"].value_counts()
  formatted = []
  for client_name, cnt in counts.head(limit).items():
    if cnt > 1:
      formatted.append(f"{client_name} ({cnt}x in 1M)")
    else:
      formatted.append(client_name)
  return formatted


def _flow_conviction_tag(buy_cr: float, sell_cr: float) -> str:
  if buy_cr > 0 and sell_cr <= 0.10 * buy_cr:
    return "ONE_SIDED_BUY"
  if sell_cr > 0 and buy_cr <= 0.10 * sell_cr:
    return "ONE_SIDED_SELL"
  return "TWO_WAY"


def compute_detailed_net_deals(top_n: int = 50) -> dict:
  frames = []

  # NSE Bulk & Block deals via nselib
  for fetch_fn, dtype in [
      (capital_market.bulk_deal_data, "BULK"),
      (capital_market.block_deals_data, "BLOCK"),
  ]:
    try:
      frames.append(_normalize(fetch_fn(period="1M"), "NSE", dtype))
    except Exception as exc:
      print(f"[NSE-{dtype}] fetch warning: {exc}")

  # BSE Bulk & Block deals
  frames.extend(_fetch_bse_deals_1m(days_back=31))

  valid = [f for f in frames if not f.empty]
  if not valid:
    return {"date": None, "net_buyers": [], "net_sellers": [], "balanced": []}

  df = pd.concat(valid, ignore_index=True)
  latest_date_str = df["deal_date"].max()
  latest_dt = datetime.strptime(latest_date_str, "%Y-%m-%d").date()
  week_start_str = (latest_dt - timedelta(days=7)).strftime("%Y-%m-%d")

  day_df = df[df["deal_date"] == latest_date_str].copy()
  week_df = df[
      (df["deal_date"] >= week_start_str) & (df["deal_date"] <= latest_date_str)
  ].copy()
  month_df = df[df["deal_date"] <= latest_date_str].copy()

  week_map = _window_net_map(week_df)
  month_map = _window_net_map(month_df)

  grouped = day_df.groupby("symbol", as_index=False).agg(
      deal_sources=("source_tag", lambda s: "+".join(sorted(set(s)))),
      buy_cr=("buy_cr", "sum"),
      sell_cr=("sell_cr", "sum"),
      net_cr=("net_cr", "sum"),
      net_qty=("net_qty", "sum"),
  )

  grouped["abs_net"] = grouped["net_cr"].abs()
  grouped = grouped.sort_values("abs_net", ascending=False).head(top_n)

  net_buyers = []
  net_sellers = []
  balanced = []

  for r in grouped.itertuples(index=False):
    w = week_map.get(
        r.symbol,
        {
            "buy_cr": 0.0,
            "sell_cr": 0.0,
            "net_cr": 0.0,
            "net_qty": 0,
            "active_days": 0,
        },
    )
    m = month_map.get(
        r.symbol,
        {
            "buy_cr": 0.0,
            "sell_cr": 0.0,
            "net_cr": 0.0,
            "net_qty": 0,
            "active_days": 0,
        },
    )

    m_stock_df = month_df[month_df["symbol"] == r.symbol]
    repeat_buyers = _top_repeat_clients(m_stock_df, "BUY", limit=3)
    repeat_sellers = _top_repeat_clients(m_stock_df, "SELL", limit=3)
    conviction = _flow_conviction_tag(r.buy_cr, r.sell_cr)

    item = {
        "symbol": r.symbol,
        "deal_sources": r.deal_sources,
        "conviction": conviction,
        "active_days_1w": w
