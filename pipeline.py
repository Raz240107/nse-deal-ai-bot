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
      rem = parsed.isna()
      if rem.any():
        parsed.loc[rem] = pd.to_datetime(
            cleaned.loc[rem], dayfirst=True, errors="coerce"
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
  if not {"deal_date", "symbol", "client_name", "side", "qty", "price"}.issubset(
      df.columns
  ):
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
      "Referer": (
          "https://www.bseindia.com/markets/equity/eqreports/bulknblockdeals?flag=1"
      ),
  })
  try:
    session.get(
        "https://www.bseindia.com/markets/equity/eqreports/bulknblockdeals?flag=1",
        timeout=20,
    )
  except Exception:
    pass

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
        print(f"[BSE-{dtype}] HTTP {resp.status_code}")
        continue
      payload = resp.json()
      rows = (
          payload.get("Table")
          or payload.get("Data")
          or (payload if isinstance(payload, list) else [])
      )
      if rows:
        norm_df = _normalize(pd.DataFrame(rows), "BSE", dtype)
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
  return [
      f"{client} ({cnt}x in 1M)" if cnt > 1 else client
      for client, cnt in counts.head(limit).items()
  ]


def _flow_conviction_tag(buy_cr: float, sell_cr: float) -> str:
  if buy_cr > 0 and sell_cr <= 0.10 * buy_cr:
    return "ONE_SIDED_BUY"
  if sell_cr > 0 and buy_cr <= 0.10 * sell_cr:
    return "ONE_SIDED_SELL"
  return "TWO_WAY"


def compute_detailed_net_deals(top_n: int = 50) -> dict:
  frames = []
  for fetch_fn, dtype in [
      (capital_market.bulk_deal_data, "BULK"),
      (capital_market.block_deals_data, "BLOCK"),
  ]:
    try:
      norm = _normalize(fetch_fn(period="1M"), "NSE", dtype)
      print(f"[NSE-{dtype}] rows normalized: {len(norm)}")
      frames.append(norm)
    except Exception as exc:
      print(f"[NSE-{dtype}] fetch warning: {exc}")

  bse_frames = _fetch_bse_deals_1m(days_back=31)
  print(f"[BSE] frames collected: {len(bse_frames)}")
  frames.extend(bse_frames)

  valid = [f for f in frames if not f.empty]
  if not valid:
    return {
        "date": None,
        "week_from": None,
        "net_buyers": [],
        "net_sellers": [],
        "balanced": [],
    }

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

  empty_win = {
      "buy_cr": 0.0,
      "sell_cr": 0.0,
      "net_cr": 0.0,
      "net_qty": 0,
      "active_days": 0,
  }
  net_buyers, net_sellers, balanced = [], [], []

  for r in grouped.itertuples(index=False):
    w = week_map.get(r.symbol, empty_win)
    m = month_map.get(r.symbol, empty_win)
    m_stock_df = month_df[month_df["symbol"] == r.symbol]

    item = {
        "symbol": r.symbol,
        "deal_sources": r.deal_sources,
        "conviction": _flow_conviction_tag(r.buy_cr, r.sell_cr),
        "active_days_1w": w["active_days"],
        "active_days_1m": m["active_days"],
        "today": {
            "buy_cr": round(r.buy_cr, 2),
            "sell_cr": round(r.sell_cr, 2),
            "net_cr": round(r.net_cr, 2),
            "net_qty": int(round(r.net_qty)),
        },
        "week_7d": {"net_cr": w["net_cr"], "net_qty": w["net_qty"]},
        "month_1m": {"net_cr": m["net_cr"], "net_qty": m["net_qty"]},
        "key_buyers_1m": _top_repeat_clients(m_stock_df, "BUY", limit=3),
        "key_sellers_1m": _top_repeat_clients(m_stock_df, "SELL", limit=3),
    }

    if r.net_cr > 0.01:
      net_buyers.append(item)
    elif r.net_cr < -0.01:
      net_sellers.append(item)
    else:
      balanced.append(item)

  net_buyers.sort(key=lambda x: x["today"]["net_cr"], reverse=True)
  net_sellers.sort(key=lambda x: x["today"]["sell_cr"], reverse=True)
  balanced.sort(key=lambda x: x["today"]["buy_cr"], reverse=True)

  return {
      "date": latest_date_str,
      "week_from": week_start_str,
      "net_buyers": net_buyers,
      "net_sellers": net_sellers,
      "balanced": balanced,
  }


def summarize_with_gemini(payload: dict) -> str:
  client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
  prompt = (
      "You are a structured Indian equity market data formatter for a swing "
      "trader. Using ONLY the JSON data below, create a detailed per-stock "
      "net buy and sell report for Telegram.\n\n"
      "Strict Rules:\n"
      "- Keep the EXACT stock order given in net_buyers, net_sellers, and "
      "balanced arrays (already sorted in descending order).\n"
      "- Never recalculate, round differently, or invent numbers. Copy all "
      "today, week_7d, month_1m, active_days_1w, active_days_1m, "
      "deal_sources, conviction, key_buyers_1m, and key_sellers_1m values "
      "accurately.\n"
      "- Group under NET BUYERS, NET SELLERS, and BALANCED / FLAT (omit empty "
      "sections).\n"
      "- For EVERY stock, output:\n"
      "  * SYMBOL [deal_sources | conviction | Days: 1W=<active_days_1w>, "
      "1M=<active_days_1m>]\n"
      "  * Today: Buy ₹<today.buy_cr> Cr | Sell ₹<today.sell_cr> Cr | Net "
      "₹<today.net_cr> Cr (<today.net_qty> sh)\n"
      "  * 1W Net: ₹<week_7d.net_cr> Cr (<week_7d.net_qty> sh) | 1M Net: "
      "₹<month_1m.net_cr> Cr (<month_1m.net_qty> sh)\n"
      "  * 1M Buyers: <comma-separated key_buyers_1m or 'None'> | 1M Sellers: "
      "<comma-separated key_sellers_1m or 'None'>\n"
      "- Keep plain/clean text readable on mobile Telegram.\n\n"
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
          print(f"Formatted report using model: {model_name}")
          return text
      except errors.ServerError as exc:
        last_err = exc
        print(f"[Gemini] {model_name} attempt {attempt + 1} ({exc.code}): {exc}")
        if exc.code == 503 and attempt < 2:
          time.sleep(2 * (attempt + 1))
          continue
        break
      except Exception as exc:
        last_err = exc
        print(f"[Gemini] {model_name} attempt {attempt + 1} error: {exc}")
        break

  raise RuntimeError(
      f"All Gemini models failed after retries. Last error: {last_err}"
  )


def send_telegram(text: str):
  token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
  chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
  if not token or not chat_id:
    raise RuntimeError(
        "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in environment."
    )

  url = f"https://api.telegram.org/bot{token}/sendMessage"
  for idx, i in enumerate(range(0, len(text), 4000), start=1):
    chunk = text[i : i + 4000]
    r = requests.post(
        url, json={"chat_id": chat_id, "text": chunk}, timeout=30
    )
    if not r.ok:
      raise RuntimeError(
          f"Telegram chunk {idx} failed (HTTP {r.status_code}): {r.text}"
      )
    print(f"Telegram chunk {idx} delivered.")


def main():
  data = compute_detailed_net_deals(top_n=50)
  total = (
      len(data["net_buyers"])
      + len(data["net_sellers"])
      + len(data["balanced"])
  )
  print(
      f"Session: {data['date']} | Stocks: {total} "
      f"(Buyers={len(data['net_buyers'])}, Sellers={len(data['net_sellers'])},"
      f" Balanced={len(data['balanced'])})"
  )

  if total == 0:
    send_telegram(
        "NSE/BSE Bulk & Block Deals: No deal records found for the latest"
        " session."
    )
    return

  summary = summarize_with_gemini(data)
  header = (
      "NSE + BSE Swing Deal Footprint"
      f" (Session: {data['date']} | 1W since {data['week_from']} | 1M | Top 50)\n\n"
  )
  send_telegram(header + summary)


if __name__ == "__main__":
  main()
