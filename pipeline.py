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


def _normalize(raw_df: pd.DataFrame, deal_type: str) -> pd.DataFrame:
  if raw_df is None or raw_df.empty:
    return pd.DataFrame()

  df = raw_df.copy()
  rename_map = {}
  for col in df.columns:
    c = col.strip().lower()
    if "date" in c:
      rename_map[col] = "deal_date"
    elif "symbol" in c:
      rename_map[col] = "symbol"
    elif "client" in c:
      rename_map[col] = "client_name"
    elif any(k in c for k in ("buy", "sell", "type", "action")):
      rename_map[col] = "side"
    elif "qty" in c or "quantity" in c:
      rename_map[col] = "qty"
    elif "price" in c or "rate" in c:
      rename_map[col] = "price"

  df = df.rename(columns=rename_map)
  required = {"deal_date", "symbol", "client_name", "side", "qty", "price"}
  if not required.issubset(df.columns):
    return pd.DataFrame()

  df["deal_date"] = _parse_deal_dates(df["deal_date"])
  df = df.dropna(subset=["deal_date", "symbol"])

  df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
  df["deal_type"] = deal_type
  df["client_name"] = (
      df["client_name"].astype(str).str.split().str.join(" ").str.upper()
  )
  df["side"] = (
      df["side"]
      .astype(str)
      .str.strip()
      .str.upper()
      .map(lambda x: "BUY" if "BUY" in x else ("SELL" if "SELL" in x else x))
  )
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
      "deal_type",
      "client_name",
      "side",
      "qty",
      "price",
      "buy_cr",
      "sell_cr",
      "net_cr",
      "net_qty",
  ]]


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


def compute_detailed_net_deals(top_n: int = 20) -> dict:
  frames = []
  for fetch_fn, dtype in [
      (capital_market.bulk_deal_data, "BULK"),
      (capital_market.block_deals_data, "BLOCK"),
  ]:
    try:
      frames.append(_normalize(fetch_fn(period="1M"), dtype))
    except Exception as exc:
      print(f"[{dtype}] fetch warning: {exc}")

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
      deal_type=("deal_type", lambda s: "+".join(sorted(set(s)))),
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
        "deal_type": r.deal_type,
        "conviction": conviction,
        "active_days_1w": w["active_days"],
        "active_days_1m": m["active_days"],
        "today": {
            "buy_cr": round(r.buy_cr, 2),
            "sell_cr": round(r.sell_cr, 2),
            "net_cr": round(r.net_cr, 2),
            "net_qty": int(round(r.net_qty)),
        },
        "week_7d": {
            "net_cr": w["net_cr"],
            "net_qty": w["net_qty"],
        },
        "month_1m": {
            "net_cr": m["net_cr"],
            "net_qty": m["net_qty"],
        },
        "key_buyers_1m": repeat_buyers,
        "key_sellers_1m": repeat_sellers,
    }

    if r.net_cr > 0.01:
      net_buyers.append(item)
    elif r.net_cr < -0.01:
      net_sellers.append(item)
    else:
      balanced.append(item)

  # Descending order: highest net buying first; highest sell value first for sellers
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
      "today, week_7d, month_1m, active_days_1w, active_days_1m, deal_type, "
      "conviction, key_buyers_1m, and key_sellers_1m values accurately.\n"
      "- Group under NET BUYERS, NET SELLERS, and BALANCED / FLAT (omit empty "
      "sections).\n"
      "- For EVERY stock, output:\n"
      "  * SYMBOL [deal_type | conviction | Days: 1W=<active_days_1w>, "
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
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        text = (resp.text or "").strip()
        if text:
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

  raise RuntimeError(
      f"All Gemini models failed after retries. Last error: {last_err}"
  )


def send_telegram(text: str):
  token = os.environ["TELEGRAM_BOT_TOKEN"]
  chat_id = os.environ["TELEGRAM_CHAT_ID"]
  url = f"https://api.telegram.org/bot{token}/sendMessage"
  for i in range(0, len(text), 4000):
    chunk = text[i : i + 4000]
    r = requests.post(
        url, json={"chat_id": chat_id, "text": chunk}, timeout=30
    )
    r.raise_for_status()


def main():
  data = compute_detailed_net_deals(top_n=20)
  if not (data["net_buyers"] or data["net_sellers"] or data["balanced"]):
    send_telegram(
        "NSE Bulk/Block Deals: No deal records found for the latest session."
    )
    return
  summary = summarize_with_gemini(data)
  header = f"NSE Swing Deal Footprint (Session: {data['date']} | 1W since {data['week_from']} | 1M)\n\n"
  send_telegram(header + summary)


if __name__ == "__main__":
  main()
