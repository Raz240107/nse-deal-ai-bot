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
      # Fill any remaining mixed formats with day-first fallback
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
  return df[
      [
          "deal_date",
          "symbol",
          "deal_type",
          "client_name",
          "side",
          "qty",
          "price",
      ]
  ]


def compute_detailed_net_deals(top_n: int = 25) -> dict:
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
    return {"date": None, "stocks": []}

  df = pd.concat(valid, ignore_index=True)
  latest_date = df["deal_date"].max()
  day_df = df[df["deal_date"] == latest_date].copy()

  day_df["val_cr"] = (day_df["qty"] * day_df["price"]) / 1e7
  day_df["buy_cr"] = day_df["val_cr"].where(day_df["side"] == "BUY", 0.0)
  day_df["sell_cr"] = day_df["val_cr"].where(day_df["side"] == "SELL", 0.0)
  day_df["net_cr"] = day_df["buy_cr"] - day_df["sell_cr"]
  day_df["net_qty"] = day_df["qty"].where(
      day_df["side"] == "BUY", -day_df["qty"]
  )

  grouped = day_df.groupby("symbol", as_index=False).agg(
      deal_type=("deal_type", lambda s: "+".join(sorted(set(s)))),
      buy_cr=("buy_cr", "sum"),
      sell_cr=("sell_cr", "sum"),
      net_cr=("net_cr", "sum"),
      net_qty=("net_qty", "sum"),
      key_buyers=(
          "client_name",
          lambda s: list(
              dict.fromkeys(s[day_df.loc[s.index, "side"] == "BUY"])
          )[:3],
      ),
      key_sellers=(
          "client_name",
          lambda s: list(
              dict.fromkeys(s[day_df.loc[s.index, "side"] == "SELL"])
          )[:3],
      ),
  )

  grouped["abs_net"] = grouped["net_cr"].abs()
  grouped = grouped.sort_values("abs_net", ascending=False).head(top_n)

  stocks = []
  for r in grouped.itertuples(index=False):
    if r.net_cr > 0.01:
      flow_bucket = "NET_BUY"
    elif r.net_cr < -0.01:
      flow_bucket = "NET_SELL"
    else:
      flow_bucket = "BALANCED"

    stocks.append({
        "symbol": r.symbol,
        "flow_bucket": flow_bucket,
        "deal_type": r.deal_type,
        "buy_cr": round(r.buy_cr, 2),
        "sell_cr": round(r.sell_cr, 2),
        "net_cr": round(r.net_cr, 2),
        "net_qty": int(round(r.net_qty)),
        "key_buyers": r.key_buyers,
        "key_sellers": r.key_sellers,
    })

  return {"date": latest_date, "stocks": stocks}


def summarize_with_gemini(payload: dict) -> str:
  client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
  prompt = (
      "You are a structured Indian equity market data formatter. Using ONLY "
      "the JSON data below, create a detailed per-stock net buy and sell "
      "report for Telegram.\n\n"
      "Strict Rules:\n"
      "- Never recalculate, round differently, or invent numbers. Copy "
      "buy_cr, sell_cr, net_cr, net_qty, deal_type, key_buyers, and "
      "key_sellers accurately.\n"
      "- Group stocks under three headings: NET BUYERS (flow_bucket == NET_BUY), "
      "NET SELLERS (flow_bucket == NET_SELL), and BALANCED / FLAT "
      "(flow_bucket == BALANCED). Omit any empty group.\n"
      "- For EVERY stock, output a clean block with:\n"
      "  * SYMBOL [deal_type]\n"
      "  * Buy: ₹<buy_cr> Cr | Sell: ₹<sell_cr> Cr | Net: ₹<net_cr> Cr\n"
      "  * Net Qty: <net_qty> shares\n"
      "  * Key Buyers: <comma-separated list or 'None'>\n"
      "  * Key Sellers: <comma-separated list or 'None'>\n"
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
  data = compute_detailed_net_deals(top_n=25)
  if not data["stocks"]:
    send_telegram(
        "NSE Bulk/Block Deals: No deal records found for the latest session."
    )
    return
  summary = summarize_with_gemini(data)
  header = f"NSE Detailed Net Buy/Sell Breakdown ({data['date']})\n\n"
  send_telegram(header + summary)


if __name__ == "__main__":
  main()
