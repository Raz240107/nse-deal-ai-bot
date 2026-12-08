from datetime import datetime
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

SCAN_FILE = Path(os.environ.get("SCAN_LATEST_FILE", "scan_latest.json"))
OUT_REPORT = Path(
    os.environ.get("TECH_BACKTEST_FILE", "tech_backtest_report.json")
)


def _ticker_candidates(symbol: str, exchanges: str) -> list[str]:
  candidates = []
  ex_u = (exchanges or "").upper()
  if "NSE" in ex_u:
    candidates.append(f"{symbol}.NS")
  if "BSE" in ex_u:
    candidates.append(f"{symbol}.BO")
  if not candidates:
    candidates = [f"{symbol}.NS", f"{symbol}.BO"]
  return candidates


def fetch_ohlcv_pair(
    symbol: str,
    exchanges: str,
    daily_period: str = "1y",
    h1_period: str = "6mo",
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Fetches 1D and 1H OHLCV DataFrames for a ticker."""
  for tkr in _ticker_candidates(symbol, exchanges):
    try:
      ticker_obj = yf.Ticker(tkr)
      d1 = ticker_obj.history(
          period=daily_period, interval="1d", auto_adjust=True
      )
      h1 = ticker_obj.history(
          period=h1_period, interval="1h", auto_adjust=True
      )
      if d1 is not None and h1 is not None and len(d1) >= 40 and len(h1) >= 60:
        d1 = d1.copy()
        h1 = h1.copy()
        d1.index = pd.to_datetime(d1.index).tz_localize(None)
        h1.index = pd.to_datetime(h1.index).tz_localize(None)
        d1["session_date"] = d1.index.strftime("%Y-%m-%d")
        h1["session_date"] = h1.index.strftime("%Y-%m-%d")
        return d1, h1
    except Exception:
      continue
  return pd.DataFrame(), pd.DataFrame()


def compute_1h_indicators(h1_df: pd.DataFrame) -> pd.DataFrame:
  """Computes 1H EMA(9), EMA(21), and RSI(14)."""
  d = h1_df.copy()
  close = d["Close"]
  d["ema9"] = close.ewm(span=9, adjust=False).mean()
  d["ema21"] = close.ewm(span=21, adjust=False).mean()

  delta = close.diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, np.nan)
  d["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
  return d


def find_latest_bullish_demand_or_ob(
    daily_slice: pd.DataFrame, lookback: int = 25
) -> tuple[float, float] | None:
  """
  Finds a recent 1D bullish demand / order-block zone (bearish/base candle
  followed by a strong bullish impulse candle) within `daily_slice`.
  """
  if daily_slice is None or len(daily_slice) < 3:
    return None
  sub = daily_slice.tail(lookback).reset_index(drop=True)
  for i in range(len(sub) - 2, -1, -1):
    c = sub.iloc[i]
    nxt = sub.iloc[i + 1]
    is_base_or_bearish = float(c["Close"]) <= float(c["Open"])
    impulse_gain = (float(nxt["Close"]) - float(nxt["Open"])) / max(
        float(nxt["Open"]), 1e-9
    )
    if is_base_or_bearish and impulse_gain >= 0.025:
      zone_low = float(c["Low"])
      zone_high = float(max(float(c["Open"]), float(c["Close"])))
      if zone_high >= zone_low > 0:
        return zone_low, zone_high
  return None


def find_latest_bearish_supply_zone(
    daily_slice: pd.DataFrame, lookback: int = 30
) -> tuple[float, float] | None:
  """Finds a recent 1D supply zone (candle/base before a notable drop)."""
  if daily_slice is None or len(daily_slice) < 3:
    return None
  sub = daily_slice.tail(lookback).reset_index(drop=True)
  for i in range(len(sub) - 2, -1, -1):
    c = sub.iloc[i]
    nxt = sub.iloc[i + 1]
    drop_pct = (float(nxt["Close"]) - float(nxt["Open"])) / max(
        float(nxt["Open"]), 1e-9
    )
    if drop_pct <= -0.025:
      zone_low = float(min(float(c["Open"]), float(c["Close"])))
      zone_high = float(c["High"])
      if zone_high >= zone_low > 0:
        return zone_low, zone_high
  return None


def get_prev_1d_high(
    daily_slice: pd.DataFrame, high_lookback: int = 15
) -> float | None:
  """Returns the recent 1D swing/session high prior to current evaluation."""
  if daily_slice is None or daily_slice.empty:
    return None
  val = float(daily_slice["High"].tail(high_lookback).max())
  return val if val > 0 else None


def check_all_entry_conditions(
    h1_row: pd.Series,
    demand_ob_zone: tuple[float, float] | None,
    zone_buffer_pct: float = 1.5,
) -> tuple[bool, str]:
  """
  ALL conditions must be True for entry:
  1. 1D price is near/inside recent demand zone or bullish order block
  2. 1H RSI(14) > 50
  3. 1H EMA(9) > EMA(21)
  """
  if demand_ob_zone is None:
    return False, ""

  zone_low, zone_high = demand_ob_zone
  px = float(h1_row["Close"])
  low_px = float(h1_row["Low"])
  rsi_val = float(h1_row["rsi14"])
  ema9_val = float(h1_row["ema9"])
  ema21_val = float(h1_row["ema21"])

  cond_1d_zone = (low_px <= zone_high * (1.0 + zone_buffer_pct / 100.0)) and (
      px >= zone_low * 0.985
  )
  cond_1h_rsi = rsi_val > 50.0
  cond_1h_ema = ema9_val > ema21_val

  if cond_1d_zone and cond_1h_rsi and cond_1h_ema:
    return True, "ALL_MET:1D_DEMAND_OB+1H_RSI>50+1H_EMA9>EMA21"
  return False, ""


def detect_1h_rsi_divergence_rollover(
    h1_df: pd.DataFrame, idx: int, lookback: int = 14
) -> bool:
  """
  Detects 1H price making a new high above a prior swing high while RSI fails
  to reach its prior peak and begins falling on bar `idx`.
  """
  if idx < lookback + 2:
    return False

  cur = h1_df.iloc[idx]
  prev = h1_df.iloc[idx - 1]
  window = h1_df.iloc[idx - lookback : idx]

  prior_high = float(window["High"].max())
  prior_high_pos = int(np.argmax(window["High"].to_numpy()))
  prior_rsi_at_high = float(window.iloc[prior_high_pos]["rsi14"])

  broke_prior_high = float(cur["High"]) > prior_high
  rsi_below_prior_peak = float(cur["rsi14"]) < prior_rsi_at_high
  rsi_rolling_over = float(cur["rsi14"]) < float(prev["rsi14"])

  return bool(
      broke_prior_high and rsi_below_prior_peak and rsi_rolling_over
  )


def check_any_exit_condition(
    h1_df: pd.DataFrame,
    idx: int,
    supply_zone: tuple[float, float] | None,
    prev_1d_high: float | None,
) -> tuple[bool, str, float]:
  """
  ANY single condition triggers immediate exit:
  1. 1H bearish RSI divergence + rollover
  2. Touches recent 1D supply zone
  3. Touches recent 1D previous high
  """
  cur = h1_df.iloc[idx]
  cur_high = float(cur["High"])
  cur_low = float(cur["Low"])
  cur_close = float(cur["Close"])

  if detect_1h_rsi_divergence_rollover(h1_df, idx):
    return True, "EXIT_1H_RSI_DIVERGENCE", cur_close

  if supply_zone is not None:
    s_low, s_high = supply_zone
    if cur_high >= s_low and cur_low <= s_high:
      fill_px = max(s_low, min(cur_high, cur_close))
      return True, "EXIT_1D_SUPPLY_ZONE", float(fill_px)

  if prev_1d_high is not None and prev_1d_high > 0:
    if cur_high >= prev_1d_high:
      fill_px = max(prev_1d_high, cur_close)
      return True, "EXIT_1D_PREV_HIGH", float(fill_px)

  return False, "", cur_close


def simulate_symbol_mtf(
    symbol: str,
    rank: int,
    composite_score: float,
    d1_df: pd.DataFrame,
    h1_df: pd.DataFrame,
    capital_per_trade: float = 25000.0,
    cost_pct: float = 0.35,
) -> list[dict]:
  """Simulates sequential non-overlapping trades on 1H bars."""
  ind_h1 = compute_1h_indicators(h1_df)
  d1_sorted = d1_df.sort_index()
  d1_dates = d1_sorted["session_date"].tolist()
  date_to_pos = {d: i for i, d in enumerate(d1_dates)}

  trades = []
  in_pos = False
  pending_entry = None
  pos = {}

  for i in range(25, len(ind_h1)):
    row = ind_h1.iloc[i]
    ts_str = ind_h1.index[i].strftime("%Y-%m-%d %H:%M")
    sess_date = row["session_date"]

    d1_pos = date_to_pos.get(sess_date)
    if d1_pos is None:
      prior_dates = [d for d in d1_dates if d < sess_date]
      d1_slice = (
          d1_sorted[d1_sorted["session_date"].isin(prior_dates)]
          if prior_dates
          else pd.DataFrame()
      )
    else:
      d1_slice = d1_sorted.iloc[:d1_pos]

    if pending_entry is not None and not in_pos:
      entry_px = float(row["Open"])
      if entry_px > 0:
        pos = {
            "symbol": symbol,
            "scanner_rank": rank,
            "composite_score": composite_score,
            "entry_time": ts_str,
            "entry_price": round(entry_px, 2),
            "entry_reason": pending_entry["reason"],
            "entry_rsi_1h": round(float(pending_entry["rsi14"]), 1),
            "hold_bars_1h": 0,
        }
        in_pos = True
      pending_entry = None

    if in_pos:
      pos["hold_bars_1h"] += 1
      supply_zone = find_latest_bearish_supply_zone(d1_slice)
      prev_1d_high = get_prev_1d_high(d1_slice)
      should_exit, exit_reason, exit_px = check_any_exit_condition(
          h1_df=ind_h1,
          idx=i,
          supply_zone=supply_zone,
          prev_1d_high=prev_1d_high,
      )
      if should_exit and exit_px > 0:
        gross_ret = (
            (exit_px - pos["entry_price"]) / pos["entry_price"]
        ) * 100.0
        net_ret = gross_ret - cost_pct
        net_pnl = round(capital_per_trade * (net_ret / 100.0), 2)
        trades.append({
            **pos,
            "exit_time": ts_str,
            "exit_price": round(exit_px, 2),
            "exit_reason": exit_reason,
            "gross_ret_pct": round(gross_ret, 2),
            "net_ret_pct": round(net_ret, 2),
            "net_pnl_inr": net_pnl,
        })
        in_pos = False
        pos = {}
    else:
      demand_ob = find_latest_bullish_demand_or_ob(d1_slice)
      entered, reason = check_all_entry_conditions(row, demand_ob)
      if entered and i < len(ind_h1) - 1:
        pending_entry = {
            "reason": reason,
            "rsi14": row["rsi14"],
        }

  return trades


def run_scanner_sequence_backtest(
    top_n_stocks: int | None = 8,
    only_accum: bool = True,
    capital_per_trade: float = 25000.0,
) -> dict:
  if not SCAN_FILE.exists():
    raise FileNotFoundError(f"Missing {SCAN_FILE}")

  scan = json.loads(SCAN_FILE.read_text(encoding="utf-8"))
  stocks = scan.get("stocks") or []

  stocks_sorted = sorted(
      stocks,
      key=lambda x: float(
          x.get("composite_score") or x.get("delivery_rank_score") or 0.0
      ),
      reverse=True,
  )

  if only_accum:
    stocks_sorted = [
        s
        for s in stocks_sorted
        if (s.get("flow_signals") or {}).get("signal_1m") == "ACCUMULATION"
        or (s.get("flow_signals") or {}).get("signal_1w") == "ACCUMULATION"
    ]

  shortlist = (
      stocks_sorted if top_n_stocks is None else stocks_sorted[:top_n_stocks]
  )
  all_trades = []
  per_stock = []

  for rank, item in enumerate(shortlist, start=1):
    sym = item["symbol"]
    comp = float(item.get("composite_score") or 0.0)
    d1_df, h1_df = fetch_ohlcv_pair(sym, item.get("exchanges", "NSE"))
    if d1_df.empty or h1_df.empty:
      continue

    sym_trades = simulate_symbol_mtf(
        symbol=sym,
        rank=rank,
        composite_score=comp,
        d1_df=d1_df,
        h1_df=h1_df,
        capital_per_trade=capital_per_trade,
    )
    all_trades.extend(sym_trades)

    sym_pnl = round(sum(t["net_pnl_inr"] for t in sym_trades), 2)
    sym_wins = sum(1 for t in sym_trades if t["net_pnl_inr"] > 0)
    per_stock.append({
        "rank": rank,
        "symbol": sym,
        "composite_score": comp,
        "trades": len(sym_trades),
        "wins": sym_wins,
        "win_rate_pct": (
            round((sym_wins / len(sym_trades)) * 100.0, 1) if sym_trades else 0.0
        ),
        "net_pnl_inr": sym_pnl,
    })
    time.sleep(0.15)

  all_trades.sort(key=lambda t: (t["exit_time"], t["scanner_rank"]))
  wins = [t for t in all_trades if t["net_pnl_inr"] > 0]
  total_pnl = round(sum(t["net_pnl_inr"] for t in all_trades), 2)

  report = {
      "generated_at": datetime.now().isoformat(),
      "scan_session": scan.get("date"),
      "rules": {
          "entry_all": (
              "1D near/in bullish demand/order-block AND 1H RSI(14) > 50 AND 1H"
              " EMA(9) > EMA(21)"
          ),
          "exit_any": (
              "1H bearish RSI divergence & rollover OR 1D supply zone touch OR"
              " 1D previous high touch"
          ),
      },
      "stocks_evaluated": len(per_stock),
      "capital_per_trade_inr": capital_per_trade,
      "summary": {
          "total_trades": len(all_trades),
          "winning_trades": len(wins),
          "losing_trades": len(all_trades) - len(wins),
          "win_rate_pct": (
              round((len(wins) / len(all_trades)) * 100.0, 1)
              if all_trades
              else 0.0
          ),
          "avg_net_ret_pct": (
              round(
                  sum(t["net_ret_pct"] for t in all_trades) / len(all_trades), 2
              )
              if all_trades
              else 0.0
          ),
          "total_net_pnl_inr": total_pnl,
      },
      "by_stock_sequence": per_stock,
      "trades": all_trades,
  }
  OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
  return report


def send_backtest_telegram(report: dict) -> bool:
  token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
  chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
  if not token or not chat_id:
    print("Telegram credentials not set; skipping Telegram alert.")
    return False

  s = report.get("summary", {})
  trades = report.get("trades", [])
  recent = trades[-5:][::-1]

  lines = [
      f"📊 *MTF Technical Backtest* ({report.get('scan_session', 'N/A')})",
      f"• Stocks Evaluated: *{report.get('stocks_evaluated', 0)}*",
      (
          f"• Trades: *{s.get('total_trades', 0)}* ({s.get('winning_trades', 0)}W"
          f" / {s.get('losing_trades', 0)}L)"
      ),
      f"• Win Rate: *{s.get('win_rate_pct', 0)}%*",
      f"• Avg Net Return: *{s.get('avg_net_ret_pct', 0)}%*",
      f"• Total Net P&L: *₹{s.get('total_net_pnl_inr', 0):,.2f}*",
  ]

  if recent:
    lines.append("\n*Recent Closed Trades:*")
    for t in recent:
      sign = "+" if t["net_pnl_inr"] >= 0 else ""
      lines.append(
          f"• `{t['symbol']}` (#{t['scanner_rank']}): {sign}₹{t['net_pnl_inr']}"
          f" ({sign}{t['net_ret_pct']}%) — `{t['exit_reason']}`"
      )

  url = f"https://api.telegram.org/bot{token}/sendMessage"
  try:
    resp = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": "\n".join(lines),
            "parse_mode": "Markdown",
        },
        timeout=15,
    )
    return resp.ok
  except Exception as exc:
    print(f"Telegram send error: {exc}")
    return False


if __name__ == "__main__":
  raw_top_n = int(os.environ.get("BACKTEST_TOP_N", "8"))
  top_n = None if raw_top_n <= 0 else raw_top_n
  only_accum_flag = (
      os.environ.get("BACKTEST_ONLY_ACCUM", "true").strip().lower()
      in ("1", "true", "yes")
  )
  rep = run_scanner_sequence_backtest(
      top_n_stocks=top_n,
      only_accum=only_accum_flag,
  )
  print(f"Stocks evaluated: {rep['stocks_evaluated']}")
  print(json.dumps(rep["summary"], indent=2))
  send_backtest_telegram(rep)
