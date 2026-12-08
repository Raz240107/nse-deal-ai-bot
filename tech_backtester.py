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


def fetch_1y_daily_ohlcv(
    symbol: str,
    exchanges: str,
    daily_period: str = "1y",
) -> pd.DataFrame:
  """Fetches 1 year of daily (1D) OHLCV data for a ticker."""
  for tkr in _ticker_candidates(symbol, exchanges):
    try:
      ticker_obj = yf.Ticker(tkr)
      d1 = ticker_obj.history(
          period=daily_period, interval="1d", auto_adjust=True
      )
      if d1 is not None and len(d1) >= 40:
        d1 = d1.copy()
        d1.index = pd.to_datetime(d1.index).tz_localize(None)
        d1 = d1.sort_index()
        d1["session_date"] = d1.index.strftime("%Y-%m-%d")
        return d1
    except Exception:
      continue
  return pd.DataFrame()


def compute_1d_indicators(d1_df: pd.DataFrame) -> pd.DataFrame:
  """Computes 1D RSI(14) for the bearish RSI divergence & rollover exit rule."""
  d = d1_df.copy()
  close = d["Close"]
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


def is_sideways_consolidation(
    df: pd.DataFrame, window: int = 5, max_range_pct: float = 7.0
) -> bool:
  """
  Checks whether the last `window` bars are consolidating sideways
  (bounded price range without a runaway directional trend).
  """
  if df is None or len(df) < window:
    return False
  sub = df.tail(window)
  win_high = float(sub["High"].max())
  win_low = float(sub["Low"].min())
  avg_close = max(float(sub["Close"].mean()), 1e-9)
  range_pct = ((win_high - win_low) / avg_close) * 100.0
  return range_pct <= max_range_pct


def classify_1d_accumulation_distribution(
    daily_slice: pd.DataFrame,
    current_px: float,
    demand_ob_zone: tuple[float, float] | None,
    supply_zone: tuple[float, float] | None,
    prev_1d_high: float | None,
) -> str:
  """
  Classifies 1D market context into 'ACCUMULATION', 'DISTRIBUTION', or 'NEUTRAL':
  - DISTRIBUTION: Price is sideways near a supply zone or recent 1D high.
  - ACCUMULATION: Price is sideways near/in a bullish demand or order-block zone,
    not sitting at a distribution resistance ceiling.
  """
  if daily_slice is None or len(daily_slice) < 5 or current_px <= 0:
    return "NEUTRAL"

  sideways_1d = is_sideways_consolidation(
      daily_slice, window=5, max_range_pct=7.5
  )

  near_supply = False
  if supply_zone is not None:
    s_low, s_high = supply_zone
    near_supply = (current_px >= s_low * 0.97) and (
        current_px <= s_high * 1.02
    )

  near_prev_high = False
  if prev_1d_high is not None and prev_1d_high > 0:
    near_prev_high = current_px >= prev_1d_high * 0.975

  if sideways_1d and (near_supply or near_prev_high):
    return "DISTRIBUTION"

  near_demand = False
  if demand_ob_zone is not None:
    d_low, d_high = demand_ob_zone
    near_demand = (current_px >= d_low * 0.97) and (
        current_px <= d_high * 1.04
    )

  if sideways_1d and near_demand and not near_supply:
    return "ACCUMULATION"

  return "NEUTRAL"


def find_sideways_spike_50pct(
    daily_slice: pd.DataFrame,
    lookback_1d: int = 7,
) -> float | None:
  """
  Identifies a spike occurring within/around a sideways daily phase and returns
  the 50% midpoint price (`spike_low + 0.5 * (spike_high - spike_low)`) of
  the spike candle.
  """
  if daily_slice is None or len(daily_slice) < lookback_1d + 3:
    return None

  sub_d = daily_slice.tail(lookback_1d + 3).reset_index(drop=True)
  pre_sideways = is_sideways_consolidation(
      sub_d.iloc[:-1], window=min(5, len(sub_d) - 1), max_range_pct=8.0
  )
  if not pre_sideways:
    return None

  ranges = (sub_d["High"] - sub_d["Low"]).astype(float)
  vols = (
      sub_d["Volume"].astype(float)
      if "Volume" in sub_d.columns
      else pd.Series(dtype=float)
  )

  for i in range(len(sub_d) - 1, max(1, len(sub_d) - 5), -1):
    base_rng = float(ranges.iloc[:i].mean()) if i > 0 else 0.0
    cur_rng = float(ranges.iloc[i])
    range_spike = base_rng > 0 and cur_rng >= 1.5 * base_rng

    vol_spike = False
    if not vols.empty and i > 0:
      base_vol = float(vols.iloc[:i].mean())
      if base_vol > 0 and float(vols.iloc[i]) >= 1.5 * base_vol:
        vol_spike = True

    if range_spike or vol_spike:
      s_low = float(sub_d.iloc[i]["Low"])
      s_high = float(sub_d.iloc[i]["High"])
      if s_high > s_low > 0:
        return round(s_low + 0.5 * (s_high - s_low), 4)

  return None


def check_all_entry_conditions(
    daily_slice: pd.DataFrame,
    demand_ob_zone: tuple[float, float] | None,
    supply_zone: tuple[float, float] | None,
    prev_1d_high: float | None,
    zone_buffer_pct: float = 1.5,
    spike_50_tol_pct: float = 1.0,
) -> tuple[bool, str, float | None]:
  """
  Entry requires ONLY:
  1. 1D context is ACCUMULATION (not DISTRIBUTION near supply/previous high)
  2. Price is near/inside recent 1D demand zone or bullish order block
  3. Sideways spike identified and current price reaches ~50% (half) of the spike
  """
  if demand_ob_zone is None or daily_slice is None or daily_slice.empty:
    return False, "", None

  d_row = daily_slice.iloc[-1]
  zone_low, zone_high = demand_ob_zone
  px = float(d_row["Close"])
  low_px = float(d_row["Low"])
  high_px = float(d_row["High"])

  regime_1d = classify_1d_accumulation_distribution(
      daily_slice=daily_slice,
      current_px=px,
      demand_ob_zone=demand_ob_zone,
      supply_zone=supply_zone,
      prev_1d_high=prev_1d_high,
  )
  if regime_1d != "ACCUMULATION":
    return False, "", None

  cond_1d_zone = (low_px <= zone_high * (1.0 + zone_buffer_pct / 100.0)) and (
      px >= zone_low * 0.98
  )
  if not cond_1d_zone:
    return False, "", None

  spike_mid_50 = find_sideways_spike_50pct(daily_slice)
  if spike_mid_50 is None or spike_mid_50 <= 0:
    return False, "", None

  tol = spike_mid_50 * (spike_50_tol_pct / 100.0)
  reached_50_spike = (low_px <= spike_mid_50 + tol) and (
      high_px >= spike_mid_50 - tol
  )

  if reached_50_spike:
    return (
        True,
        "ALL_MET:1D_ACCUM_DEMAND_OB+SPIKE_50PCT",
        spike_mid_50,
    )
  return False, "", None


def detect_rsi_divergence_rollover(
    d1_df: pd.DataFrame, idx: int, lookback: int = 14
) -> bool:
  """
  Detects price making a new high above a prior swing high while RSI fails
  to reach its prior peak and begins falling on bar `idx`.
  """
  if idx < lookback + 2:
    return False

  cur = d1_df.iloc[idx]
  prev = d1_df.iloc[idx - 1]
  window = d1_df.iloc[idx - lookback : idx]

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
    d1_df: pd.DataFrame,
    idx: int,
    supply_zone: tuple[float, float] | None,
    prev_1d_high: float | None,
) -> tuple[bool, str, float]:
  """
  ANY single condition triggers immediate exit:
  1. Bearish RSI divergence + rollover
  2. Touches recent 1D supply zone
  3. Touches recent 1D previous high
  """
  cur = d1_df.iloc[idx]
  cur_high = float(cur["High"])
  cur_low = float(cur["Low"])
  cur_close = float(cur["Close"])

  if detect_rsi_divergence_rollover(d1_df, idx):
    return True, "EXIT_1D_RSI_DIVERGENCE", cur_close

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


def simulate_symbol_1y(
    symbol: str,
    rank: int,
    composite_score: float,
    d1_df: pd.DataFrame,
    capital_per_trade: float = 25000.0,
    cost_pct: float = 0.35,
) -> list[dict]:
  """Simulates sequential non-overlapping trades across 1 year of daily (1D) data."""
  ind_d1 = compute_1d_indicators(d1_df).sort_index()
  trades = []
  in_pos = False
  pending_entry = None
  pos = {}

  for i in range(25, len(ind_d1)):
    row = ind_d1.iloc[i]
    dt_str = row["session_date"]
    prior_slice = ind_d1.iloc[:i]
    eval_slice = ind_d1.iloc[: i + 1]

    if pending_entry is not None and not in_pos:
      entry_px = float(row["Open"])
      if entry_px > 0:
        pos = {
            "symbol": symbol,
            "scanner_rank": rank,
            "composite_score": composite_score,
            "entry_time": dt_str,
            "entry_price": round(entry_px, 2),
            "spike_50pct_level": pending_entry.get("spike_50pct"),
            "entry_reason": pending_entry["reason"],
            "hold_days_1d": 0,
        }
        in_pos = True
      pending_entry = None

    if in_pos:
      pos["hold_days_1d"] += 1
      supply_zone = find_latest_bearish_supply_zone(prior_slice)
      prev_1d_high = get_prev_1d_high(prior_slice)
      should_exit, exit_reason, exit_px = check_any_exit_condition(
          d1_df=ind_d1,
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
            "exit_time": dt_str,
            "exit_price": round(exit_px, 2),
            "exit_reason": exit_reason,
            "gross_ret_pct": round(gross_ret, 2),
            "net_ret_pct": round(net_ret, 2),
            "net_pnl_inr": net_pnl,
        })
        in_pos = False
        pos = {}
    else:
      demand_ob = find_latest_bullish_demand_or_ob(prior_slice)
      supply_zone = find_latest_bearish_supply_zone(prior_slice)
      prev_1d_high = get_prev_1d_high(prior_slice)
      entered, reason, spike_50 = check_all_entry_conditions(
          daily_slice=eval_slice,
          demand_ob_zone=demand_ob,
          supply_zone=supply_zone,
          prev_1d_high=prev_1d_high,
      )
      if entered and i < len(ind_d1) - 1:
        pending_entry = {
            "reason": reason,
            "spike_50pct": spike_50,
        }

  return trades


def run_scanner_sequence_backtest(
    top_n_stocks: int | None = 8,
    only_accum: bool = True,
    capital_per_trade: float = 25000.0,
    daily_period: str = "1y",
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
  d1_start_dates = []
  d1_end_dates = []
  total_d1_bars = 0

  for rank, item in enumerate(shortlist, start=1):
    sym = item["symbol"]
    comp = float(item.get("composite_score") or 0.0)
    d1_df = fetch_1y_daily_ohlcv(
        sym, item.get("exchanges", "NSE"), daily_period=daily_period
    )
    if d1_df.empty:
      continue

    total_d1_bars += len(d1_df)
    d1_start_dates.append(str(d1_df["session_date"].iloc[0]))
    d1_end_dates.append(str(d1_df["session_date"].iloc[-1]))

    sym_trades = simulate_symbol_1y(
        symbol=sym,
        rank=rank,
        composite_score=comp,
        d1_df=d1_df,
        capital_per_trade=capital_per_trade,
    )
    all_trades.extend(sym_trades)

    sym_pnl = round(sum(t["net_pnl_inr"] for t in sym_trades), 2)
    sym_wins = sum(1 for t in sym_trades if t["net_pnl_inr"] > 0)
    per_stock.append({
        "rank": rank,
        "symbol": sym,
        "composite_score": comp,
        "d1_bars": len(d1_df),
        "d1_from": str(d1_df["session_date"].iloc[0]),
        "d1_to": str(d1_df["session_date"].iloc[-1]),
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
      "timeframe": "1d",
      "backtest_window": {
          "period": daily_period,
          "from": min(d1_start_dates) if d1_start_dates else None,
          "to": max(d1_end_dates) if d1_end_dates else None,
          "total_1d_bars_evaluated": total_d1_bars,
      },
      "rules": {
          "entry_all": (
              "1D ACCUMULATION regime (excludes sideways near supply/prev high)"
              " + 1D demand/OB zone + sideways spike 50% level"
          ),
          "exit_any": (
              "1D bearish RSI divergence & rollover OR 1D supply zone touch OR"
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
  win_info = report.get("backtest_window") or {}
  trades = report.get("trades", [])
  recent = trades[-5:][::-1]

  lines = [
      f"📊 *1Y (1D) Technical Backtest* ({report.get('scan_session', 'N/A')})",
      (
          f"• 1Y Range: *{win_info.get('from', 'N/A')}* →"
          f" *{win_info.get('to', 'N/A')}* ({win_info.get('total_1d_bars_evaluated', 0)} daily bars)"
      ),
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
