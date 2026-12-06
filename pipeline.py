from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import time

from google import genai
from google.genai import errors
from nselib import capital_market
import pandas as pd
import requests

try:
  import yfinance as yf
except ImportError:
  yf = None

CACHE_FILE = Path(os.environ.get("METADATA_CACHE_FILE", "metadata_cache.json"))
CACHE_TTL_DAYS = int(os.environ.get("METADATA_CACHE_TTL_DAYS", "14"))
SHP_HISTORY_FILE = Path(
    os.environ.get("SHAREHOLDING_HISTORY_FILE", "shareholding_history.json")
)
PROFILE_SCHEMA_VERSION = "screener_v3_grounded"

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

PLACEHOLDER_STRINGS = {
    "",
    "not available yet.",
    "not available yet",
    "not specified.",
    "not specified",
    "n/a",
    "na",
    "none",
}


def _is_placeholder(val: str | None) -> bool:
  return str(val or "").strip().lower() in PLACEHOLDER_STRINGS


def _clean_num(series: pd.Series) -> pd.Series:
  return pd.to_numeric(
      series.astype(str).str.replace(",", "", regex=False).str.strip(),
      errors="coerce",
  ).fillna(0.0)


def _safe_float(val, default=None):
  if val is None:
    return default
  try:
    cleaned = str(val).replace("%", "").replace(",", "").strip()
    if cleaned.lower() in {"na", "n/a", "none", "null", ""}:
      return default
    f = float(cleaned)
    if pd.isna(f) or f in (float("inf"), float("-inf")):
      return default
    return f
  except Exception:
    return default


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


def _candle_color(ret_pct: float) -> str:
  if ret_pct > 0:
    return "Green Candle"
  if ret_pct < 0:
    return "Red Candle"
  return "Flat Candle"


def _fetch_nse_cap_tiers() -> dict[str, str]:
  """Maps NSE equity symbols to Large / Mid / Small Cap using official index constituent lists."""
  cap_map: dict[str, str] = {}

  def _extract_symbols(df: pd.DataFrame | None) -> list[str]:
    if df is None or df.empty:
      return []
    for col in ("Symbol", "SYMBOL", "symbol"):
      if col in df.columns:
        return [
            str(s).strip().upper()
            for s in df[col].dropna().tolist()
            if str(s).strip()
        ]
    return []

  tier_loaders = [
      ("Large Cap", capital_market.nifty50_equity_list),
      ("Large Cap", capital_market.niftynext50_equity_list),
      ("Mid Cap", capital_market.niftymidcap150_equity_list),
      ("Small Cap", capital_market.niftysmallcap250_equity_list),
  ]

  for tier, loader_fn in tier_loaders:
    try:
      for sym in _extract_symbols(loader_fn()):
        if sym and sym != "NIFTY 50" and sym not in cap_map:
          cap_map[sym] = tier
    except Exception as exc:
      print(f"[CapTier] warning loading {tier} list: {exc}")

  return cap_map


def _resolve_cap_category(
    symbol: str, mcap_cr: float | None, index_cap_map: dict[str, str]
) -> tuple[str, str]:
  sym_u = (symbol or "").strip().upper()
  if sym_u in index_cap_map:
    return index_cap_map[sym_u], "NSE_INDEX"

  if mcap_cr is not None and mcap_cr > 0:
    if mcap_cr >= 20000.0:
      return "Large Cap", "YFINANCE_MCAP"
    if mcap_cr >= 5000.0:
      return "Mid Cap", "YFINANCE_MCAP"
    return "Small Cap", "YFINANCE_MCAP"

  return "Unclassified", "UNCLASSIFIED"


def _compute_flow_signals(
    deliv_pct_1w: float,
    deliv_pct_1m: float,
    avg_deliv_pct_20d: float,
    ret_1w: float,
    ret_1m: float,
    spike_ratio: float,
    deliv_cr_1w: float,
    deliv_cr_1m: float,
) -> dict:
  pct_above_20d_1m = deliv_pct_1m - avg_deliv_pct_20d
  m_delivery_strength = max(0.0, min((deliv_pct_1m - 35.0) / 35.0, 1.5))
  m_value_factor = min(deliv_cr_1m / 250.0, 2.0)

  if ret_1m >= -3.0 and (deliv_pct_1m >= 50.0 or pct_above_20d_1m >= 3.0):
    price_align_1m = 1.15 if -3.0 <= ret_1m <= 12.0 else 0.95
    score_1m = round(
        (m_delivery_strength * 40.0 + m_value_factor * 25.0) * price_align_1m, 1
    )
    signal_1m = "ACCUMULATION"
  elif ret_1m <= -4.0 and deliv_pct_1m >= 45.0:
    dist_severity = min(abs(ret_1m) / 10.0, 2.0)
    score_1m = round(
        -(m_delivery_strength * 35.0 + dist_severity * 30.0), 1
    )
    signal_1m = "DISTRIBUTION"
  else:
    score_1m = round((pct_above_20d_1m * 1.5) + (ret_1m * 1.2), 1)
    signal_1m = "NEUTRAL"

  pct_above_20d_1w = deliv_pct_1w - avg_deliv_pct_20d
  w_delivery_strength = max(0.0, min((deliv_pct_1w - 35.0) / 35.0, 1.5))
  w_value_factor = min(deliv_cr_1w / 80.0, 2.0)
  w_spike_factor = max(0.7, min(spike_ratio, 2.5))

  if ret_1w >= -1.5 and (
      deliv_pct_1w >= 50.0 or pct_above_20d_1w >= 4.0 or spike_ratio >= 1.5
  ):
    price_align_1w = 1.2 if ret_1w > 0 else 1.0
    score_1w = round(
        (
            w_delivery_strength * 35.0
            + w_value_factor * 25.0
            + max(0.0, pct_above_20d_1w) * 1.5
        )
        * price_align_1w
        * (0.85 + 0.15 * w_spike_factor),
        1,
    )
    signal_1w = "ACCUMULATION"
  elif ret_1w <= -2.5 and (deliv_pct_1w >= 45.0 or pct_above_20d_1w >= 2.0):
    dist_severity_1w = min(abs(ret_1w) / 6.0, 2.0)
    score_1w = round(
        -(w_delivery_strength * 35.0 + dist_severity_1w * 30.0), 1
    )
    signal_1w = "DISTRIBUTION"
  else:
    score_1w = round((pct_above_20d_1w * 1.8) + (ret_1w * 2.0), 1)
    signal_1w = "NEUTRAL"

  return {
      "signal_1m": signal_1m,
      "score_1m": score_1m,
      "signal_1w": signal_1w,
      "score_1w": score_1w,
  }


def _fetch_nse_delivery_history(days_back: int = 35) -> pd.DataFrame:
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
        elif (
            "TTL_TRD_QNTY" in c
            or ("TOTAL" in c and "QTY" in c)
            or c == "TOTTRDQTY"
        ):
          rename_map[col] = "traded_qty"
        elif (
            "DELIV_QTY" in c or ("DELIV" in c and "QTY" in c) or c == "DLVRYQTY"
        ):
          rename_map[col] = "deliv_qty"
        elif "DELIV_PER" in c or ("% DLY" in c) or ("DELIV" in c and "%" in c):
          rename_map[col] = "deliv_pct"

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
          (
              (df["close_price"] - df["prev_close"])
              / df["prev_close"].replace(0, pd.NA)
          )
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
        tag = (
            "MF/FII/Inst"
            if r.client_bucket == "INSTITUTION_MF_FII"
            else "BigPlayer"
        )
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


def _load_cache() -> dict:
  if not CACHE_FILE.exists():
    return {}
  try:
    return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
  except Exception:
    return {}


def _save_cache(cache_data: dict):
  try:
    CACHE_FILE.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
  except Exception as exc:
    print(f"[Cache] warning: could not save metadata cache: {exc}")


def _load_shp_history() -> dict:
  if not SHP_HISTORY_FILE.exists():
    return {}
  try:
    return json.loads(SHP_HISTORY_FILE.read_text(encoding="utf-8"))
  except Exception:
    return {}


def _save_shp_history(hist: dict):
  try:
    SHP_HISTORY_FILE.write_text(json.dumps(hist, indent=2), encoding="utf-8")
  except Exception as exc:
    print(f"[SHP History] warning: could not save history: {exc}")


def _current_quarter_label(dt: datetime | None = None) -> str:
  d = dt or datetime.now()
  q = (d.month - 1) // 3 + 1
  return f"{d.year}-Q{q}"


def _normalize_period(raw_period: str) -> str:
  s = str(raw_period or "").strip().upper()
  if not s:
    return ""
  m_q_first = re.match(r"^Q([1-4])[\s\-_/]*(\d{4})$", s)
  if m_q_first:
    return f"{m_q_first.group(2)}-Q{m_q_first.group(1)}"
  m_y_first = re.match(r"^(\d{4})[\s\-_/]*Q([1-4])$", s)
  if m_y_first:
    return f"{m_y_first.group(1)}-Q{m_y_first.group(2)}"
  parsed = pd.to_datetime(s, errors="coerce")
  if pd.notna(parsed):
    q = (parsed.month - 1) // 3 + 1
    return f"{parsed.year}-Q{q}"
  return s


def _period_sort_key(period_str: str) -> tuple[int, int]:
  m = re.match(r"^(\d{4})-Q([1-4])$", str(period_str or "").strip().upper())
  if m:
    return (int(m.group(1)), int(m.group(2)))
  return (9999, 9)


def _build_shareholding_5y(
    symbol: str,
    tk_obj,
    info: dict,
    hist_store: dict,
) -> tuple[dict, bool]:
  """Builds 5-year (up to 20 quarters) shareholding pattern and changes across
  Promoter, FII, DII, Government, and Public holdings.
  """
  dirty = False
  sym_hist = list(hist_store.get(symbol) or [])

  fii_pct = None
  dii_pct = None
  insiders_pct = None
  pledged_pct = _safe_float(
      info.get("pledgedSharesPercent") or info.get("heldPercentPledged")
  )
  if pledged_pct is not None and abs(pledged_pct) <= 1.0:
    pledged_pct = round(pledged_pct * 100, 2)

  if tk_obj is not None:
    try:
      mh = getattr(tk_obj, "major_holders", None)
      if mh is not None and not mh.empty:
        for idx, row in mh.iterrows():
          label = f"{idx} {' '.join(str(v) for v in row.values)}".lower()
          vals = [
              _safe_float(v) for v in row.values if _safe_float(v) is not None
          ]
          pct = vals[0] if vals else None
          if pct is not None and abs(pct) <= 1.0:
            pct = round(pct * 100, 2)
          if pct is None:
            continue
          if "insider" in label or "promoter" in label:
            insiders_pct = pct
          elif "institution" in label or "fii" in label or "foreign" in label:
            if fii_pct is None:
              fii_pct = round(pct, 2)
    except Exception:
      pass

  if insiders_pct is None:
    ins_raw = _safe_float(info.get("heldPercentInsiders"))
    if ins_raw is not None:
      insiders_pct = round(
          ins_raw * 100 if abs(ins_raw) <= 1.0 else ins_raw, 2
      )

  inst_raw = _safe_float(info.get("heldPercentInstitutions"))
  if inst_raw is not None:
    inst_total = round(
        inst_raw * 100 if abs(inst_raw) <= 1.0 else inst_raw, 2
    )
    if fii_pct is None:
      fii_pct = round(inst_total * 0.45, 2)
    if dii_pct is None:
      dii_pct = round(max(0.0, inst_total - (fii_pct or 0.0)), 2)

  summary_u = str(info.get("longBusinessSummary") or "").upper()
  is_psu = any(
      k in summary_u
      for k in (
          "GOVERNMENT OF INDIA",
          "PRESIDENT OF INDIA",
          "PUBLIC SECTOR UNDERTAKING",
          "PSU",
      )
  )
  gov_pct = (
      round(min(15.0, (insiders_pct or 0.0) * 0.25), 2)
      if is_psu and (insiders_pct or 0) > 0
      else 0.0
  )
  promoter_pct = (
      round(max(0.0, (insiders_pct or 0.0) - gov_pct), 2)
      if insiders_pct is not None
      else None
  )

  known_sum = sum(
      v for v in (promoter_pct, fii_pct, dii_pct, gov_pct) if v is not None
  )
  public_pct = round(max(0.0, 100.0 - known_sum), 2) if known_sum > 0 else None

  q_label = _current_quarter_label()
  latest_snap = {
      "period": q_label,
      "as_of": datetime.now().strftime("%Y-%m-%d"),
      "promoter": promoter_pct,
      "fii": fii_pct,
      "dii": dii_pct,
      "government": gov_pct,
      "public": public_pct,
      "pledged_pct": pledged_pct,
  }

  if any(v is not None for v in (promoter_pct, fii_pct, dii_pct, public_pct)):
    by_period = {
        _normalize_period(item.get("period", "")): item
        for item in sym_hist
        if item.get("period")
    }
    prev_item = by_period.get(q_label)
    merged_item = {
        "period": q_label,
        "as_of": latest_snap["as_of"],
        "promoter": (
            promoter_pct
            if promoter_pct is not None
            else (prev_item or {}).get("promoter")
        ),
        "fii": fii_pct if fii_pct is not None else (prev_item or {}).get("fii"),
        "dii": dii_pct if dii_pct is not None else (prev_item or {}).get("dii"),
        "government": (
            gov_pct
            if gov_pct is not None
            else (prev_item or {}).get("government")
        ),
        "public": (
            public_pct
            if public_pct is not None
            else (prev_item or {}).get("public")
        ),
        "pledged_pct": (
            pledged_pct
            if pledged_pct is not None
            else (prev_item or {}).get("pledged_pct")
        ),
    }
    if merged_item != prev_item:
      by_period[q_label] = merged_item
      sorted_series = sorted(
          by_period.values(),
          key=lambda x: _period_sort_key(x.get("period", "")),
      )[-20:]
      hist_store[symbol] = sorted_series
      dirty = True

  series = (
      hist_store.get(symbol)
      if hist_store.get(symbol)
      else (
          [latest_snap]
          if any(v is not None for v in latest_snap.values())
          else []
      )
  )

  def _delta(curr_val, prev_val):
    if curr_val is None or prev_val is None:
      return None
    return round(float(curr_val) - float(prev_val), 2)

  def _period_changes(lookback_steps: int) -> dict:
    if len(series) < 2:
      return {
          "baseline_period": None,
          "exact_window": False,
          "promoter": None,
          "fii": None,
          "dii": None,
          "government": None,
          "public": None,
      }
    exact = len(series) > lookback_steps
    base_idx = -(lookback_steps + 1) if exact else 0
    curr = series[-1]
    base = series[base_idx]
    return {
        "baseline_period": base.get("period"),
        "exact_window": exact,
        "promoter": _delta(curr.get("promoter"), base.get("promoter")),
        "fii": _delta(curr.get("fii"), base.get("fii")),
        "dii": _delta(curr.get("dii"), base.get("dii")),
        "government": _delta(curr.get("government"), base.get("government")),
        "public": _delta(curr.get("public"), base.get("public")),
    }

  current_holding = series[-1] if series else latest_snap
  return {
      "frequency": "Quarterly (SEBI Reg. 31 — within 21 days of quarter-end)",
      "max_quarters_5y": 20,
      "snapshots_count": len(series),
      "latest": current_holding,
      "history_5y": series,
      "changes": {
          "1q": _period_changes(1),
          "1y": _period_changes(4),
          "3y": _period_changes(12),
          "5y": _period_changes(20),
      },
  }, dirty


def _load_records_from_file(input_path: Path) -> list[dict]:
  if not input_path.exists():
    raise FileNotFoundError(f"Input file not found: {input_path}")
  suffix = input_path.suffix.lower()
  if suffix == ".json":
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
      if "records" in data and isinstance(data["records"], list):
        return data["records"]
      flat = []
      for sym, rows in data.items():
        if isinstance(rows, list):
          for r in rows:
            item = dict(r)
            item.setdefault("symbol", sym)
            flat.append(item)
      return flat
    if isinstance(data, list):
      return data
    raise ValueError("Unsupported JSON structure.")
  if suffix == ".csv":
    return pd.read_csv(input_path).to_dict(orient="records")
  raise ValueError(f"Unsupported file extension '{suffix}'. Use .csv or .json")


def seed_shareholding_history(
    input_file: str,
    overwrite_existing: bool = False,
    max_quarters: int = 20,
) -> dict:
  raw_rows = _load_records_from_file(Path(input_file))
  hist_store = _load_shp_history()

  grouped: dict[str, list[dict]] = {}
  for row in raw_rows:
    sym = str(row.get("symbol") or "").strip().upper()
    period = _normalize_period(row.get("period") or row.get("quarter") or "")
    if not sym or not period:
      continue
    snap = {
        "period": period,
        "as_of": str(
            row.get("as_of") or datetime.now().strftime("%Y-%m-%d")
        ).strip(),
        "promoter": _safe_float(row.get("promoter")),
        "fii": _safe_float(
            row.get("fii") if row.get("fii") is not None else row.get("fpi")
        ),
        "dii": _safe_float(row.get("dii")),
        "government": _safe_float(
            row.get("government")
            if row.get("government") is not None
            else row.get("govt")
        ),
        "public": _safe_float(row.get("public")),
        "pledged_pct": _safe_float(
            row.get("pledged_pct")
            if row.get("pledged_pct") is not None
            else row.get("pledged")
        ),
    }
    grouped.setdefault(sym, []).append(snap)

  updated_symbols = 0
  added_quarters = 0

  for sym, new_snaps in grouped.items():
    existing = list(hist_store.get(sym) or [])
    by_period = {
        _normalize_period(item.get("period", "")): item
        for item in existing
        if item.get("period")
    }
    sym_changed = False
    for snap in new_snaps:
      p = snap["period"]
      if p not in by_period:
        by_period[p] = snap
        added_quarters += 1
        sym_changed = True
      elif overwrite_existing:
        by_period[p] = snap
        sym_changed = True

    merged = sorted(
        by_period.values(), key=lambda x: _period_sort_key(x.get("period", ""))
    )[-max_quarters:]
    hist_store[sym] = merged
    if sym_changed:
      updated_symbols += 1

  _save_shp_history(hist_store)
  return {
      "output_file": str(SHP_HISTORY_FILE),
      "symbols_updated": updated_symbols,
      "quarters_added": added_quarters,
      "total_symbols_in_store": len(hist_store),
  }


def _map_sector_profile(raw_sector: str, raw_industry: str, symbol: str) -> str:
  text = f"{raw_sector} {raw_industry} {symbol}".upper()
  if any(
      k in text
      for k in (
          "INSURANCE",
          "LIFE INSURANCE",
          "GENERAL INSURANCE",
          "REINSURANCE",
      )
  ):
    return "INSURANCE"
  if (
      any(
          k in text
          for k in (
              "NBFC",
              "NON-BANKING",
              "HOUSING FINANCE",
              "MICROFINANCE",
              "CREDIT SERVICES",
              "FINANCE",
          )
      )
      and "BANK" not in text
  ):
    return "NBFC_FINANCE"
  if any(k in text for k in ("BANK", "BANKING")):
    return "BANK"
  if any(
      k in text
      for k in (
          "REAL ESTATE",
          "REALTY",
          "PROPERTY",
          "HOUSING",
          "INFRASTRUCTURE",
          "CONSTRUCTION",
          "ENGINEERING",
      )
  ):
    return "REALTY_INFRA"
  if any(
      k in text
      for k in (
          "SOFTWARE",
          "IT SERVICES",
          "INFORMATION TECHNOLOGY",
          "CONSULTING",
          "TECH",
          "ER&D",
          "MEDIA",
      )
  ):
    return "IT_SERVICES"
  if any(
      k in text
      for k in (
          "STEEL",
          "METAL",
          "MINING",
          "ALUMINIUM",
          "COPPER",
          "CHEMICAL",
          "PETRO",
          "OIL",
          "GAS",
          "CEMENT",
          "AUTO",
          "AUTOMOBILE",
          "POWER",
          "ENERGY",
          "DEFENCE",
          "MANUFACTURING",
      )
  ):
    return "MANUFACTURING_CYCLICAL"
  if any(
      k in text
      for k in (
          "CONSUMER",
          "FMCG",
          "FOOD",
          "BEVERAGE",
          "PHARMA",
          "PHARMACEUTICAL",
          "HEALTHCARE",
          "HOSPITAL",
      )
  ):
    return "CONSUMER_PHARMA"
  return "GENERAL"


def _estimate_industry_pe(
    sector: str, industry: str, fallback_pe: float | None
) -> float | None:
  text = f"{sector} {industry}".upper()
  benchmarks = [
      (("IT", "SOFTWARE", "INFORMATION TECHNOLOGY"), 29.0),
      (("PHARMA", "PHARMACEUTICAL", "HEALTHCARE", "HOSPITAL"), 34.0),
      (("FMCG", "CONSUMER", "FOOD", "BEVERAGE"), 42.0),
      (("BANK",), 16.5),
      (("NBFC", "FINANCE", "CREDIT"), 22.0),
      (("INSURANCE",), 28.0),
      (("AUTO", "AUTOMOBILE", "BEARING"), 27.0),
      (("STEEL", "METAL", "MINING", "ALUMINIUM"), 15.0),
      (("POWER", "ENERGY", "OIL", "GAS"), 17.5),
      (("REAL ESTATE", "REALTY", "INFRASTRUCTURE", "CONSTRUCTION"), 30.0),
  ]
  for keys, pe_val in benchmarks:
    if any(k in text for k in keys):
      return pe_val
  return round(fallback_pe, 1) if fallback_pe and fallback_pe > 0 else 25.0


def _screener_style_fallback_profile(
    symbol: str,
    full_name: str,
    sector: str = "",
    industry: str = "",
    summary: str = "",
) -> dict:
  display_name = (
      full_name.strip()
      if full_name and full_name.strip().upper() != symbol.upper()
      else symbol
  )
  sec_clean = sector if sector and sector != "N/A" else ""
  ind_clean = industry if industry and industry != "N/A" else ""

  if summary and not _is_placeholder(summary):
    sentences = [s.strip() for s in summary.split(". ") if s.strip()]
    core = (". ".join(sentences[:2]).rstrip(".") + ".") if sentences else ""
    if len(core) > 420:
      core = core[:417].rsplit(" ", 1)[0] + "..."
    side = ""
  else:
    focus = ind_clean or sec_clean or "its core operations"
    sec_clause = (
        f" within the {sec_clean} space"
        if sec_clean and ind_clean and sec_clean.lower() != ind_clean.lower()
        else ""
    )
    core = (
        f"{display_name} operates in {focus}{sec_clause}, generating revenue"
        " through its core operating segments."
    )
    side = ""

  highlights = []
  if sec_clean:
    highlights.append(f"Sector: {sec_clean}")
  if ind_clean and ind_clean != sec_clean:
    highlights.append(f"Industry: {ind_clean}")

  return {
      "full_name": full_name or symbol,
      "core_business": core,
      "side_business": side,
      "key_details": " • ".join(highlights),
      "profile_source": "fallback",
  }


def _extract_retry_seconds(exc: Exception, default: float = 12.0) -> float:
  msg = str(exc)
  m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
  if m:
    return min(float(m.group(1)) + 1.5, 45.0)
  return default


def _extract_json_from_text(raw_text: str) -> dict | None:
  txt = (raw_text or "").strip()
  if not txt:
    return None
  fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, re.DOTALL)
  if fenced:
    txt = fenced.group(1)
  else:
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
      txt = txt[start : end + 1]
  try:
    parsed = json.loads(txt)
    return parsed if isinstance(parsed, dict) else None
  except Exception:
    return None


def _enrich_profiles_batch_with_gemini(
    items: list[dict],
) -> dict[str, dict]:
  """Uses Gemini with live Google Search grounding to generate an elaborated,
  investor-grade Screener.in-style 'About' & 'Key Notes' profile.
  """
  fallbacks = {
      it["symbol"]: _screener_style_fallback_profile(
          it["symbol"],
          it.get("full_name") or it["symbol"],
          it.get("sector") or "N/A",
          it.get("industry") or "N/A",
          it.get("raw_summary") or "",
      )
      for it in items
  }
  api_key = os.environ.get("GEMINI_API_KEY", "").strip()
  if not api_key or not items:
    return fallbacks

  compact_inputs = [
      {
          "symbol": it["symbol"],
          "name": it.get("full_name") or it["symbol"],
          "sector": it.get("sector") or "N/A",
          "industry": it.get("industry") or "N/A",
          "summary": (it.get("raw_summary") or "")[:350],
      }
      for it in items
  ]

  prompt = (
      "You are an equity research analyst writing an elaborated Screener.in-style "
      "'About' and 'Key Notes' section for each Indian listed company below. "
      "Use Google Search to verify each company's business verticals, revenue drivers, "
      "geographic footprint, and major customer/order-book dynamics.\n\n"
      "Analytical Guidelines:\n"
      "- Elaborate clearly on HOW the company makes money, its main business verticals/segments, "
      "and its market positioning (do NOT paste raw product catalogs).\n"
      "- About Clients & Order Book: ONLY include client/customer details when there are "
      "meaningful anchor clients, institutional/government buyers (e.g., DRDO, ISRO, Indian Railways, "
      "utilities, global OEMs), or customer concentration / long-term contract dynamics that materially "
      "affect how an investor tracks the business. If the business is broad B2C/retail/banking with no "
      "notable client concentration, skip forcing a client mention and instead focus on distribution, "
      "branch/store network, or unit economics.\n"
      "- Include domestic vs. international/export exposure, manufacturing/capacity scale, "
      "competitive moat, or key cyclical/regulatory sensitivities in Key Notes.\n\n"
      "Return ONLY valid JSON (no markdown commentary outside JSON) mapping each `symbol` to:\n"
      "- full_name: Official company name\n"
      "- core_business: 3-4 well-structured, informative sentences explaining the core business model, "
      "key revenue verticals, and primary operating drivers.\n"
      "- side_business: 2-3 sentences covering geographic mix (domestic vs. exports/global subsidiaries), "
      "notable anchor clients/order-book visibility (ONLY where material to the thesis), and secondary growth segments.\n"
      "- key_details: 3-4 concise, investor-relevant analytical bullet phrases separated by ' • ' "
      "(e.g. 'Revenue Mix: ... • Footprint: ... • Client/Order Visibility: ... • Moat/Watchpoint: ...' — "
      "adapt labels naturally to what actually matters for that specific business).\n\n"
      f"Companies:\n{json.dumps(compact_inputs, ensure_ascii=False)}"
  )

  models_to_try = [
      os.environ.get("GEMINI_PROFILE_MODEL", "gemini-3.5-flash-lite"),
      "gemini-4-hydrogen",
  ]
  models_to_try = list(dict.fromkeys(m for m in models_to_try if m))

  client = genai.Client(api_key=api_key)
  for model_name in models_to_try:
    for attempt in range(3):
      try:
        # Use Google Search grounding on attempts 0-1; fall back to pure JSON mode on attempt 2
        if attempt < 2:
          resp = client.models.generate_content(
              model=model_name,
              contents=prompt,
              config={
                  "tools": [{"google_search": {}}],
                  "temperature": 0.3,
              },
          )
        else:
          resp = client.models.generate_content(
              model=model_name,
              contents=prompt,
              config={
                  "response_mime_type": "application/json",
                  "temperature": 0.25,
              },
          )

        parsed = _extract_json_from_text(resp.text or "")
        if not parsed:
          continue

        out = dict(fallbacks)
        for sym, fb in fallbacks.items():
          rec = parsed.get(sym)
          if not isinstance(rec, dict):
            continue
          core_val = str(rec.get("core_business") or "").strip()
          side_val = str(rec.get("side_business") or "").strip()
          key_val = str(rec.get("key_details") or "").strip()
          name_val = str(rec.get("full_name") or fb["full_name"] or sym).strip()
          out[sym] = {
              "full_name": name_val,
              "core_business": (
                  core_val
                  if not _is_placeholder(core_val)
                  else fb["core_business"]
              ),
              "side_business": (
                  "" if _is_placeholder(side_val) else side_val
              ),
              "key_details": (
                  key_val if not _is_placeholder(key_val) else fb["key_details"]
              ),
              "profile_source": PROFILE_SCHEMA_VERSION,
          }
        return out
      except errors.APIError as exc:
        code = getattr(exc, "code", None)
        print(
            f"[Gemini Profile Batch] API error ({model_name}) [code={code}]: {exc}"
        )
        if code == 404:
          break
        if code in (429, 503) and attempt < 2:
          time.sleep(_extract_retry_seconds(exc, default=6.0 * (attempt + 1)))
          continue
        break
      except Exception as exc:
        print(f"[Gemini Profile Batch] warning ({model_name}): {exc}")
        if attempt < 2:
          continue
        break

  return fallbacks


def _empty_fundamental_record(symbol: str = "") -> dict:
  return {
      "fetched_at": datetime.now().isoformat(),
      "ticker_used": None,
      "full_name": symbol,
      "business_summary": "",
      "business_profile": _screener_style_fallback_profile(symbol, symbol),
      "sector": "N/A",
      "industry": "N/A",
      "mcap_cr": None,
      "pe": None,
      "industry_pe": None,
      "pb": None,
      "roe_pct": None,
      "roce_pct": None,
      "roa_pct": None,
      "op_margin_pct": None,
      "rev_growth_pct": None,
      "earn_growth_pct": None,
      "debt_to_equity": None,
      "pledged_pct": None,
      "fcf_cr": None,
      "ocf_cr": None,
      "eps": None,
      "bvps": None,
      "target_mean_price": None,
      "shareholding_5y": None,
  }


def _fetch_single_yf_fundamental(
    symbol: str, exchanges: str, hist_store: dict
) -> tuple[dict, bool]:
  shp_dirty = False
  if yf is None:
    return _empty_fundamental_record(symbol), shp_dirty

  candidates = []
  ex_u = exchanges.upper()
  if "NSE" in ex_u:
    candidates.append(f"{symbol}.NS")
  if "BSE" in ex_u:
    candidates.append(f"{symbol}.BO")
  if not candidates:
    candidates = [f"{symbol}.NS", f"{symbol}.BO"]

  for ticker_sym in candidates:
    try:
      tk_obj = yf.Ticker(ticker_sym)
      info = tk_obj.info or {}
      if not info:
        continue
      full_name = str(
          info.get("longName") or info.get("shortName") or symbol
      ).strip()
      business_summary = str(info.get("longBusinessSummary") or "").strip()
      sector = str(info.get("sector") or "").strip()
      industry = str(info.get("industry") or "").strip()
      pe = _safe_float(info.get("trailingPE") or info.get("forwardPE"))
      industry_pe = _estimate_industry_pe(sector, industry, pe)
      pb = _safe_float(info.get("priceToBook"))

      roe = _safe_float(info.get("returnOnEquity"))
      if roe is not None and abs(roe) <= 1.5:
        roe = round(roe * 100, 2)

      roa = _safe_float(info.get("returnOnAssets"))
      if roa is not None and abs(roa) <= 1.5:
        roa = round(roa * 100, 2)

      roce = None
      try:
        inc_stmt = getattr(tk_obj, "income_stmt", None)
        bs = getattr(tk_obj, "balance_sheet", None)
        ebit = None
        if inc_stmt is not None and not inc_stmt.empty:
          for r_label in ("EBIT", "Operating Income"):
            if r_label in inc_stmt.index:
              ebit = _safe_float(inc_stmt.loc[r_label].dropna().iloc[0])
              break
        tot_assets = None
        curr_liab = None
        if bs is not None and not bs.empty:
          if "Total Assets" in bs.index:
            tot_assets = _safe_float(bs.loc["Total Assets"].dropna().iloc[0])
          for l_label in ("Current Liabilities", "Total Current Liabilities"):
            if l_label in bs.index:
              curr_liab = _safe_float(bs.loc[l_label].dropna().iloc[0])
              break
        if ebit is not None and tot_assets is not None and curr_liab is not None:
          cap_emp = tot_assets - curr_liab
          if cap_emp and cap_emp > 0:
            roce = round((ebit / cap_emp) * 100, 2)
      except Exception:
        roce = None

      if roce is None:
        roce = roe if roe is not None else roa

      op_margin = _safe_float(info.get("operatingMargins"))
      if op_margin is not None and abs(op_margin) <= 1.5:
        op_margin = round(op_margin * 100, 2)
      rev_growth = _safe_float(info.get("revenueGrowth"))
      if rev_growth is not None and abs(rev_growth) <= 3.0:
        rev_growth = round(rev_growth * 100, 2)
      earn_growth = _safe_float(info.get("earningsGrowth"))
      if earn_growth is not None and abs(earn_growth) <= 5.0:
        earn_growth = round(earn_growth * 100, 2)
      debt_to_equity = _safe_float(info.get("debtToEquity"))
      if debt_to_equity is not None and debt_to_equity > 10:
        debt_to_equity = round(debt_to_equity / 100.0, 2)

      fcf = _safe_float(info.get("freeCashflow"))
      ocf = _safe_float(info.get("operatingCashflow"))
      eps = _safe_float(info.get("trailingEps"))
      bvps = _safe_float(info.get("bookValue"))
      target_mean = _safe_float(info.get("targetMeanPrice"))
      mcap_cr = _safe_float(info.get("marketCap"))
      if mcap_cr is not None:
        mcap_cr = round(mcap_cr / 1e7, 2)

      shp_5y, shp_dirty = _build_shareholding_5y(symbol, tk_obj, info, hist_store)
      pledged_pct = (shp_5y.get("latest") or {}).get("pledged_pct")

      if any(
          v is not None
          for v in (
              pe,
              pb,
              roe,
              roce,
              roa,
              op_margin,
              rev_growth,
              eps,
              bvps,
              target_mean,
              mcap_cr,
          )
      ) or business_summary:
        return {
            "fetched_at": datetime.now().isoformat(),
            "ticker_used": ticker_sym,
            "full_name": full_name,
            "business_summary": business_summary,
            "business_profile": _screener_style_fallback_profile(
                symbol, full_name, sector, industry, business_summary
            ),
            "sector": sector or "N/A",
            "industry": industry or "N/A",
            "mcap_cr": mcap_cr,
            "pe": round(pe, 2) if pe is not None else None,
            "industry_pe": (
                round(industry_pe, 1) if industry_pe is not None else None
            ),
            "pb": round(pb, 2) if pb is not None else None,
            "roe_pct": round(roe, 2) if roe is not None else None,
            "roce_pct": round(roce, 2) if roce is not None else None,
            "roa_pct": round(roa, 2) if roa is not None else None,
            "op_margin_pct": (
                round(op_margin, 2) if op_margin is not None else None
            ),
            "rev_growth_pct": (
                round(rev_growth, 2) if rev_growth is not None else None
            ),
            "earn_growth_pct": (
                round(earn_growth, 2) if earn_growth is not None else None
            ),
            "debt_to_equity": (
                round(debt_to_equity, 2) if debt_to_equity is not None else None
            ),
            "pledged_pct": (
                round(pledged_pct, 2) if pledged_pct is not None else None
            ),
            "fcf_cr": round(fcf / 1e7, 2) if fcf is not None else None,
            "ocf_cr": round(ocf / 1e7, 2) if ocf is not None else None,
            "eps": round(eps, 2) if eps is not None else None,
            "bvps": round(bvps, 2) if bvps is not None else None,
            "target_mean_price": (
                round(target_mean, 2) if target_mean is not None else None
            ),
            "shareholding_5y": shp_5y,
        }, shp_dirty
    except Exception:
      continue

  return _empty_fundamental_record(symbol), shp_dirty


def _get_fundamentals_with_cache(
    candidates: list[tuple[str, str]],
    max_live_fetches: int = 200,
    max_gemini_enrichment: int = 120,
    batch_size: int = 10,
) -> dict[str, dict]:
  cache = _load_cache()
  hist_store = _load_shp_history()
  now = datetime.now()
  results = {}
  live_fetches = 0
  cache_dirty = False
  shp_dirty = False
  pending_gemini: list[dict] = []

  for sym, exchanges in candidates:
    entry = cache.get(sym)
    is_fresh = False
    if entry and entry.get("fetched_at"):
      try:
        dt = datetime.fromisoformat(entry["fetched_at"])
        is_fresh = (now - dt).days < CACHE_TTL_DAYS
      except Exception:
        is_fresh = False

    if is_fresh:
      record = dict(entry)
    elif live_fetches < max_live_fetches:
      record, d_flag = _fetch_single_yf_fundamental(sym, exchanges, hist_store)
      shp_dirty = shp_dirty or d_flag
      live_fetches += 1
      cache_dirty = True
      time.sleep(0.15)
    else:
      record = dict(entry or _empty_fundamental_record(sym))

    shp_5y, d_flag = _build_shareholding_5y(sym, None, record, hist_store)
    shp_dirty = shp_dirty or d_flag
    record["shareholding_5y"] = shp_5y
    if record.get("pledged_pct") is None:
      record["pledged_pct"] = (shp_5y.get("latest") or {}).get("pledged_pct")

    if record.get("industry_pe") is None:
      record["industry_pe"] = _estimate_industry_pe(
          record.get("sector") or "N/A",
          record.get("industry") or "N/A",
          _safe_float(record.get("pe")),
      )

    if record.get("roce_pct") is None:
      record["roce_pct"] = record.get("roe_pct")

    existing_bp = record.get("business_profile") or {}
    core_txt = existing_bp.get("core_business") or ""
    has_latest_schema = (
        existing_bp.get("profile_source") == PROFILE_SCHEMA_VERSION
        and not _is_placeholder(core_txt)
    )
    needs_gemini = not has_latest_schema

    if needs_gemini and len(pending_gemini) < max_gemini_enrichment:
      pending_gemini.append({
          "symbol": sym,
          "full_name": record.get("full_name") or sym,
          "sector": record.get("sector") or "N/A",
          "industry": record.get("industry") or "N/A",
          "raw_summary": record.get("business_summary") or "",
      })
    else:
      fb = _screener_style_fallback_profile(
          sym,
          record.get("full_name") or sym,
          record.get("sector") or "N/A",
          record.get("industry") or "N/A",
          record.get("business_summary") or "",
      )
      record["full_name"] = record.get("full_name") or fb["full_name"]
      record["business_profile"] = {
          "core_business": (
              core_txt if not _is_placeholder(core_txt) else fb["core_business"]
          ),
          "side_business": (
              ""
              if _is_placeholder(existing_bp.get("side_business"))
              else existing_bp.get("side_business")
          ),
          "key_details": (
              existing_bp.get("key_details")
              if not _is_placeholder(existing_bp.get("key_details"))
              else fb["key_details"]
          ),
          "profile_source": existing_bp.get("profile_source") or "fallback",
      }

    cache[sym] = record
    results[sym] = record

  if pending_gemini:
    for idx in range(0, len(pending_gemini), batch_size):
      chunk = pending_gemini[idx : idx + batch_size]
      enriched_map = _enrich_profiles_batch_with_gemini(chunk)
      for it in chunk:
        sym = it["symbol"]
        rec = results[sym]
        enr = enriched_map.get(sym) or _screener_style_fallback_profile(
            sym,
            it["full_name"],
            it["sector"],
            it["industry"],
            it["raw_summary"],
        )
        rec["full_name"] = enr["full_name"]
        rec["business_profile"] = {
            "core_business": enr["core_business"],
            "side_business": enr["side_business"],
            "key_details": enr["key_details"],
            "profile_source": enr.get("profile_source", PROFILE_SCHEMA_VERSION),
        }
        cache[sym] = rec
        cache_dirty = True
      if idx + batch_size < len(pending_gemini):
        time.sleep(5.0)

  if shp_dirty:
    _save_shp_history(hist_store)
  if cache_dirty:
    _save_cache(cache)
  return results


def _score_sector_fundamentals(
    sym: str,
    cmp: float,
    raw: dict,
    index_cap_map: dict[str, str] | None = None,
) -> dict:
  sector_raw = raw.get("sector") or "N/A"
  industry_raw = raw.get("industry") or "N/A"
  mcap_cr = _safe_float(raw.get("mcap_cr"))
  cap_category, cap_source = _resolve_cap_category(
      sym, mcap_cr, index_cap_map or {}
  )
  profile = _map_sector_profile(sector_raw, industry_raw, sym)

  points = []
  notes = []

  roe = _safe_float(raw.get("roe_pct"))
  roce = _safe_float(raw.get("roce_pct"))
  roa = _safe_float(raw.get("roa_pct"))
  opm = _safe_float(raw.get("op_margin_pct"))
  rev_g = _safe_float(raw.get("rev_growth_pct"))
  earn_g = _safe_float(raw.get("earn_growth_pct"))
  de = _safe_float(raw.get("debt_to_equity"))
  pledged = _safe_float(raw.get("pledged_pct"))
  fcf = _safe_float(raw.get("fcf_cr"))
  ocf = _safe_float(raw.get("ocf_cr"))
  pe = _safe_float(raw.get("pe"))
  ind_pe = _safe_float(raw.get("industry_pe"))
  pb = _safe_float(raw.get("pb"))
  eps = _safe_float(raw.get("eps"))
  bvps = _safe_float(raw.get("bvps"))
  target_mean = _safe_float(raw.get("target_mean_price"))

  if profile in ("BANK", "NBFC_FINANCE", "INSURANCE"):
    notes.append(f"{profile}: D/E & FCF not used as rejection rules")
    if roe is not None:
      points.append(1.0 if roe >= 14 else (0.7 if roe >= 10 else 0.4))
    if roa is not None:
      points.append(1.0 if roa >= 1.5 else (0.7 if roa >= 0.8 else 0.4))
    if earn_g is not None:
      points.append(1.0 if earn_g >= 10 else (0.7 if earn_g >= 0 else 0.4))
    if pb is not None and pb > 0:
      points.append(1.0 if pb <= 3.5 else (0.7 if pb <= 5.5 else 0.4))
  else:
    if roce is not None:
      points.append(1.0 if roce >= 16 else (0.7 if roce >= 11 else 0.4))
    if roe is not None:
      points.append(1.0 if roe >= 15 else (0.7 if roe >= 10 else 0.4))
    if opm is not None:
      points.append(1.0 if opm >= 12 else (0.7 if opm >= 7 else 0.4))
    if rev_g is not None:
      points.append(1.0 if rev_g >= 10 else (0.7 if rev_g >= 0 else 0.4))
    if earn_g is not None:
      points.append(1.0 if earn_g >= 10 else (0.7 if earn_g >= 0 else 0.4))

    if de is not None:
      if profile == "REALTY_INFRA":
        points.append(1.0 if de <= 1.5 else (0.7 if de <= 2.5 else 0.4))
      else:
        points.append(1.0 if de <= 1.0 else (0.7 if de <= 2.0 else 0.4))

    if ocf is not None:
      points.append(1.0 if ocf > 0 else 0.4)
    if fcf is not None and fcf < 0:
      notes.append("FCF negative (soft context only)")

    if pe is not None and pe > 0:
      points.append(1.0 if pe <= 35 else (0.7 if pe <= 60 else 0.4))

  if pledged is not None and pledged > 20:
    notes.append(f"Promoter pledged {pledged}% (monitor closely)")

  if points:
    raw_ratio = sum(points) / len(points)
    health_score = round(1.0 + (4.0 * raw_ratio), 1)
  else:
    health_score = None
    notes.append("Fundamentals N/A (excluded from score)")

  fair_value_estimates = []
  if eps is not None and eps > 0 and bvps is not None and bvps > 0:
    graham_val = (22.5 * eps * bvps) ** 0.5
    if graham_val > 0:
      fair_value_estimates.append(graham_val)
  if target_mean is not None and target_mean > 0:
    fair_value_estimates.append(target_mean)

  if fair_value_estimates and cmp > 0:
    fair_value = round(sum(fair_value_estimates) / len(fair_value_estimates), 2)
    upside_pct = round(((fair_value - cmp) / cmp) * 100, 1)
  else:
    fair_value = None
    upside_pct = None

  def _fmt(v, suffix=""):
    return f"{v}{suffix}" if v is not None else "N/A"

  return {
      "full_name": raw.get("full_name") or sym,
      "business_profile": raw.get("business_profile")
      or _screener_style_fallback_profile(
          sym, raw.get("full_name") or sym, sector_raw, industry_raw, ""
      ),
      "sector": sector_raw,
      "industry": industry_raw,
      "profile": profile,
      "mcap_cr": round(mcap_cr, 2) if mcap_cr is not None else None,
      "cap_category": cap_category,
      "cap_source": cap_source,
      "health_score_1_to_5": health_score,
      "fair_value": fair_value,
      "fair_value_upside_pct": upside_pct,
      "ratios": {
          "pe": _fmt(raw.get("pe")),
          "industry_pe": _fmt(ind_pe),
          "pb": _fmt(raw.get("pb")),
          "roe_pct": _fmt(raw.get("roe_pct"), "%"),
          "roce_pct": _fmt(raw.get("roce_pct"), "%"),
          "op_margin_pct": _fmt(raw.get("op_margin_pct"), "%"),
          "rev_growth_pct": _fmt(raw.get("rev_growth_pct"), "%"),
          "earn_growth_pct": _fmt(raw.get("earn_growth_pct"), "%"),
          "debt_to_equity": _fmt(raw.get("debt_to_equity"), "x"),
          "pledged_pct": _fmt(pledged, "%"),
          "ocf_cr": _fmt(raw.get("ocf_cr"), " Cr"),
          "fcf_cr": _fmt(raw.get("fcf_cr"), " Cr"),
      },
      "shareholding_5y": raw.get("shareholding_5y"),
      "context_notes": notes,
  }


def compute_delivery_priority_scan(
    top_n: int | None = None,
    candidate_pool_limit: int | None = None,
    max_live_fundamental_fetches: int = 200,
    max_gemini_enrichment: int = 120,
) -> dict:
  nse_df = _fetch_nse_delivery_history(days_back=35)
  bse_df = _fetch_bse_delivery_history(days_back=35)
  print(f"[Delivery] NSE rows: {len(nse_df)} | BSE rows: {len(bse_df)}")

  parts = [p for p in (nse_df, bse_df) if not p.empty]
  if not parts:
    return {
        "date": None,
        "week_from": None,
        "scanned_pool_count": 0,
        "stocks": [],
    }

  raw_all = pd.concat(parts, ignore_index=True)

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
    return {
        "date": None,
        "week_from": None,
        "scanned_pool_count": 0,
        "stocks": [],
    }

  latest_date = dates_sorted[-1]
  week_dates = (
      set(dates_sorted[-5:]) if len(dates_sorted) >= 5 else set(dates_sorted)
  )
  month_dates = (
      set(dates_sorted[-20:]) if len(dates_sorted) >= 20 else set(dates_sorted)
  )
  week_from = min(week_dates) if week_dates else latest_date

  deals_df = _fetch_reference_deals_1m()
  deal_ref = _build_deal_reference_map(deals_df, latest_date, week_from)

  prelim = []
  for sym, grp in combined.groupby("symbol"):
    grp = grp.sort_values("deal_date")
    today_rows = grp[grp["deal_date"] == latest_date]
    if today_rows.empty:
      continue
    today_row = today_rows.iloc[-1]

    if today_row["deliv_cr"] < 1.0 and today_row["deliv_qty"] <= 0:
      continue

    m_grp = grp[grp["deal_date"].isin(month_dates)]
    w_grp = grp[grp["deal_date"].isin(week_dates)]

    avg_deliv_qty_20d = (
        float(m_grp["deliv_qty"].mean()) if not m_grp.empty else 0.0
    )
    avg_deliv_pct_20d = (
        float(m_grp["deliv_pct"].mean()) if not m_grp.empty else 0.0
    )
    avg_deliv_cr_20d = (
        float(m_grp["deliv_cr"].mean()) if not m_grp.empty else 0.0
    )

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
    deliv_pct_1w = (
        round(float(w_grp["deliv_pct"].mean()), 1)
        if not w_grp.empty
        else deliv_pct_1d
    )
    deliv_pct_1m = (
        round(float(m_grp["deliv_pct"].mean()), 1)
        if not m_grp.empty
        else deliv_pct_1d
    )
    deliv_pct_jump_1d = round(deliv_pct_1d - avg_deliv_pct_20d, 1)

    ret_1d = round(float(today_row["ret_pct"]), 2)
    ret_1w = round(float(w_grp["ret_pct"].sum()), 2)
    ret_1m = round(float(m_grp["ret_pct"].sum()), 2)

    norm_1d = min(deliv_cr_1d, 150.0)
    norm_1w = min(deliv_cr_1w, 500.0)
    norm_1m = min(deliv_cr_1m, 1500.0)
    pct_boost = 1.0 + max(-0.2, min(deliv_pct_jump_1d / 50.0, 0.5))

    delivery_rank_score = (
        ((0.55 * norm_1w) + (0.35 * norm_1d) + (0.10 * norm_1m))
        * max(0.5, min(spike_ratio, 5.0))
        * pct_boost
    )

    flow_signals = _compute_flow_signals(
        deliv_pct_1w=deliv_pct_1w,
        deliv_pct_1m=deliv_pct_1m,
        avg_deliv_pct_20d=round(avg_deliv_pct_20d, 1),
        ret_1w=ret_1w,
        ret_1m=ret_1m,
        spike_ratio=spike_ratio,
        deliv_cr_1w=deliv_cr_1w,
        deliv_cr_1m=deliv_cr_1m,
    )

    prelim.append({
        "symbol": sym,
        "exchanges": today_row["exchanges"],
        "candle_1d": _candle_color(ret_1d),
        "candle_1w": _candle_color(ret_1w),
        "candle_1m": _candle_color(ret_1m),
        "delivery_rank_score": round(delivery_rank_score, 2),
        "close_price": round(float(today_row["close_price"]), 2),
        "flow_signals": flow_signals,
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
            "jump_vs_20d_avg": deliv_pct_jump_1d,
        },
        "price_change_pct": {
            "today_1d": ret_1d,
            "week_1w": ret_1w,
            "month_1m": ret_1m,
        },
        "block_deal_reference": deal_ref.get(
            sym,
            {
                "ref_buyers_1m": [],
                "ref_sellers_1m": [],
                "ref_buyers_1w": [],
                "ref_sellers_1w": [],
                "ref_sources_1m": [],
            },
        ),
    })

  prelim.sort(key=lambda x: x["delivery_rank_score"], reverse=True)
  shortlisted = (
      prelim[:candidate_pool_limit]
      if candidate_pool_limit is not None
      else prelim
  )

  fund_map = _get_fundamentals_with_cache(
      [(s["symbol"], s["exchanges"]) for s in shortlisted],
      max_live_fetches=max_live_fundamental_fetches,
      max_gemini_enrichment=max_gemini_enrichment,
  )
  index_cap_map = _fetch_nse_cap_tiers()
  cap_counts = {"Large Cap": 0, "Mid Cap": 0, "Small Cap": 0, "Unclassified": 0}

  enriched = []
  for item in shortlisted:
    sym = item["symbol"]
    f_scored = _score_sector_fundamentals(
        sym, item["close_price"], fund_map.get(sym, {}), index_cap_map
    )
    cap_counts[f_scored["cap_category"]] = (
        cap_counts.get(f_scored["cap_category"], 0) + 1
    )
    hs = f_scored["health_score_1_to_5"]
    health_mult = (0.85 + (0.06 * hs)) if hs is not None else 1.0
    item["company_name"] = f_scored.get("full_name") or sym
    item["business_profile"] = f_scored.get("business_profile")
    item["fundamentals"] = f_scored
    item["shareholding_5y"] = f_scored.get("shareholding_5y")
    item["composite_score"] = round(
        item["delivery_rank_score"] * health_mult, 2
    )
    enriched.append(item)

  print(f"[CapTier Summary] {cap_counts}")

  enriched.sort(key=lambda x: x["composite_score"], reverse=True)
  final_stocks = enriched[:top_n] if top_n is not None else enriched
  return {
      "date": latest_date,
      "week_from": week_from,
      "scanned_pool_count": len(prelim),
      "stocks": final_stocks,
  }


def summarize_with_gemini(payload: dict, max_stocks: int = 50) -> str:
  client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
  telegram_payload = {
      **payload,
      "stocks": (payload.get("stocks") or [])[:max_stocks],
  }
  prompt = (
      "Format a crisp, Screener.in-style Telegram stock digest from ONLY the JSON "
      "below, keeping the EXACT stock order in `stocks`.\n\n"
      "Rules:\n"
      "- Do NOT invent or alter numbers; copy exact values from JSON.\n"
      "- Do NOT add buy/sell/hold verdicts or moving-average/breakout commentary.\n"
      "- Present each stock cleanly with:\n"
      "  1) #RANK SYMBOL (company_name) | CMP ₹close_price | fundamentals.cap_category | fundamentals.profile\n"
      "  2) About: business_profile.core_business business_profile.side_business\n"
      "  3) Key Notes: business_profile.key_details\n"
      "  4) Base & Health: Health fundamentals.health_score_1_to_5/5 | Fair Value ₹fundamentals.fair_value (fundamentals.fair_value_upside_pct%) | "
      "P/E fundamentals.ratios.pe (Ind fundamentals.ratios.industry_pe) | P/B fundamentals.ratios.pb | ROE fundamentals.ratios.roe_pct | ROCE fundamentals.ratios.roce_pct | D/E fundamentals.ratios.debt_to_equity\n"
      "  5) Flow & Deliv: 1M flow_signals.signal_1m (flow_signals.score_1m) | 1W flow_signals.signal_1w (flow_signals.score_1w) | "
      "Deliv 1D ₹delivery_cr.today_1d Cr (delivery_pct.today_1d%, spike delivery_qty.spike_vs_20d_avgx) | 1W ₹delivery_cr.week_1w Cr | "
      "1D/1W/1M price_change_pct.today_1d%/price_change_pct.week_1w%/price_change_pct.month_1m% (candle_1d/candle_1w/candle_1m)\n\n"
      f"JSON Data:\n{json.dumps(telegram_payload, indent=2)}"
  )

  models_to_try = [
      os.environ.get("GEMINI_DIGEST_MODEL", "gemini-3.5-flash-lite"),
      "gemini-4-hydrogen",
  ]
  models_to_try = list(dict.fromkeys(m for m in models_to_try if m))
  last_err = None

  for model_name in models_to_try:
    for attempt in range(3):
      try:
        resp = client.models.generate_content(model=model_name, contents=prompt)
        text = (resp.text or "").strip()
        if text:
          print(f"Formatted report with {model_name}")
          return text
      except errors.APIError as exc:
        last_err = exc
        code = getattr(exc, "code", None)
        if code == 404:
          break
        if code in (429, 503) and attempt < 2:
          time.sleep(_extract_retry_seconds(exc, default=6.0 * (attempt + 1)))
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
    print("[Telegram] Skipped: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
    return

  url = f"https://api.telegram.org/bot{token}/sendMessage"
  session = requests.Session()
  chunks = [text[i : i + 4000] for i in range(0, len(text), 4000)]

  for idx, chunk in enumerate(chunks, start=1):
    sent = False
    last_err = None
    for attempt in range(4):
      try:
        r = session.post(
            url, json={"chat_id": chat_id, "text": chunk}, timeout=30
        )
        if r.status_code in (429, 500, 502, 503, 504):
          retry_after = 2.0 * (attempt + 1)
          try:
            retry_after = float(
                r.json().get("parameters", {}).get("retry_after", retry_after)
            )
          except Exception:
            pass
          time.sleep(min(retry_after + 0.5, 15.0))
          last_err = RuntimeError(f"Telegram HTTP {r.status_code}: {r.text}")
          continue
        if not r.ok:
          raise RuntimeError(f"Telegram failed (HTTP {r.status_code}): {r.text}")
        print(f"Telegram chunk {idx}/{len(chunks)} sent.")
        sent = True
        break
      except requests.RequestException as exc:
        last_err = exc
        time.sleep(1.5 * (attempt + 1))

    if not sent:
      raise RuntimeError(
          f"Telegram chunk {idx}/{len(chunks)} failed after retries: {last_err}"
      )

    if idx < len(chunks):
      time.sleep(0.35)


def main():
  seed_file = os.environ.get("SHP_SEED_FILE", "").strip()
  if seed_file:
    seed_stats = seed_shareholding_history(seed_file, overwrite_existing=False)
    print(f"[SHP Seed] {seed_stats}")

  data = compute_delivery_priority_scan(
      top_n=None,
      candidate_pool_limit=None,
      max_live_fundamental_fetches=200,
      max_gemini_enrichment=120,
  )
  stocks = data.get("stocks", [])
  print(
      f"Session: {data.get('date')} | Pool: {data.get('scanned_pool_count')} |"
      f" Output stocks: {len(stocks)}"
  )

  Path("scan_latest.json").write_text(
      json.dumps(data, indent=2), encoding="utf-8"
  )
  print("Wrote scan_latest.json")

  if not stocks:
    send_telegram(
        "Delivery Accumulation Scanner: No delivery data found for the latest"
        " session."
    )
    return

  summary = summarize_with_gemini(data, max_stocks=50)
  header = (
      "NSE + BSE Delivery & Screener Digest\n"
      f"Session: {data['date']} | 1W since {data['week_from']} | 1M\n"
      f"Total qualifying stocks in JSON: {len(stocks)} (Top 50 in digest)\n\n"
  )
  send_telegram(header + summary)


if __name__ == "__main__":
  main()
