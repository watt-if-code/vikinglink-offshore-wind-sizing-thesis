# nengine.py — Wind×BESS optimiser core (finance + dispatch + robust parsing)
from __future__ import annotations

__version__ = "PB2.1-corrected"

from dataclasses import dataclass
from typing import Optional, Dict, Any
import os, io
from pathlib import Path as _Path

import numpy as np
import pandas as pd

# -----------------------------
# Utilities
# -----------------------------
def clean_numeric_series(s: pd.Series) -> pd.Series:
    """Strip units/commas/currency, keep digits . - + e/E, then to numeric."""
    s = s.astype(str).str.replace(r"[^\d\.\-eE+]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

def has_four_digit_year(strings: pd.Series) -> bool:
    """Return True if at least 10% of rows contain a 4-digit year."""
    if strings is None or strings.empty:
        return False
    return bool((strings.astype(str).str.contains(r"\b(?:19|20)\d{2}\b", regex=True)).mean() >= 0.10)

def prepend_year(strings: pd.Series, year: int) -> pd.Series:
    """Prepend a year to each timestamp string, used when source has no year."""
    return strings.astype(str).radd(f"{int(year)} ")

# -----------------------------
# Data classes
# -----------------------------
@dataclass
class BattSpec:
    p_kw: float
    e_kwh: float
    eta_rt: float = 0.9
    soc_min: float = 0.05

@dataclass
class H2Spec:
    enabled: bool = False
    price_gbp_per_mwh: float = 0.0

# -----------------------------
# Finance helpers (M4.1)
# -----------------------------
def capital_recovery_factor(r: float, n_years: int) -> float:
    """CRF for annualising capex at WACC r over n years (r as decimal)."""
    if n_years <= 0:
        return 1.0
    if r <= 0:
        return 1.0 / n_years
    rn = (1.0 + r) ** n_years
    return r * rn / (rn - 1.0)

# -----------------------------
# File loading
# -----------------------------
def load_any_csv_tabular_forgiving(src, sheet_name: int | str = 0, hinted_name: str | None = None) -> pd.DataFrame:
    """Robustly load CSV/Excel/Parquet to DataFrame (delimiter autodetect; tolerant)."""
    if isinstance(src, (str, os.PathLike, _Path)):
        name = str(src); ext = _Path(name).suffix.lower(); fh = src; is_bytes = False
    else:
        name = getattr(src, "name", hinted_name) or ""
        ext = _Path(name).suffix.lower()
        data = src.read() if hasattr(src, "read") else src
        is_bytes = isinstance(data, (bytes, bytearray))
        fh = io.BytesIO(data) if is_bytes else src
    try:
        if ext in (".xlsx", ".xls"):
            import openpyxl  # noqa: F401
            return pd.read_excel(fh, sheet_name=sheet_name)
        if ext == ".parquet":
            return pd.read_parquet(fh)
        return pd.read_csv(fh, engine="python", sep=None, on_bad_lines="skip", encoding_errors="ignore")
    except Exception:
        try:
            return pd.read_csv(fh, on_bad_lines="skip", encoding_errors="ignore")
        except Exception:
            if is_bytes:
                try:
                    txt = fh.getvalue().decode("iso-8859-1", errors="ignore")
                    return pd.read_csv(io.StringIO(txt), on_bad_lines="skip")
                except Exception:
                    pass
            return pd.DataFrame()

# -----------------------------
# Parse / align helpers
# -----------------------------
def _best_datetime_parse(col: pd.Series) -> tuple[pd.Series, bool, float]:
    """Try both day-first and month-first; return (ts, dayfirst_used, valid_ratio)."""
    ts1 = pd.to_datetime(col, errors="coerce", dayfirst=True)
    ts2 = pd.to_datetime(col, errors="coerce", dayfirst=False)
    v1 = ts1.notna().mean(); v2 = ts2.notna().mean()
    return (ts1, True, float(v1)) if v1 >= v2 else (ts2, False, float(v2))

def parse_two_col_debug(df: pd.DataFrame, value_col: str | None = None, assume_year: int | None = None) -> pd.Series:
    """Find a datetime-like column + a numeric column by heuristics; handle no-year timestamps via assume_year."""
    if df is None or df.empty:
        return pd.Series(dtype=float)

    # If index already datetime, just pick a numeric column
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
        if value_col and value_col in df.columns:
            vals = clean_numeric_series(df[value_col])
        else:
            best = None
            for c in df.columns:
                v = clean_numeric_series(df[c])
                score = v.notna().mean()
                best = max(best or (score, c, v), (score, c, v), key=lambda x: x[0])
            vals = best[2] if best else pd.Series(dtype=float)
        s = pd.Series(vals.values, index=idx)
        s = s[~s.index.isna() & s.notna()].sort_index()
        return s

    # names that often hold timestamps
    preferred_dt_names = ["timestamp","time","date","datetime","ds","Time stamp","Time","Date"]
    dt_col = next((c for c in preferred_dt_names if c in df.columns), None)

    # Build a raw timestamp string series and add year if needed
    if dt_col is None:
        # brute-force: pick the column that parses best as datetime
        best = None
        for c in df.columns:
            ts_raw = df[c].astype(str)
            ts_try = prepend_year(ts_raw, assume_year) if (assume_year and not has_four_digit_year(ts_raw)) else ts_raw
            dt, _, ratio = _best_datetime_parse(ts_try)
            if ratio >= 0.4:  # parse at least 40% of rows
                best = max(best or (ratio, c, dt), (ratio, c, dt), key=lambda x: x[0])
        if best is None:
            # fallback: first col datetime (with assumed year), second numeric
            try:
                ts_raw = df.iloc[:, 0].astype(str)
                ts_try = prepend_year(ts_raw, assume_year) if (assume_year and not has_four_digit_year(ts_raw)) else ts_raw
                try_idx = pd.to_datetime(ts_try, errors="coerce")
                vals = clean_numeric_series(df.iloc[:, 1])
                mask = try_idx.notna() & vals.notna()
                return pd.Series(vals[mask].values, index=try_idx[mask]).sort_index()
            except Exception:
                raise ValueError("Could not detect a timestamp column (tried multiple heuristics).")
        _, dt_col, idx = best
        cand_value_cols = [c for c in df.columns if c != dt_col]
    else:
        ts_raw = df[dt_col].astype(str)
        ts_try = prepend_year(ts_raw, assume_year) if (assume_year and not has_four_digit_year(ts_raw)) else ts_raw
        idx, _, _ = _best_datetime_parse(ts_try)
        cand_value_cols = [c for c in df.columns if c != dt_col]

    # choose the most numeric-looking column as values
    best_val = None
    for c in cand_value_cols:
        v = clean_numeric_series(df[c])
        score = v.notna().mean()
        best_val = max(best_val or (score, c, v), (score, c, v), key=lambda x: x[0])
    vals = best_val[2] if best_val else pd.Series(dtype=float)

    mask = idx.notna() & vals.notna()
    s = pd.Series(vals[mask].values, index=idx[mask]).sort_index()
    return s

def map_to_target_calendar(series: pd.Series, freq: str = "1h") -> pd.Series:
    """Resample to a regular calendar (hourly by default), interpolate gaps; tz-safe."""
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = series.copy()
    s = _normalize_dt_index(s)
    if s.empty:
        return s
    # Average onto clock hours, so data that starts at 14:55 still lines up with hourly prices.
    # Only gaps of up to 2 hours are filled, as the thesis describes.
    return s.resample(freq).mean().interpolate(method="time", limit=2)

def align_inputs(
    wind_kw_or_cf: pd.Series,
    price_uk: pd.Series,
    price_dk: pd.Series,
    viking_demand_mw: pd.Series,
    freq: str = "1h",
) -> pd.DataFrame:
    """Align all series onto a common hourly index; coerce units and tz to naive."""
    s_w  = map_to_target_calendar(wind_kw_or_cf,   freq=freq)
    s_uk = map_to_target_calendar(price_uk,        freq=freq).astype(float)
    s_dk = map_to_target_calendar(price_dk,        freq=freq).astype(float)
    s_vk = map_to_target_calendar(viking_demand_mw, freq=freq).astype(float)

    # Final tz/naive safety (no-ops if already naive)
    s_w  = _normalize_dt_index(s_w)
    s_uk = _normalize_dt_index(s_uk)
    s_dk = _normalize_dt_index(s_dk)
    s_vk = _normalize_dt_index(s_vk)

    df = pd.DataFrame({
        "wind_in": s_w,
        "price_uk_mwh": s_uk,
        "price_dk_mwh": s_dk,
        "viking_demand_mw": s_vk,
    }).dropna()

    # The wind year has no 29 February, so leave that day out and keep a year at 8,760 hours.
    df = df[~((df.index.month == 2) & (df.index.day == 29))]

    df["price_uk_kwh"] = df["price_uk_mwh"] / 1000.0
    df["price_dk_kwh"] = df["price_dk_mwh"] / 1000.0

    if df.empty:
        raise ValueError("No overlapping timestamps across inputs after alignment. "
                         "Check calendars or enable auto-fill for missing series.")
    return df
def _normalize_dt_index(s: pd.Series) -> pd.Series:
    """Ensure datetime index exists and is tz-naive in UTC wallclock."""
    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index, errors="coerce")
    s = s[~s.index.isna()].sort_index()
    if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
        # Convert to UTC, then drop tz (tz-naive)
        s.index = s.index.tz_convert("UTC").tz_localize(None)
    return s

# -----------------------------
# Dispatch (greedy with Viking constraints)
# -----------------------------
def generation_to_cf(series: pd.Series, nameplate_kw: float) -> pd.Series:
    s = series.astype(float).clip(lower=0.0)
    if s.max() > 1.2:
        return (s / float(nameplate_kw)).clip(0.0, 1.0).rename("cf")
    return s.clip(0.0, 1.0).rename("cf")

def scale_generation(series_cf_or_kw: pd.Series, nameplate_kw: float) -> pd.Series:
    s = series_cf_or_kw.astype(float)
    if s.max() <= 1.2:
        return (s.clip(0, 1) * float(nameplate_kw)).rename("avail_kw")
    return s.clip(0.0, float(nameplate_kw)).rename("avail_kw")

def run_daily_dispatch(
    df_aligned: pd.DataFrame,
    wind_kw: float,
    batt: Optional[BattSpec] = None,
    h2: Optional[H2Spec] = None,
) -> Dict[str, Any]:
    if batt is None:
        batt = BattSpec(0.0, 0.0, 1.0, 0.0)

    df = df_aligned.copy()
    avail_kw = scale_generation(df["wind_in"], wind_kw)
    dt_h = 1.0

    best_price = np.maximum(df["price_uk_kwh"].values, df["price_dk_kwh"].values)
    charge_th = float(np.quantile(best_price, 0.35))
    discharge_th = float(np.quantile(best_price, 0.70))

    soc_kwh = max(batt.soc_min * batt.e_kwh, 0.0)
    e_min = batt.soc_min * batt.e_kwh
    e_max = batt.e_kwh
    p_lim = float(batt.p_kw)
    eta = max(min(batt.eta_rt, 1.0), 0.0)
    eta_c = eta_d = np.sqrt(eta) if eta > 0 else 0.0

    sold_uk_kwh = rev_uk = 0.0
    sold_dk_kwh = rev_dk = 0.0
    curtailed_kwh = 0.0
    wind_gen_year_kwh = 0.0

    uk, dk = df["price_uk_kwh"].to_numpy(), df["price_dk_kwh"].to_numpy()
    vk, avail = df["viking_demand_mw"].to_numpy(), avail_kw.to_numpy()

    for t in range(len(df)):
        p_uk = float(uk[t])
        p_dk = float(dk[t])
        vk_raw_mw = float(vk[t])
        dk_export_cap_kwh = (abs(vk_raw_mw) * 1000.0 * dt_h) if (vk_raw_mw < 0) else 0.0

        avail_e = float(avail[t]) * dt_h
        wind_gen_year_kwh += avail_e

        # Discharge: expensive hour
        if p_lim > 0 and max(p_uk, p_dk) >= discharge_th and soc_kwh > e_min:
            e_out = min(p_lim * dt_h, soc_kwh - e_min)
            delivered = e_out * eta_d
            if p_dk >= p_uk and dk_export_cap_kwh > 0:
                to_dk = min(delivered, dk_export_cap_kwh)
                sold_dk_kwh += to_dk; rev_dk += to_dk * p_dk
                delivered -= to_dk; dk_export_cap_kwh -= to_dk
            if delivered > 0:
                sold_uk_kwh += delivered; rev_uk += delivered * p_uk
            soc_kwh -= e_out

        # Charge: cheap hour (from wind)
        if p_lim > 0 and min(p_uk, p_dk) <= charge_th and avail_e > 0 and soc_kwh < e_max:
            room = e_max - soc_kwh
            e_in = min(avail_e, p_lim * dt_h, room / eta_c)
            soc_kwh += e_in * eta_c
            avail_e -= e_in

        # Sell remaining wind
        if avail_e > 0:
            if p_dk >= p_uk and dk_export_cap_kwh > 0:
                to_dk = min(avail_e, dk_export_cap_kwh)
                sold_dk_kwh += to_dk; rev_dk += to_dk * p_dk
                avail_e -= to_dk; dk_export_cap_kwh -= to_dk
            if avail_e > 0:
                sold_uk_kwh += avail_e; rev_uk += avail_e * p_uk
                avail_e = 0.0

        if avail_e > 0:
            curtailed_kwh += avail_e

    served_year_kwh = sold_uk_kwh + sold_dk_kwh
    revenue_year_gbp = rev_uk + rev_dk

    return dict(
        served_year_kwh=served_year_kwh,
        revenue_year_gbp=revenue_year_gbp,
        sold_uk_kwh=sold_uk_kwh,
        sold_dk_kwh=sold_dk_kwh,
        sold_uk_revenue_gbp=rev_uk,
        sold_dk_revenue_gbp=rev_dk,
        curtailed_kwh=curtailed_kwh,
        wind_gen_year_kwh=wind_gen_year_kwh,
        dt_hours=dt_h,
    )

# -----------------------------
# Profit surfaces (hours/capacity)
# -----------------------------
def profit_surface(
    df_aligned: pd.DataFrame,
    h2: Optional[H2Spec],
    wind_kw_grid: np.ndarray,
    hours_grid: np.ndarray,
    power_ratio: float,
    eta_rt: float,
    soc_min: float,
    wind_capex_per_kw: float,
    wind_fom_per_kwyr: float,
    wind_vom_per_mwh: float,
    wind_life_years: int,
    wacc_pct_wind: float,
    batt_capex_e_gbp_per_kwh: float,
    batt_capex_p_gbp_per_kw: float,
    batt_fopex_pct_per_year: float,
    batt_life_years: int,
    wacc_pct_bess: float,
) -> pd.DataFrame:
    if df_aligned is None or df_aligned.empty or len(wind_kw_grid) == 0 or len(hours_grid) == 0:
        return pd.DataFrame()
    crf_wind = capital_recovery_factor(wacc_pct_wind, wind_life_years)
    crf_bess = capital_recovery_factor(wacc_pct_bess, batt_life_years)

    rows = []
    for wind_kw in wind_kw_grid:
        p_nom = max(0.0, power_ratio) * float(wind_kw)
        for hours in hours_grid:
            if hours <= 0:
                batt_p_kw = 0.0; batt_e_kwh = 0.0
            else:
                batt_p_kw = p_nom; batt_e_kwh = batt_p_kw * float(hours)

            batt = BattSpec(batt_p_kw, batt_e_kwh, eta_rt, soc_min)
            res = run_daily_dispatch(df_aligned, float(wind_kw), batt, h2)
            served_kwh = float(res.get("served_year_kwh", 0.0))
            revenue    = float(res.get("revenue_year_gbp", 0.0))
            wind_gen   = float(res.get("wind_gen_year_kwh", served_kwh))

            ann_wind = crf_wind * (wind_capex_per_kw * wind_kw) \
                       + wind_fom_per_kwyr * wind_kw \
                       + wind_vom_per_mwh * (wind_gen / 1000.0)
            capex_bess = batt_capex_e_gbp_per_kwh * batt_e_kwh + batt_capex_p_gbp_per_kw * batt_p_kw
            ann_bess   = crf_bess * capex_bess + batt_fopex_pct_per_year * capex_bess

            cost_year = ann_wind + ann_bess
            profit_gbp = revenue - cost_year
            profit_pct = (profit_gbp / cost_year * 100.0) if cost_year > 0 else 0.0

            rows.append(dict(
                wind_kw=float(wind_kw), hours=float(hours),
                batt_p_kw=batt_p_kw, batt_e_kwh=batt_e_kwh,
                served_year_kwh=served_kwh, wind_gen_year_kwh=wind_gen,
                revenue_year=revenue, cost_year=cost_year,
                profit_gbp=profit_gbp, profit_pct=profit_pct,
            ))
    return pd.DataFrame(rows)

def profit_surface_capacity(
    df_aligned: pd.DataFrame,
    h2: Optional[H2Spec],
    wind_kw_grid: np.ndarray,
    energy_grid_kwh: np.ndarray,
    power_ratio: float,
    eta_rt: float,
    soc_min: float,
    wind_capex_per_kw: float,
    wind_fom_per_kwyr: float,
    wind_vom_per_mwh: float,
    wind_life_years: int,
    wacc_pct_wind: float,
    batt_capex_e_gbp_per_kwh: float,
    batt_capex_p_gbp_per_kw: float,
    batt_fopex_pct_per_year: float,
    batt_life_years: int,
    wacc_pct_bess: float,
) -> pd.DataFrame:
    if df_aligned is None or df_aligned.empty or len(wind_kw_grid) == 0 or len(energy_grid_kwh) == 0:
        return pd.DataFrame()
    crf_wind = capital_recovery_factor(wacc_pct_wind, wind_life_years)
    crf_bess = capital_recovery_factor(wacc_pct_bess, batt_life_years)

    rows = []
    for wind_kw in wind_kw_grid:
        p_nom = max(0.0, power_ratio) * float(wind_kw)
        for e_kwh in energy_grid_kwh:
            if e_kwh <= 0:
                batt_p_kw = 0.0; batt_e_kwh = 0.0; hours = 0.0
            else:
                batt_p_kw = p_nom; batt_e_kwh = float(e_kwh)
                hours = batt_e_kwh / batt_p_kw if batt_p_kw > 0 else np.nan

            batt = BattSpec(batt_p_kw, batt_e_kwh, eta_rt, soc_min)
            res = run_daily_dispatch(df_aligned, float(wind_kw), batt, h2)
            served_kwh = float(res.get("served_year_kwh", 0.0))
            revenue    = float(res.get("revenue_year_gbp", 0.0))
            wind_gen   = float(res.get("wind_gen_year_kwh", served_kwh))

            ann_wind = crf_wind * (wind_capex_per_kw * wind_kw) \
                       + wind_fom_per_kwyr * wind_kw \
                       + wind_vom_per_mwh * (wind_gen / 1000.0)
            capex_bess = batt_capex_e_gbp_per_kwh * batt_e_kwh + batt_capex_p_gbp_per_kw * batt_p_kw
            ann_bess   = crf_bess * capex_bess + batt_fopex_pct_per_year * capex_bess

            cost_year = ann_wind + ann_bess
            profit_gbp = revenue - cost_year
            profit_pct = (profit_gbp / cost_year * 100.0) if cost_year > 0 else 0.0

            rows.append(dict(
                wind_kw=float(wind_kw), hours=float(hours),
                batt_p_kw=batt_p_kw, batt_e_kwh=batt_e_kwh,
                served_year_kwh=served_kwh, wind_gen_year_kwh=wind_gen,
                revenue_year=revenue, cost_year=cost_year,
                profit_gbp=profit_gbp, profit_pct=profit_pct,
            ))
    return pd.DataFrame(rows)
