import io
import math
import os
import re
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import yaml


# ======================== Robust Tabular Parsing ========================

def _is_excel_bytes(b: bytes) -> bool:
    return len(b) >= 4 and b[:4] == b"PK\x03\x04"


def _read_tabular_forgiving(uploaded_bytes: bytes) -> pd.DataFrame:
    if _is_excel_bytes(uploaded_bytes):
        try:
            import openpyxl  # noqa: F401
            bio = io.BytesIO(uploaded_bytes)
            df = pd.read_excel(bio, sheet_name=0, engine="openpyxl")
            if isinstance(df, dict):
                df = list(df.values())[0]
            if df.shape[1] < 2:
                raise ValueError("Excel file must have at least 2 columns.")
            return df
        except ImportError:
            raise ValueError(
                "This file looks like Excel. Install:\n"
                "  conda install -c conda-forge openpyxl -y"
            )
        except Exception as e:
            raise ValueError(f"Could not read Excel: {e}")

    tried: List[str] = []
    for enc in [None, "utf-8", "utf-8-sig", "cp1252", "latin1"]:
        for header in ["infer", None]:
            try:
                bio = io.BytesIO(uploaded_bytes)
                kwargs = dict(sep=None, engine="python")
                if enc is not None:
                    kwargs["encoding"] = enc
                try:
                    df = pd.read_csv(
                        bio,
                        header=None if header is None else "infer",
                        encoding_errors="ignore",
                        **kwargs,
                    )
                except TypeError:
                    df = pd.read_csv(
                        bio,
                        header=None if header is None else "infer",
                        **kwargs,
                    )
                if df.shape[1] >= 2:
                    return df
            except Exception as e:
                tried.append(
                    f"csv encoding={enc or 'default'}, header={'infer' if header!='None' else 'None'} -> {type(e).__name__}"
                )
                continue

    for enc in ["utf-8", "cp1252", "latin1"]:
        try:
            text = uploaded_bytes.decode(enc, errors="ignore")
            sio = io.StringIO(text)
            try:
                df = pd.read_csv(sio, sep=None, engine="python", header="infer")
            except Exception:
                sio.seek(0)
                df = pd.read_csv(sio, sep=None, engine="python", header=None)
            if df.shape[1] >= 2:
                return df
        except Exception as e:
            tried.append(f"text-decode({enc}, ignore) -> {type(e).__name__}")
            continue

    raise ValueError(
        "Could not read CSV with common encodings. Tried:\n  - "
        + "\n  - ".join(tried)
        + "\nPlease resave as UTF-8 CSV or install openpyxl for .xlsx."
    )


def _clean_numeric_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(r"[^\d\.\-eE+]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def _pick_dt_val_cols(df: pd.DataFrame) -> Tuple[str, str]:
    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError("Data must have at least two columns.")

    stats = {}
    for c in cols:
        s = df[c]
        dtv = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False)
        if float(dtv.notna().mean()) < 0.5:
            dtv = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False, dayfirst=True)
        dt_rate = float(dtv.notna().mean())
        numv = _clean_numeric_series(s)
        num_rate = float(numv.notna().mean())
        stats[c] = dict(dt_rate=dt_rate, num_rate=num_rate)

    dt_keywords = ["time", "date", "timestamp", "ts", "start", "end", "datetime"]
    dt_name_cands = [c for c in cols if any(k in str(c).lower() for k in dt_keywords)]
    if dt_name_cands:
        dt_col = max(dt_name_cands, key=lambda c: stats[c]["dt_rate"])
        if stats[dt_col]["dt_rate"] >= 0.2:
            rest = [c for c in cols if c != dt_col]
            val_col = max(rest, key=lambda c: stats[c]["num_rate"])
            return dt_col, val_col

    best_score = -1.0
    best_pair = None
    for dt_col in cols:
        for val_col in cols:
            if dt_col == val_col:
                continue
            st_d, st_v = stats[dt_col], stats[val_col]
            if st_d["dt_rate"] < 0.5:
                continue
            if st_d["num_rate"] > 0.8:
                continue
            if st_v["num_rate"] < 0.5:
                continue
            score = st_d["dt_rate"] - 0.5 * st_d["num_rate"] + st_v["num_rate"] - 0.5 * st_v["dt_rate"]
            if score > best_score:
                best_score = score
                best_pair = (dt_col, val_col)

    if best_pair is not None:
        return best_pair
    if dt_name_cands:
        dt_col = dt_name_cands[0]
        val_col = [c for c in cols if c != dt_col][0]
    else:
        dt_col, val_col = cols[0], cols[1]
    return dt_col, val_col


def _parse_datetime_with_optional_year(s: pd.Series, default_year: int = 2023) -> pd.Series:
    dtv = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False)
    if float(dtv.notna().mean()) < 0.5:
        dtv = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False, dayfirst=True)
    if float(dtv.notna().mean()) >= 0.5:
        return dtv

    pat = re.compile(r"^\s*[A-Za-z]{3}\s+\d{1,2},\s+\d{1,2}:\d{2}\s*(am|pm)\s*$", re.IGNORECASE)
    s2 = s.astype(str).str.strip()
    mask = s2.str.match(pat)
    if mask.any():
        s_with_year = s2.mask(mask, s2 + f", {default_year}")
        dtv2 = pd.to_datetime(s_with_year, errors="coerce", infer_datetime_format=True, utc=False)
        if float(dtv2.notna().mean()) < 0.5:
            dtv2 = pd.to_datetime(s_with_year, errors="coerce", infer_datetime_format=True, utc=False, dayfirst=True)
        return dtv2
    return dtv


def _localize_london_safe(dts: pd.Series) -> pd.Series:
    return dts.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


# ======================== Price Units Detection ========================

def detect_price_units(price_series: pd.Series) -> Tuple[pd.Series, str]:
    s = pd.to_numeric(price_series, errors="coerce").astype(float)
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0:
        return price_series, "unknown"

    med = float(np.nanmedian(s))
    label = "£/kWh"

    if med >= 100.0:
        out = price_series.astype(float) / 1000.0
        label = "£/MWh → £/kWh"
        return out, label

    if 10.0 <= med < 100.0:
        out = price_series.astype(float) / 100.0
        label = "p/kWh → £/kWh"
        return out, label

    return price_series.astype(float), label


# ======================== Finance & Helpers ========================

def crf(rate: float, life_years: int) -> float:
    r, n = rate, life_years
    return (r * (1 + r) ** n) / ((1 + r) ** n - 1)


@dataclass
class BatteryModule:
    name: str
    power_kw: float
    energy_kwh: float
    round_trip_eff: float


@dataclass
class Inputs:
    wind_series_kw: pd.Series
    demand_series_kw: pd.Series
    turbine_kw: float
    farm_size: int
    wind_upper_kw: float
    wind_points: int
    module: BatteryModule
    include_h2: bool
    sec_kwh_per_kg: float
    max_modules_override: Optional[int] = None
    price_kwh: Optional[pd.Series] = None
    price_low_q: float = 0.25
    price_high_q: float = 0.75
    h2_price_per_kg: Optional[float] = None
    ten_year_discount_rate: Optional[float] = None
    capex_wind_per_kw: Optional[float] = None
    fom_wind_per_kw_yr: Optional[float] = None
    vom_wind_per_mwh: Optional[float] = None
    unmet_band_pp: float = 0.2
    # Performance
    max_hours: Optional[int] = 8760
    modules_points: int = 10
    hard_cap_modules: int = 60
    # Price-aware flags
    credit_served_as_avoided: bool = True
    allow_grid_export: bool = True
    # Per-turbine input toggle (optional future use)
    series_is_single_turbine: bool = False


def load_defaults() -> Dict[str, Any]:
    return {
        "ui_defaults": {
            "wind_upper_bound_kw": 5_000_000.0,
            "wind_points": 15,
            "unmet_band_pp": 0.2,
            "price_low_quantile": 0.25,
            "price_high_quantile": 0.75,
            "max_hours": 8760,
            "modules_points": 10,
            "hard_cap_modules": 60,
        },
        "electrolyzer": {
            "default_sec_kwh_per_kg": 52.5,
        },
        "battery_modules": [
            {"name": "0.5 MW / 1 MWh", "power_kw": 500.0,  "energy_kwh": 1000.0, "round_trip_eff": 0.92},
            {"name": "1 MW / 2 MWh",   "power_kw": 1000.0, "energy_kwh": 2000.0, "round_trip_eff": 0.92},
            {"name": "2 MW / 4 MWh",   "power_kw": 2000.0, "energy_kwh": 4000.0, "round_trip_eff": 0.92},
        ],
        "finance_defaults": {
            "discount_rate": 0.07,
            "capex_wind_per_kw": 1350.0,
            "fom_wind_per_kw_yr": 45.0,
            "vom_wind_per_mwh": 2.0,
        },
    }


def build_cf_series(wind_series_kw: pd.Series, turbine_kw: float, farm_size: int,
                    series_is_single_turbine: bool = False) -> pd.Series:
    base_kw = turbine_kw * (1 if series_is_single_turbine else max(1, farm_size))
    if base_kw <= 0:
        raise ValueError("Normalization base must be > 0.")
    cf = (wind_series_kw / base_kw).clip(lower=0.0, upper=1.2)
    cf.name = "cf"
    return cf


# ======================== Battery & Dispatch ========================

def battery_step(
    soc_kwh: float,
    surplus_kw: float,
    deficit_kw: float,
    power_kw: float,
    energy_kwh: float,
    eta_rt: float,
) -> Tuple[float, float, float]:
    if energy_kwh <= 0 or power_kw <= 0 or eta_rt <= 0:
        return soc_kwh, 0.0, 0.0

    eta_c = math.sqrt(eta_rt)
    eta_d = math.sqrt(eta_rt)

    charge_add_kwh = 0.0
    discharge_deliv_kwh = 0.0

    if surplus_kw > 0 and soc_kwh < energy_kwh:
        e_in_max = min(surplus_kw, power_kw)
        addable = min(energy_kwh - soc_kwh, e_in_max * eta_c)
        if addable > 0:
            charge_add_kwh = addable
            soc_kwh += addable

    if deficit_kw > 0 and soc_kwh > 0:
        deliverable = min(deficit_kw, power_kw, soc_kwh * eta_d)
        if deliverable > 0:
            discharge_deliv_kwh = deliverable
            soc_kwh -= (deliverable / eta_d)

    soc_kwh = max(0.0, min(soc_kwh, energy_kwh))
    return soc_kwh, charge_add_kwh, discharge_deliv_kwh


def dispatch_one_run(
    df: pd.DataFrame,
    wind_capacity_kw: float,
    module: BatteryModule,
    n_modules: int,
    include_h2: bool,
    price_kwh: Optional[pd.Series] = None,
    price_low: Optional[float] = None,
    price_high: Optional[float] = None,
    sec_kwh_per_kg: float = 52.5,
    record_timeseries: bool = False,
) -> Dict[str, Any]:
    # (Scenario A: price is ignored; standard demand-first behaviour)
    cf = df["cf"].values
    demand = df["demand_kw"].values
    T = len(df)

    wind_kw = cf * wind_capacity_kw
    use_batt = (n_modules > 0 and module.power_kw > 0 and module.energy_kwh > 0 and module.round_trip_eff > 0)

    soc = 0.0
    batt_power_kw = module.power_kw * n_modules
    batt_energy_kwh = module.energy_kwh * n_modules
    eta_rt = module.round_trip_eff

    served_kwh = 0.0
    unmet_kwh = 0.0
    curtailed_kwh = 0.0
    batt_throughput_kwh = 0.0

    surplus_after_batt = np.zeros(T)
    soc_series = np.zeros(T) if record_timeseries else None

    for t in range(T):
        w = max(0.0, float(wind_kw[t]))
        d = max(0.0, float(demand[t]))
        discharge_deliv = 0.0
        charge_add = 0.0

        used = min(w, d)
        w -= used
        d -= used

        if use_batt and d > 1e-9:
            discharge_need = d
            soc, _, discharge_deliv = battery_step(
                soc, surplus_kw=0.0, deficit_kw=discharge_need,
                power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
            )
            d -= discharge_deliv
            batt_throughput_kwh += discharge_deliv

        if use_batt and w > 1e-9:
            charge_allow = w
            soc, charge_add, _ = battery_step(
                soc, surplus_kw=charge_allow, deficit_kw=0.0,
                power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
            )
            eta_c = math.sqrt(eta_rt) if eta_rt > 0 else 1.0
            consumed = min(charge_add / max(eta_c, 1e-6), w)
            w -= consumed
            batt_throughput_kwh += charge_add

        surplus_after_batt[t] = w
        if record_timeseries:
            soc_series[t] = soc

        if w > 1e-9:
            curtailed_kwh += w
        if d > 1e-9:
            unmet_kwh += d

        served_kwh += (used + discharge_deliv)

    total_demand_kwh = float(df["demand_kw"].sum())
    unmet_pct = (unmet_kwh / total_demand_kwh * 100.0) if total_demand_kwh > 0 else 0.0
    curtailed_pct = (curtailed_kwh / max(np.sum(wind_kw), 1e-6) * 100.0)
    batt_cycles = 0.0
    if use_batt and batt_energy_kwh > 0:
        batt_cycles = batt_throughput_kwh / (2.0 * batt_energy_kwh)

    out = dict(
        served_kwh=served_kwh,
        unmet_kwh=unmet_kwh,
        unmet_pct=unmet_pct,
        curtailed_kwh=curtailed_kwh,
        curtailed_pct=curtailed_pct,
        batt_cycles_approx=batt_cycles,
        surplus_after_batt_kw=surplus_after_batt,
        wind_kw_series=wind_kw,
    )
    if record_timeseries:
        out["soc_kwh_series"] = soc_series
    return out


def dispatch_one_run_price(
    df: pd.DataFrame,
    wind_capacity_kw: float,
    module: BatteryModule,
    n_modules: int,
    include_h2: bool,
    price_kwh: pd.Series,
    price_low: float,
    price_high: float,
    sec_kwh_per_kg: float = 52.5,
    credit_served_as_avoided: bool = True,
    allow_grid_export: bool = True,
) -> Dict[str, Any]:
    """
    Price-aware dispatch:
      - Always serve demand first (wind -> batt discharge).
      - If price HIGH: export surplus AND optionally discharge battery to grid.
      - If price LOW: charge battery; use remaining surplus for H2 (if enabled).
      - MID: charge battery with surplus; export leftover (or H2 if export disabled).
    Revenue:
      - avoided purchase for demand served (optional),
      - grid export @ hourly price,
      - H2 revenue (energy/SEC * H2 price) -> only computed by caller (needs price).
    """
    cf = df["cf"].values
    demand = df["demand_kw"].values
    price = price_kwh.values
    T = len(df)

    wind_kw = cf * wind_capacity_kw
    use_batt = (n_modules > 0 and module.power_kw > 0 and module.energy_kwh > 0 and module.round_trip_eff > 0)

    soc = 0.0
    batt_power_kw = module.power_kw * n_modules
    batt_energy_kwh = module.energy_kwh * n_modules
    eta_rt = module.round_trip_eff

    served_kwh = 0.0
    unmet_kwh = 0.0
    curtailed_kwh = 0.0
    batt_throughput_kwh = 0.0

    grid_kwh = 0.0
    grid_revenue = 0.0
    avoided_revenue = 0.0
    h2_energy_kwh = 0.0

    for t in range(T):
        w = max(0.0, float(wind_kw[t]))
        d = max(0.0, float(demand[t]))
        p = float(price[t]) if np.isfinite(price[t]) else 0.0

        # 1) Serve demand from wind
        used = min(w, d)
        w -= used
        d -= used
        served_kwh += used
        if credit_served_as_avoided:
            avoided_revenue += used * p

        # 2) Battery discharge to demand
        if use_batt and d > 1e-9:
            soc, _, discharge_deliv = battery_step(
                soc, surplus_kw=0.0, deficit_kw=d,
                power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
            )
            d -= discharge_deliv
            served_kwh += discharge_deliv
            batt_throughput_kwh += discharge_deliv
            if credit_served_as_avoided:
                avoided_revenue += discharge_deliv * p

        # Track unmet if demand still > 0
        if d > 1e-9:
            unmet_kwh += d

        # 3) Price-based actions for surplus 'w' and battery
        if p >= price_high:
            # Discharge battery to grid (after demand), plus export any wind surplus
            if use_batt and soc > 0:
                soc, _, dis_to_grid = battery_step(
                    soc, surplus_kw=0.0, deficit_kw=batt_power_kw,
                    power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
                )
                if dis_to_grid > 0:
                    grid_kwh += dis_to_grid
                    grid_revenue += dis_to_grid * p
                    batt_throughput_kwh += dis_to_grid

            if w > 0:
                if allow_grid_export:
                    grid_kwh += w
                    grid_revenue += w * p
                else:
                    curtailed_kwh += w
                w = 0.0

        elif p <= price_low:
            # Charge battery first, then use remaining for H2 (if enabled), else export/curtail
            if use_batt and w > 0:
                soc, charge_add, _ = battery_step(
                    soc, surplus_kw=w, deficit_kw=0.0,
                    power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
                )
                eta_c = math.sqrt(eta_rt) if eta_rt > 0 else 1.0
                consumed = min(charge_add / max(eta_c, 1e-6), w)
                w -= consumed
                batt_throughput_kwh += charge_add

            if w > 0:
                if include_h2:
                    h2_energy_kwh += w
                    w = 0.0
                else:
                    if allow_grid_export:
                        grid_kwh += w
                        grid_revenue += w * p
                    else:
                        curtailed_kwh += w
                    w = 0.0

        else:
            # MID: charge battery with surplus; then export leftover; H2 only if export disabled
            if use_batt and w > 0:
                soc, charge_add, _ = battery_step(
                    soc, surplus_kw=w, deficit_kw=0.0,
                    power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
                )
                eta_c = math.sqrt(eta_rt) if eta_rt > 0 else 1.0
                consumed = min(charge_add / max(eta_c, 1e-6), w)
                w -= consumed
                batt_throughput_kwh += charge_add

            if w > 0:
                if allow_grid_export:
                    grid_kwh += w
                    grid_revenue += w * p
                elif include_h2:
                    h2_energy_kwh += w
                else:
                    curtailed_kwh += w
                w = 0.0

    total_demand_kwh = float(df["demand_kw"].sum())
    unmet_pct = (unmet_kwh / total_demand_kwh * 100.0) if total_demand_kwh > 0 else 0.0
    batt_cycles = 0.0
    if use_batt and batt_energy_kwh > 0:
        batt_cycles = batt_throughput_kwh / (2.0 * batt_energy_kwh)

    return dict(
        served_kwh=served_kwh,
        unmet_kwh=unmet_kwh,
        unmet_pct=unmet_pct,
        curtailed_kwh=curtailed_kwh,
        batt_cycles_approx=batt_cycles,
        grid_export_kwh=grid_kwh,
        grid_revenue_pounds=grid_revenue,
        avoided_revenue_pounds=avoided_revenue,
        h2_energy_kwh=h2_energy_kwh,  # kg = energy/SEC (computed by caller when price known)
    )


# ======================== Alignment & Utilities ========================

def align_intersection(series_list) -> pd.DataFrame:
    df = pd.concat(series_list, axis=1, join="inner")
    df = df.dropna(how="any").sort_index()
    return df


def _df_from_index_sample(cf: pd.Series, demand_kw: pd.Series, price_kwh: Optional[pd.Series]) -> pd.DataFrame:
    L = min(len(cf), len(demand_kw), len(price_kwh) if price_kwh is not None else len(cf))
    if L <= 0:
        raise ValueError("All input series are empty after parsing; cannot build sample alignment.")
    base_idx = pd.date_range("2000-01-01", periods=int(L), freq="H", tz="UTC")
    cfv = cf.sort_index().values[:L]
    dv = demand_kw.sort_index().values[:L]
    data = {"cf": cfv, "demand_kw": dv}
    if price_kwh is not None:
        pv = price_kwh.sort_index().values[:L]
        data["price_kwh"] = pv
    return pd.DataFrame(data, index=base_idx)


def align_auto(cf: pd.Series,
               demand_kw: pd.Series,
               price_kwh: Optional[pd.Series] = None,
               min_overlap_hours_for_ok: int = 720,
               min_overlap_hours_for_use: int = 168) -> Tuple[pd.DataFrame, str, int]:
    parts = [cf.rename("cf"), demand_kw.rename("demand_kw")]
    if price_kwh is not None:
        parts.append(price_kwh.rename("price_kwh"))
    inter = align_intersection(parts)
    overlap = len(inter)

    if overlap >= min_overlap_hours_for_ok:
        return inter, "intersection", overlap
    if overlap >= min_overlap_hours_for_use:
        return inter, "short_intersection", overlap
    sample_df = _df_from_index_sample(cf, demand_kw, price_kwh)
    return sample_df, "sample_index", overlap


# ======================== Surface Builder ========================

def _finite(x, default=0.0) -> float:
    try:
        xf = float(x)
        return xf if np.isfinite(xf) else default
    except Exception:
        return default


def compute_safe_max_modules(cf: pd.Series, demand_kw: pd.Series, module: BatteryModule, wind_upper_kw: float) -> int:
    if len(cf) == 0 or len(demand_kw) == 0:
        return 0

    pk = _finite(getattr(module, "power_kw", 0.0), 0.0)
    ek = _finite(getattr(module, "energy_kwh", 0.0), 0.0)
    rte = _finite(getattr(module, "round_trip_eff", 0.0), 0.0)
    rte = max(0.0, min(rte, 1.0))

    W = cf.values * max(_finite(wind_upper_kw, 0.0), 0.0)
    D = demand_kw.values
    if W.size == 0 or D.size == 0:
        return 0

    R = D - W
    if R.size == 0:
        return 0

    R = np.where(np.isfinite(R), R, 0.0)

    P_dis = float(np.max(np.clip(R, 0, None))) if R.size else 0.0
    P_ch  = float(np.max(np.clip(-R, 0, None))) if R.size else 0.0

    eta_c = math.sqrt(rte) if rte > 0 else 1.0
    eta_d = math.sqrt(rte) if rte > 0 else 1.0

    if pk > 0:
        n_dis = math.ceil(P_dis / max(pk * max(eta_d, 1e-6), 1e-6)) if P_dis > 0 else 0
        n_ch  = math.ceil(P_ch  / max(pk / max(eta_c, 1e-6), 1e-6)) if P_ch  > 0 else 0
        n_p = max(n_dis, n_ch)
    else:
        n_p = 0

    if ek > 0 and rte > 0:
        S = np.cumsum(R)
        e_span = float(np.nanmax(S) - np.nanmin(S)) if S.size else 0.0
        e_req  = e_span / max(rte, 1e-6)
        n_e = math.ceil(e_req / max(ek, 1e-6)) if e_req > 0 else 0
    else:
        n_e = 0

    n = max(n_p, n_e)
    if not np.isfinite(n):
        n = 0
    return int(min(max(n, 0), 2000))


def annualize_energy(df: pd.DataFrame, energy_kwh: float) -> float:
    hours = len(df)
    if hours <= 0:
        return energy_kwh
    scale = 8760.0 / hours
    return energy_kwh * scale


def cost_of_energy_10y(
    served_kwh: float,
    wind_capacity_kw: float,
    rate: float,
    capex_wind_per_kw: float,
    fom_wind_per_kw_yr: float,
    vom_wind_per_mwh: float,
    df: pd.DataFrame,
) -> Optional[float]:
    if any(v is None for v in [rate, capex_wind_per_kw, fom_wind_per_kw_yr, vom_wind_per_mwh]):
        return None
    served_year_kwh = annualize_energy(df, served_kwh)
    if served_year_kwh <= 0:
        return None
    c = crf(rate, 10) * capex_wind_per_kw * wind_capacity_kw \
        + fom_wind_per_kw_yr * wind_capacity_kw \
        + vom_wind_per_mwh * (served_year_kwh / 1000.0)
    return (c / served_year_kwh) * 1000.0  # £/MWh


def pick_mode1_balanced(surface_A: pd.DataFrame, band_pp: float = 0.2) -> Tuple[float, int, float]:
    if surface_A.empty:
        raise ValueError("Surface A is empty.")
    min_unmet = float(surface_A["unmet_pct"].min())
    eligible = surface_A[surface_A["unmet_pct"] <= (min_unmet + band_pp)].copy()
    elig_nonan = eligible[eligible["coe_10y_pounds_per_mwh"].notna()]
    if len(elig_nonan) > 0:
        row = elig_nonan.loc[elig_nonan["coe_10y_pounds_per_mwh"].idxmin()]
    else:
        row = eligible.loc[eligible["unmet_pct"].idxmin()]
    return float(row["wind_kw"]), int(row["modules"]), float(min_unmet)


def size_electrolyzer_from_surplus(
    surplus_after_batt_kw: np.ndarray,
    method: str = "percentile",
    target: float = 0.9,
    sec_kwh_per_kg: float = 52.5,
) -> Dict[str, float]:
    s = np.array(surplus_after_batt_kw, dtype=float)
    s = np.where(np.isfinite(s), s, 0.0)
    pos = np.clip(s, 0.0, None)
    if pos.size == 0:
        return {"electrolyzer_kw": 0.0, "avg_h2_kg_per_h": 0.0}
    if method == "percentile":
        p = float(np.nanpercentile(pos, target * 100.0))
        el_kw = max(0.0, p)
    else:
        el_kw = float(np.nanmax(pos))
    avg_h2_kg_per_h = float(np.nanmean(pos) / max(sec_kwh_per_kg, 1e-6))
    return {"electrolyzer_kw": el_kw, "avg_h2_kg_per_h": avg_h2_kg_per_h}


def run_surfaces(inp: Inputs) -> Dict[str, Any]:
    cf = build_cf_series(inp.wind_series_kw, inp.turbine_kw, inp.farm_size,
                         series_is_single_turbine=inp.series_is_single_turbine)

    df, mode, overlap = align_auto(
        cf, inp.demand_series_kw, inp.price_kwh,
        min_overlap_hours_for_ok=720,
        min_overlap_hours_for_use=168
    )

    if inp.max_hours is not None and len(df) > int(inp.max_hours):
        df = df.iloc[: int(inp.max_hours)].copy()

    wind_caps = np.linspace(100.0, max(inp.wind_upper_kw, 100.0), int(max(2, inp.wind_points)))

    safe_max = compute_safe_max_modules(cf=df["cf"], demand_kw=df["demand_kw"],
                                        module=inp.module, wind_upper_kw=max(inp.wind_upper_kw, 100.0))

    eff_cap = safe_max
    if inp.hard_cap_modules is not None:
        eff_cap = min(eff_cap, int(max(0, inp.hard_cap_modules)))
    if inp.max_modules_override is not None and inp.max_modules_override >= 0:
        eff_cap = min(eff_cap, int(inp.max_modules_override))
    eff_cap = max(1, int(eff_cap))

    modules_points = max(1, int(inp.modules_points))
    if modules_points == 1:
        modules_grid = [0]
    else:
        modules_grid = np.unique(np.round(np.linspace(0, eff_cap, modules_points)).astype(int)).tolist()
        if modules_grid[0] != 0:
            modules_grid = [0] + modules_grid

    price_low = price_high = None
    if "price_kwh" in df.columns:
        ql = np.nanquantile(df["price_kwh"].values, min(max(inp.price_low_q, 0.0), 1.0))
        qh = np.nanquantile(df["price_kwh"].values, min(max(inp.price_high_q, 0.0), 1.0))
        if qh <= ql:
            qh = ql + 1e-6
        price_low, price_high = float(ql), float(qh)

    A_rows, B_rows = [], []
    for cap in wind_caps:
        for nmod in modules_grid:
            resA = dispatch_one_run(
                df=df[["cf", "demand_kw"]],
                wind_capacity_kw=cap,
                module=inp.module,
                n_modules=int(nmod),
                include_h2=inp.include_h2,
                price_kwh=None,
                price_low=None,
                price_high=None,
                sec_kwh_per_kg=inp.sec_kwh_per_kg,
                record_timeseries=False,
            )
            coeA = cost_of_energy_10y(
                served_kwh=resA["served_kwh"],
                wind_capacity_kw=cap,
                rate=inp.ten_year_discount_rate,
                capex_wind_per_kw=inp.capex_wind_per_kw,
                fom_wind_per_kw_yr=inp.fom_wind_per_kw_yr,
                vom_wind_per_mwh=inp.vom_wind_per_mwh,
                df=df,
            )
            A_rows.append({
                "wind_kw": cap,
                "modules": int(nmod),
                "served_kwh": resA["served_kwh"],
                "unmet_pct": resA["unmet_pct"],
                "curtail_pct": resA["curtailed_pct"],
                "batt_cycles": resA["batt_cycles_approx"],
                "coe_10y_pounds_per_mwh": coeA,
            })

            if "price_kwh" in df.columns:
                resB = dispatch_one_run_price(
                    df=df[["cf", "demand_kw", "price_kwh"]],
                    wind_capacity_kw=cap,
                    module=inp.module,
                    n_modules=int(nmod),
                    include_h2=inp.include_h2,
                    price_kwh=df["price_kwh"],
                    price_low=price_low,
                    price_high=price_high,
                    sec_kwh_per_kg=inp.sec_kwh_per_kg,
                    credit_served_as_avoided=inp.credit_served_as_avoided,
                    allow_grid_export=inp.allow_grid_export,
                )
                coeB = cost_of_energy_10y(
                    served_kwh=resB["served_kwh"],
                    wind_capacity_kw=cap,
                    rate=inp.ten_year_discount_rate,
                    capex_wind_per_kw=inp.capex_wind_per_kw,
                    fom_wind_per_kw_yr=inp.fom_wind_per_kw_yr,
                    vom_wind_per_mwh=inp.vom_wind_per_mwh,
                    df=df,
                )

                # Revenues
                h2_rev = 0.0
                if inp.include_h2 and inp.h2_price_per_kg is not None and inp.h2_price_per_kg > 0:
                    h2_kg = resB["h2_energy_kwh"] / max(inp.sec_kwh_per_kg, 1e-6)
                    h2_rev = h2_kg * inp.h2_price_per_kg
                total_rev = resB["grid_revenue_pounds"] + resB["avoided_revenue_pounds"] + h2_rev

                # Annualised wind cost from CoE
                profit_pct = None
                if coeB is not None:
                    served_year_kwh = annualize_energy(df, resB["served_kwh"])
                    annual_wind_cost = (coeB / 1000.0) * served_year_kwh
                    if annual_wind_cost > 0:
                        profit_pct = (total_rev - annual_wind_cost) / annual_wind_cost * 100.0

                B_rows.append({
                    "wind_kw": cap,
                    "modules": int(nmod),
                    "served_kwh": resB["served_kwh"],
                    "unmet_pct": resB["unmet_pct"],
                    "grid_export_kwh": resB["grid_export_kwh"],
                    "grid_revenue_pounds": resB["grid_revenue_pounds"],
                    "avoided_revenue_pounds": resB["avoided_revenue_pounds"],
                    "h2_energy_kwh": resB["h2_energy_kwh"],
                    "profit_pct": profit_pct,
                })

    A = pd.DataFrame(A_rows)
    B = pd.DataFrame(B_rows) if B_rows else None
    return dict(
        df=df,
        surface_A=A,
        surface_B=B,
        safe_max_modules=safe_max,
        effective_max_modules=eff_cap,
        modules_grid=modules_grid,
        alignment_mode=mode,
        overlap_hours=overlap,
        hours=len(df),
    )
