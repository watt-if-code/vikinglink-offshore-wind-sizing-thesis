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
    # XLSX/Excel files are ZIPs and start with 'PK\x03\x04'
    return len(b) >= 4 and b[:4] == b"PK\x03\x04"


def _read_tabular_forgiving(uploaded_bytes: bytes) -> pd.DataFrame:
    """
    Read 2+ column tabular data from CSV or Excel bytes, being forgiving about:
      - Encodings (utf-8, utf-8-sig, cp1252, latin1)
      - No header vs header
      - Unknown delimiter (sniffed)
      - Excel workbooks (requires openpyxl)
    Returns a DataFrame with ALL columns (we'll choose the datetime & value columns later).
    """
    # Excel fast-path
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
                "This file looks like an Excel workbook. Please install Excel support:\n"
                "  conda install -c conda-forge openpyxl -y"
            )
        except Exception as e:
            raise ValueError(f"Could not read Excel file: {e}")

    # CSV attempts with various encodings and header modes
    tried: List[str] = []
    for enc in [None, "utf-8", "utf-8-sig", "cp1252", "latin1"]:
        for header in ["infer", None]:
            try:
                bio = io.BytesIO(uploaded_bytes)
                kwargs = dict(sep=None, engine="python")
                if enc is not None:
                    kwargs["encoding"] = enc
                # Some pandas versions accept encoding_errors:
                try:
                    df = pd.read_csv(bio, header=None if header is None else "infer",
                                     encoding_errors="ignore", **kwargs)
                except TypeError:
                    df = pd.read_csv(bio, header=None if header is None else "infer", **kwargs)
                if df.shape[1] >= 2:
                    return df
            except Exception as e:
                tried.append(f"csv encoding={enc or 'default'}, header={'infer' if header!='None' else 'None'} -> {type(e).__name__}")
                continue

    # Fallback: decode text ignoring bad bytes, then parse again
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
        + "\nPlease resave the file as UTF-8 CSV or install Excel support (openpyxl) if it's an .xlsx."
    )


def _clean_numeric_series(s: pd.Series) -> pd.Series:
    """
    Coerce a text series to numeric by stripping currency, units, commas, etc.
    Keeps digits, signs, decimal points, scientific notation.
    """
    s = s.astype(str).str.replace(r"[^\d\.\-eE+]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def _pick_dt_val_cols(df: pd.DataFrame) -> Tuple[str, str]:
    """
    Choose the most likely datetime column and numeric value column from ANY number of columns.
    Heuristics:
      - Prefer column names containing: time, date, timestamp, start, end, datetime
      - Datetime candidate must parse as datetime for a decent fraction and NOT look numeric
      - Value candidate must parse as numeric for a decent fraction
    """
    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError("Data must have at least two columns.")

    # Build parse stats
    stats = {}
    for c in cols:
        s = df[c]
        dtv = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False)
        dt_rate = float(dtv.notna().mean())
        numv = _clean_numeric_series(s)
        num_rate = float(numv.notna().mean())
        stats[c] = dict(dt_rate=dt_rate, num_rate=num_rate)

    # Name-based hint for datetime
    dt_keywords = ["time", "date", "timestamp", "ts", "start", "end", "datetime"]
    dt_name_cands = [c for c in cols if any(k in str(c).lower() for k in dt_keywords)]
    if dt_name_cands:
        dt_col = max(dt_name_cands, key=lambda c: stats[c]["dt_rate"])
        if stats[dt_col]["dt_rate"] >= 0.2:
            rest = [c for c in cols if c != dt_col]
            val_col = max(rest, key=lambda c: stats[c]["num_rate"])
            return dt_col, val_col

    # Score-based fallback with constraints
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
        return dt_col, val_col

    # Absolute fallback
    return cols[0], cols[1]


def _parse_datetime_with_optional_year(s: pd.Series, default_year: int = 2023) -> pd.Series:
    """
    Parse datetime, and if parsing is poor, try assuming a missing year for strings like 'Jan 1, 12:00 am'.
    """
    dtv = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False)
    if float(dtv.notna().mean()) >= 0.5:
        return dtv

    pat = re.compile(r"^\s*[A-Za-z]{3}\s+\d{1,2},\s+\d{1,2}:\d{2}\s*(am|pm)\s*$", re.IGNORECASE)
    s2 = s.astype(str).str.strip()
    mask = s2.str.match(pat)
    if mask.any():
        s_with_year = s2.mask(mask, s2 + f", {default_year}")
        dtv2 = pd.to_datetime(s_with_year, errors="coerce", infer_datetime_format=True, utc=False)
        return dtv2

    return dtv


def _localize_london_safe(dts: pd.Series) -> pd.Series:
    """
    Localize naive datetimes to Europe/London, safely handling DST transitions:
      - ambiguous times -> NaT
      - nonexistent times -> shift_forward
    Then convert to UTC.
    """
    return dts.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


def load_two_col_csv(uploaded_bytes: bytes) -> pd.Series:
    """
    Load a two-column time series (datetime, value) from CSV or Excel into an hourly UTC Series.
      - Value is kW for wind/demand; price unit detection handled separately.
      - If timestamps are naive, assume Europe/London then convert to UTC (robust to DST).
      - Robust to encodings, swapped columns, separators, Excel files, and missing-year formats.
    """
    raw = _read_tabular_forgiving(uploaded_bytes)
    dt_col, val_col = _pick_dt_val_cols(raw)

    # Parse datetime (with missing-year fallback)
    dt = _parse_datetime_with_optional_year(raw[dt_col], default_year=2023)

    # Localize/convert to UTC
    if hasattr(dt.dt, "tz") and dt.dt.tz is None:
        dt = _localize_london_safe(dt)
    else:
        dt = dt.dt.tz_convert("UTC")

    # Coerce numeric value
    val = _clean_numeric_series(raw[val_col])

    # Build Series, drop rows where either is NaN
    s = pd.Series(val.values, index=dt)
    s = s[~s.index.isna() & s.notna()]

    # Aggregate to hourly, dedupe and fill tiny gaps (≤ 2h)
    s = s.groupby(level=0).mean().sort_index()
    s = s.resample("1H").mean()
    s = s.interpolate(limit=2)
    return s


def detect_price_units(price_series: pd.Series) -> Tuple[pd.Series, str]:
    """Return price in £/kWh and a label describing the conversion."""
    m = price_series.mean()
    if pd.isna(m):
        raise ValueError("Price series has no valid values.")
    if m < 1.0:
        return price_series.astype(float), "£/kWh"
    else:
        return (price_series.astype(float) / 1000.0), "£/MWh → £/kWh"


def align_intersection(series_list) -> pd.DataFrame:
    df = pd.concat(series_list, axis=1, join="inner")
    df = df.dropna(how="any").sort_index()
    return df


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
    # ---------- REQUIRED (no defaults) ----------
    wind_series_kw: pd.Series
    demand_series_kw: pd.Series
    turbine_kw: float
    farm_size: int
    wind_upper_kw: float
    wind_points: int
    module: BatteryModule
    include_h2: bool
    sec_kwh_per_kg: float

    # ---------- OPTIONAL (have defaults) ----------
    max_modules_override: Optional[int] = None
    price_kwh: Optional[pd.Series] = None
    price_low_q: float = 0.25
    price_high_q: float = 0.75
    h2_price_per_kg: Optional[float] = None
    ten_year_discount_rate: Optional[float] = None
    capex_wind_per_kw: Optional[float] = None
    fom_wind_per_kw_yr: Optional[float] = None
    vom_wind_per_mwh: Optional[float] = None
    unmet_band_pp: float = 0.2  # tolerance band around min unmet


def build_cf_series(wind_series_kw: pd.Series, turbine_kw: float, farm_size: int) -> pd.Series:
    base_kw = turbine_kw * max(1, farm_size)
    if base_kw <= 0:
        raise ValueError("turbine_kW * farm_size must be > 0.")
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
    """
    One-hour step. Returns (new_soc_kwh, charge_added_kwh, discharge_delivered_kwh).
    """
    if energy_kwh <= 0 or power_kw <= 0 or eta_rt <= 0:
        return soc_kwh, 0.0, 0.0

    eta_c = math.sqrt(eta_rt)
    eta_d = math.sqrt(eta_rt)

    charge_add_kwh = 0.0
    discharge_deliv_kwh = 0.0

    # Charge from surplus (respect power and room)
    if surplus_kw > 0 and soc_kwh < energy_kwh:
        e_in_max = min(surplus_kw, power_kw)  # kWh in 1 hour
        addable = min(energy_kwh - soc_kwh, e_in_max * eta_c)  # energy added to SoC
        if addable > 0:
            charge_add_kwh = addable
            soc_kwh += addable

    # Discharge to meet deficit (respect power and SoC)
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
) -> Dict[str, Any]:
    """
    Core hourly dispatch:
      1) Serve demand with wind
      2) Battery discharge
      3) Battery charge
      4) Record post-battery surplus for electrolyzer sizing (H2)
      5) Curtail / Unmet
    Returns physical metrics and the post-battery surplus series.
    """
    cf = df["cf"].values
    demand = df["demand_kw"].values
    T = len(df)

    wind_kw = cf * wind_capacity_kw  # already net-of-losses
    use_batt = (n_modules > 0 and module.power_kw > 0 and module.energy_kwh > 0 and module.round_trip_eff > 0)

    soc = 0.0
    batt_power_kw = module.power_kw * n_modules
    batt_energy_kwh = module.energy_kwh * n_modules
    eta_rt = module.round_trip_eff

    served_kwh = 0.0
    unmet_kwh = 0.0
    curtailed_kwh = 0.0
    batt_throughput_kwh = 0.0

    surplus_after_batt = np.zeros(T)  # for electrolyzer reverse sizing

    for t in range(T):
        w = max(0.0, float(wind_kw[t]))
        d = max(0.0, float(demand[t]))
        discharge_deliv = 0.0
        charge_add = 0.0

        # 1) serve demand with wind
        used = min(w, d)
        w -= used
        d -= used

        # 2) discharge battery if deficit remains
        if use_batt and d > 1e-9:
            discharge_need = d
            soc, _, discharge_deliv = battery_step(
                soc, surplus_kw=0.0, deficit_kw=discharge_need,
                power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
            )
            d -= discharge_deliv
            batt_throughput_kwh += discharge_deliv

        # 3) charge battery from surplus
        if use_batt and w > 1e-9:
            charge_allow = w
            soc, charge_add, _ = battery_step(
                soc, surplus_kw=charge_allow, deficit_kw=0.0,
                power_kw=batt_power_kw, energy_kwh=batt_energy_kwh, eta_rt=eta_rt
            )
            # energy consumed from surplus ≈ charge_add / sqrt(eta_rt)
            eta_c = math.sqrt(eta_rt) if eta_rt > 0 else 1.0
            consumed = min(charge_add / max(eta_c, 1e-6), w)
            w -= consumed
            batt_throughput_kwh += charge_add

        # 4) store post-battery surplus
        surplus_after_batt[t] = w

        # 5) curtail / unmet & tally served
        if w > 1e-9:
            curtailed_kwh += w
        if d > 1e-9:
            unmet_kwh += d

        # count both direct wind-to-demand AND battery discharge as served
        served_kwh += (used + discharge_deliv)

    total_demand_kwh = float(df["demand_kw"].sum())
    unmet_pct = (unmet_kwh / total_demand_kwh * 100.0) if total_demand_kwh > 0 else 0.0
    curtailed_pct = (curtailed_kwh / max(np.sum(wind_kw), 1e-6) * 100.0)

    # cycles approx (throughput / 2 / capacity)
    batt_cycles = 0.0
    if use_batt and batt_energy_kwh > 0:
        batt_cycles = batt_throughput_kwh / (2.0 * batt_energy_kwh)

    return dict(
        served_kwh=served_kwh,
        unmet_kwh=unmet_kwh,
        unmet_pct=unmet_pct,
        curtailed_kwh=curtailed_kwh,
        curtailed_pct=curtailed_pct,
        batt_cycles_approx=batt_cycles,
        surplus_after_batt_kw=surplus_after_batt,
        wind_kw_series=wind_kw,
    )


# ======================== Surfaces & Selection ========================

def compute_safe_max_modules(cf: pd.Series, demand_kw: pd.Series, module: BatteryModule, wind_upper_kw: float) -> int:
    """
    Compute a safe ceiling for number of battery modules based on residuals at max wind capacity.
    """
    wind_kw = cf.values * wind_upper_kw
    R = demand_kw.values - wind_kw

    P_dis = float(np.max(np.clip(R, 0, None)))
    P_ch = float(np.max(np.clip(-R, 0, None)))

    eta_c = math.sqrt(module.round_trip_eff) if module.round_trip_eff > 0 else 1.0
    eta_d = math.sqrt(module.round_trip_eff) if module.round_trip_eff > 0 else 1.0

    # Power-limited modules
    n_p = max(
        math.ceil(P_dis / max(module.power_kw * eta_d, 1e-6)),
        math.ceil(P_ch / max(module.power_kw / max(eta_c, 1e-6), 1e-6)),
    )

    # Energy-limited modules (ideal)
    S = np.cumsum(R)  # kWh
    e_req_ideal = float(np.max(S) - np.min(S))
    e_req = e_req_ideal / max(module.round_trip_eff, 1e-6)
    n_e = math.ceil(e_req / max(module.energy_kwh, 1e-6))

    n = max(n_p, n_e)
    return int(min(max(n, 0), 2000))  # hard cap guard


def annualize_energy(df: pd.DataFrame, energy_kwh: float) -> float:
    """Scale from the provided period to an annual figure (8760 h)."""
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
    """
    10-year cost of energy [£/MWh]. Returns None if finance inputs are missing.
    """
    if any(v is None for v in [rate, capex_wind_per_kw, fom_wind_per_kw_yr, vom_wind_per_mwh]):
        return None

    served_year_kwh = annualize_energy(df, served_kwh)
    if served_year_kwh <= 0:
        return None

    c = crf(rate, 10) * capex_wind_per_kw * wind_capacity_kw \
        + fom_wind_per_kw_yr * wind_capacity_kw \
        + vom_wind_per_mwh * (served_year_kwh / 1000.0)

    return (c / served_year_kwh) * 1000.0  # £/MWh


def run_surfaces(inp: Inputs) -> Dict[str, Any]:
    """
    Main nested loop over wind capacities and battery modules.
    Computes Scenario A (always) and Scenario B (if price provided).
    """
    cf = build_cf_series(inp.wind_series_kw, inp.turbine_kw, inp.farm_size)
    if inp.price_kwh is None:
        df = align_intersection([cf.rename("cf"), inp.demand_series_kw.rename("demand_kw")])
    else:
        df = align_intersection([cf.rename("cf"),
                                 inp.demand_series_kw.rename("demand_kw"),
                                 inp.price_kwh.rename("price_kwh")])

    # Wind grid
    wind_caps = np.linspace(100.0, max(inp.wind_upper_kw, 100.0), int(inp.wind_points))

    # Max modules
    safe_max = compute_safe_max_modules(cf=df["cf"], demand_kw=df["demand_kw"],
                                        module=inp.module, wind_upper_kw=max(inp.wind_upper_kw, 100.0))
    if inp.max_modules_override is not None and inp.max_modules_override >= 0:
        max_modules = min(safe_max, inp.max_modules_override)
    else:
        max_modules = safe_max

    # Price thresholds (pre-computed; hooks for future biasing)
    price_low = price_high = None
    if "price_kwh" in df.columns:
        ql = np.nanquantile(df["price_kwh"].values, inp.price_low_q)
        qh = np.nanquantile(df["price_kwh"].values, inp.price_high_q)
        price_low, price_high = float(ql), float(qh)

    # Surfaces
    A_rows = []  # Scenario A
    B_rows = []  # Scenario B (currently same dispatch; price-aware variants ready)

    for cap in wind_caps:
        for nmod in range(max_modules + 1):
            # Scenario A
            resA = dispatch_one_run(
                df=df[["cf", "demand_kw"]],
                wind_capacity_kw=cap,
                module=inp.module,
                n_modules=nmod,
                include_h2=inp.include_h2,
                price_kwh=None,
                price_low=None,
                price_high=None,
                sec_kwh_per_kg=inp.sec_kwh_per_kg,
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
                "modules": nmod,
                "served_kwh": resA["served_kwh"],
                "unmet_pct": resA["unmet_pct"],
                "curtail_pct": resA["curtailed_pct"],   # <-- fixed key
                "batt_cycles": resA["batt_cycles_approx"],
                "coe_10y_pounds_per_mwh": coeA,
                "surplus_after_batt_kw": resA["surplus_after_batt_kw"],
            })

            # Scenario B (same physics for now)
            if "price_kwh" in df.columns:
                resB = dispatch_one_run(
                    df=df[["cf", "demand_kw", "price_kwh"]],
                    wind_capacity_kw=cap,
                    module=inp.module,
                    n_modules=nmod,
                    include_h2=inp.include_h2,
                    price_kwh=df["price_kwh"],
                    price_low=price_low,
                    price_high=price_high,
                    sec_kwh_per_kg=inp.sec_kwh_per_kg,
                )
                B_rows.append({
                    "wind_kw": cap,
                    "modules": nmod,
                    "served_kwh": resB["served_kwh"],
                    "unmet_pct": resB["unmet_pct"],
                    "curtail_pct": resB["curtailed_pct"],  # <-- fixed key
                    "batt_cycles": resB["batt_cycles_approx"],
                    "surplus_after_batt_kw": resB["surplus_after_batt_kw"],
                })

    A = pd.DataFrame(A_rows)
    B = pd.DataFrame(B_rows) if B_rows else None
    return dict(df=df, surface_A=A, surface_B=B,
                safe_max_modules=safe_max, effective_max_modules=max_modules)


# ======================== Selection & H2 Sizing ========================

def pick_mode1_balanced(surface_A: pd.DataFrame, unmet_band_pp: float) -> Tuple[float, int, float]:
    """
    Mode 1 selection:
      1) find min unmet
      2) consider all points within min + band
      3) among them, choose the lowest 10-yr CoE (fall back to smallest wind then smallest modules if CoE missing)
    Returns (wind_kw, modules, min_unmet_pct).
    """
    min_unmet = float(surface_A["unmet_pct"].min())
    band_max = min_unmet + unmet_band_pp
    cand = surface_A[surface_A["unmet_pct"] <= band_max].copy()

    if "coe_10y_pounds_per_mwh" in cand.columns and cand["coe_10y_pounds_per_mwh"].notna().any():
        cand2 = cand.dropna(subset=["coe_10y_pounds_per_mwh"]).sort_values(
            ["coe_10y_pounds_per_mwh", "wind_kw", "modules"]
        )
    else:
        cand2 = cand.sort_values(["unmet_pct", "wind_kw", "modules"])

    best = cand2.iloc[0]
    return float(best["wind_kw"]), int(best["modules"]), min_unmet


def size_electrolyzer_from_surplus(
    surplus_kw: np.ndarray,
    method: str = "percentile",
    target: float = 0.90,
    sec_kwh_per_kg: float = 52.5
) -> Dict[str, Any]:
    """
    Reverse-size electrolyzer from a surplus-after-battery series.
    method='percentile' uses the given percentile (e.g., 0.90) of surplus.
    Returns electrolyzer power (kW) and expected average H2 kg/h over the input period.
    """
    surplus_kw = np.asarray(surplus_kw)
    surplus_kw = np.clip(surplus_kw, 0, None)
    if method == "percentile":
        p_elec_kw = float(np.quantile(surplus_kw, target))
    else:
        p_elec_kw = float(np.quantile(surplus_kw, 0.90))

    consumed_kwh_per_h = np.minimum(surplus_kw, p_elec_kw)
    h2_kg_per_h = consumed_kwh_per_h / max(sec_kwh_per_kg, 1e-6)

    return dict(
        electrolyzer_kw=p_elec_kw,
        avg_h2_kg_per_h=float(h2_kg_per_h.mean()),
    )


# ======================== YAML Defaults Loader ========================

def load_defaults(path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load defaults.yaml from the same folder as engine.py unless a full path is provided.
    """
    if path is None:
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, "defaults.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
