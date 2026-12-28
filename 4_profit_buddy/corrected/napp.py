# napp.py — Wind×BESS optimiser (handles missing series + overlap-only window + no-year timestamps)
from __future__ import annotations

import os, sys, importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import streamlit as st
import yaml

# --- Load engine beside this file ---
ENGINE_PATH = os.path.join(os.path.dirname(__file__), "nengine.py")
spec = importlib.util.spec_from_file_location("nengine_local", ENGINE_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load engine at {ENGINE_PATH}")
ne = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ne  # needed for @dataclass internals
spec.loader.exec_module(ne)

st.set_page_config(page_title="Wind × Battery Optimiser (UK/DK + Viking Link)", layout="wide")

def load_defaults(p: Path) -> dict:
    if not p.exists(): return {}
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def read_upload(file):
    if file is None: return pd.DataFrame()
    try:
        return ne.load_any_csv_tabular_forgiving(file)
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        return pd.DataFrame()

def parse_or_map(label: str, df: pd.DataFrame, assume_year: int) -> pd.Series:
    """Try engine parser (with assume_year); if it fails, ask user to map columns and optionally add the year."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    try:
        s = ne.parse_two_col_debug(df, assume_year=assume_year)
        if s.empty:
            raise ValueError("Auto-parse produced 0 valid rows.")
        return s
    except Exception as e:
        st.warning(f"{label}: {e} → Please map columns below.")
        with st.expander(f"Map columns for {label}", expanded=True):
            st.write("Preview (first 20 rows):")
            st.dataframe(df.head(20))
            cols = list(df.columns)
            if not cols:
                st.error("No columns detected. Check file delimiter / sheet.")
                return pd.Series(dtype=float)
            # Choose columns
            ts_col = st.selectbox("Timestamp column", options=cols, index=0, key=f"ts_{label}")
            val_options = [c for c in cols if c != ts_col] or cols
            val_col = st.selectbox("Value column", options=val_options, index=0, key=f"val_{label}")
            dayfirst = st.checkbox("Day-first dates (DD/MM/YYYY)?", value=True, key=f"dayfirst_{label}")

            raw_ts = df[ts_col].astype(str).str.strip()
            default_noyear = not ne.has_four_digit_year(raw_ts)
            noyear = st.checkbox("Timestamps have NO year", value=default_noyear, key=f"noyear_{label}")
            if noyear:
                st.caption(f"Adding **{assume_year}** in front of each timestamp.")
                raw_ts = ne.prepend_year(raw_ts, assume_year)

            ts = pd.to_datetime(raw_ts, errors="coerce", dayfirst=dayfirst, utc=False)
            vals = ne.clean_numeric_series(df[val_col])
            mask = ts.notna() & vals.notna()
            s = pd.Series(vals[mask].values, index=ts[mask]).sort_index()
            st.write("Mapped preview (top 10):")
            st.dataframe(s.head(10).to_frame(name=label))
            return s

# --- Synthetic fillers (used if a series is missing) ---
def synth_price_on_index(index: pd.DatetimeIndex, phase_shift_hours=0.0, base=70, amp1=40, amp2=22, lo=10, hi=300):
    t = np.arange(len(index))
    day = 24.0
    p = base + amp1*np.sin(2*np.pi*(t-phase_shift_hours)/day) + amp2*np.sin(2*np.pi*(t-18)/day)
    return pd.Series(np.clip(p, lo, hi), index=index)

def synth_viking_on_index(index: pd.DatetimeIndex, export_mw=1200, swing_mw=1200):
    t = np.arange(len(index))
    vk = -(np.clip(export_mw + swing_mw*np.sin(2*np.pi*t/24.0), 0, export_mw + swing_mw))
    return pd.Series(vk, index=index)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Inputs & Settings")
defaults = load_defaults(Path(__file__).with_name("defaults.yaml"))
DATA = Path(__file__).resolve().parents[2] / "data"

nameplate_kw = st.sidebar.number_input("Wind nameplate (kW)", min_value=1000.0,
                                       value=float(defaults.get("nameplate_kw", 10000.0)), step=500.0)

st.sidebar.markdown("**Upload time series (any two-column: timestamp + value)**")
up_wind = st.sidebar.file_uploader("Wind generation (CF / kW / MW)", type=["csv","xlsx","xls","parquet"], key="up_wind")
up_uk   = st.sidebar.file_uploader("UK price (£/MWh)", type=["csv","xlsx","xls","parquet"], key="up_uk")
up_dk   = st.sidebar.file_uploader("Denmark price (£/MWh)", type=["csv","xlsx","xls","parquet"], key="up_dk")
up_vk   = st.sidebar.file_uploader("Viking Link net (MW; +import, −export)", type=["csv","xlsx","xls","parquet"], key="up_vk")

wind_units = st.sidebar.selectbox(
    "Wind data units",
    ["Capacity factor (0–1)", "kW", "MW"],
    index=["cf","kw","mw"].index(str(defaults.get("wind_units", "kw")).lower())
)

source = st.sidebar.radio("Data", ["Thesis data (2024)", "Upload files", "Demo data (made up)"])
use_demo = source.startswith("Demo")
use_thesis = source.startswith("Thesis")
viking_units = st.sidebar.selectbox("Viking Link data units", ["kW", "MW"], index=0)
price_currency = st.sidebar.selectbox("Currency of both price files", ["EUR", "GBP"], index=0)
eur_to_gbp = st.sidebar.number_input("GBP per EUR", value=float(defaults.get("eur_to_gbp", 0.84662)), min_value=0.1, step=0.001, format="%.5f")

assume_year = st.sidebar.number_input("Assume YEAR if timestamps have no year", min_value=1990, max_value=2100,
                                      value=int(defaults.get("assume_year", 2024)), step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("If inputs are missing / mismatched")
auto_fill_missing = st.sidebar.checkbox("Auto-fill missing UK/DK/Viking with demo patterns", value=bool(defaults.get("auto_fill_missing", False)))
use_overlap_only  = st.sidebar.checkbox("Use only overlapping time window across series", value=bool(defaults.get("use_overlap_only", True)))

st.sidebar.markdown("---")
st.sidebar.subheader("Battery physics")
eta_rt = st.sidebar.slider("Round-trip efficiency", 0.5, 1.0, float(defaults.get("battery_eta_rt", 0.9)), 0.01)
soc_min = st.sidebar.slider("Minimum SoC (fraction)", 0.0, 0.5, float(defaults.get("battery_soc_min", 0.05)), 0.01)

st.sidebar.markdown("---")
st.sidebar.subheader("Battery economics (annualised)")
batt_capex_e = st.sidebar.number_input("Battery capex (energy) £/kWh", value=float(defaults.get("batt_capex_e_gbp_per_kwh", 120.0)), min_value=0.0, step=5.0)
batt_capex_p = st.sidebar.number_input("Battery capex (power)  £/kW",  value=float(defaults.get("batt_capex_p_gbp_per_kw", 200.0)),  min_value=0.0, step=10.0)
batt_fopex   = st.sidebar.number_input("Battery fixed O&M  (% of capex/yr)", value=float(defaults.get("batt_fopex_pct_per_year", 3.0)), min_value=0.0, step=0.1) / 100.0
batt_life    = st.sidebar.number_input("Battery economic life (years)", value=int(defaults.get("batt_life_years", 12)), min_value=1, step=1)
wacc_bess    = st.sidebar.number_input("WACC BESS (%)", value=float(defaults.get("wacc_pct_bess", 7.0)), min_value=0.0, step=0.1) / 100.0

st.sidebar.subheader("Wind finance (M4.1)")
wind_capex_per_kw = st.sidebar.number_input("Wind CAPEX (£/kW)", value=float(defaults.get("wind_capex_per_kw", 1400.0)), min_value=0.0, step=50.0)
wind_fom_per_kwyr = st.sidebar.number_input("Wind FOM (£/kW-yr)", value=float(defaults.get("wind_fom_per_kwyr", 40.0)), min_value=0.0, step=1.0)
wind_vom_per_mwh  = st.sidebar.number_input("Wind VOM (£/MWh)", value=float(defaults.get("wind_vom_per_mwh", 2.0)), min_value=0.0, step=0.5)
wind_life_years   = st.sidebar.number_input("Wind life (years)", value=int(defaults.get("wind_life_years", 25)), min_value=1, step=1)
wacc_wind         = st.sidebar.number_input("WACC wind (%)", value=float(defaults.get("wacc_pct_wind", 7.0)), min_value=0.0, step=0.1) / 100.0

st.sidebar.markdown("---")
st.sidebar.subheader("Battery parameterisation")
param_mode = st.sidebar.radio("Optimise by…", ["Duration (hours)", "Capacity (MWh)"], index=0)

st.sidebar.subheader("Wind grid")
opt_w_low  = st.sidebar.number_input("Wind sweep low (× nameplate)", value=float(defaults.get("opt_w_low_x", 0.5)), min_value=0.05, max_value=20.0, step=0.05)
opt_w_high = st.sidebar.number_input("Wind sweep high (× nameplate)", value=float(defaults.get("opt_w_high_x", 2.5)),  min_value=0.05, max_value=20.0, step=0.05)
opt_w_pts  = st.sidebar.number_input("Wind points", value=int(defaults.get("opt_w_pts", 16)), min_value=3, max_value=400, step=1)

if param_mode == "Duration (hours)":
    st.sidebar.subheader("Battery hours grid")
    opt_h_low  = st.sidebar.number_input("Battery hours low", value=float(defaults.get("opt_h_low", 0.0)), min_value=0.0, max_value=72.0, step=0.5)
    opt_h_high = st.sidebar.number_input("Battery hours high", value=float(defaults.get("opt_h_high", 12.0)), min_value=0.0, max_value=168.0, step=0.5)
    opt_h_pts  = st.sidebar.number_input("Battery hours points", value=int(defaults.get("opt_h_pts", 16)), min_value=3, max_value=400, step=1)
else:
    st.sidebar.subheader("Battery capacity grid")
    cap_low_mwh  = st.sidebar.number_input("Battery capacity low (MWh)",  value=float(defaults.get("cap_low_mwh", 0.0)),   min_value=0.0, max_value=1_000_000.0, step=10.0)
    cap_high_mwh = st.sidebar.number_input("Battery capacity high (MWh)", value=float(defaults.get("cap_high_mwh", 2000.0)), min_value=0.0, max_value=1_000_000.0, step=10.0)
    cap_pts      = st.sidebar.number_input("Battery capacity points",     value=int(defaults.get("cap_pts", 16)),     min_value=3,     max_value=400,       step=1)

st.sidebar.markdown("---")
power_ratio = st.sidebar.number_input("Battery power ratio (P_batt / Wind_kw)", value=float(defaults.get("power_ratio", 0.25)), min_value=0.0, max_value=2.0, step=0.05)

run_opt_btn = st.sidebar.button("🧭 Run optimisation")

# -----------------------------
# Data prep
# -----------------------------
st.title("Wind × Battery Profit (UK/DK with Viking Link)")

st.info("Click **Run now** to use the thesis data, or choose **Upload files** on the left. A full run takes under a minute.")

if use_demo:
    st.warning("These results use made-up demo data, not your files.")
    idx = pd.date_range("2024-01-01", periods=24*365, freq="1h")
    t = np.arange(len(idx))
    cf = np.clip(0.45 + 0.25*np.sin(2*np.pi*t/24) + 0.15*np.sin(2*np.pi*t/(24*30)) + 0.08*np.random.randn(len(t)), 0, 1)
    s_w  = pd.Series(cf, index=idx, name="cf")
    s_uk = synth_price_on_index(idx, phase_shift_hours=6.0)
    s_dk = synth_price_on_index(idx, phase_shift_hours=5.0, base=65, amp1=35, amp2=25, lo=12, hi=280)
    s_vk = synth_viking_on_index(idx, export_mw=700, swing_mw=700)
else:
    # Read what the user uploaded
    if use_thesis:
        df_wind = ne.load_any_csv_tabular_forgiving(DATA / "viking_hornsea_generation.csv")
        df_uk   = ne.load_any_csv_tabular_forgiving(DATA / "uk_day_ahead_price.csv")
        df_dk   = ne.load_any_csv_tabular_forgiving(DATA / "denmark_day_ahead_price.csv")
        df_vk   = ne.load_any_csv_tabular_forgiving(DATA / "viking_link.csv")
        wind_units, viking_units, price_currency = "kW", "kW", "EUR"
    else:
        df_wind = read_upload(up_wind)
        df_uk   = read_upload(up_uk)
        df_dk   = read_upload(up_dk)
        df_vk   = read_upload(up_vk)

    # Wind is mandatory (everything else can be filled if enabled)
    s_w = parse_or_map("Wind/CF", df_wind, assume_year=assume_year)
    if s_w is None or s_w.empty:
        st.error("Wind/CF is empty after parsing. Please map correct columns or re-upload the wind file.")
        st.stop()

    # Prices + Viking (optional; fill if missing)
    s_uk = parse_or_map("UK price (GBP/MWh)", df_uk, assume_year=assume_year) if df_uk is not None and not df_uk.empty else pd.Series(dtype=float)
    s_dk = parse_or_map("DK price (GBP/MWh)", df_dk, assume_year=assume_year) if df_dk is not None and not df_dk.empty else pd.Series(dtype=float)
    s_vk = parse_or_map("Viking net (MW +import/−export)", df_vk, assume_year=assume_year) if df_vk is not None and not df_vk.empty else pd.Series(dtype=float)

    if viking_units == "kW":
        s_vk = s_vk / 1000.0
    if price_currency == "EUR":
        s_uk, s_dk = s_uk * eur_to_gbp, s_dk * eur_to_gbp

    # Turn output into a capacity factor, so each wind size in the sweep scales the whole profile.
    if wind_units != "Capacity factor (0–1)":
        s_w = ne.generation_to_cf(s_w * (1000.0 if wind_units == "MW" else 1.0), float(nameplate_kw))

    if s_uk.empty and auto_fill_missing:
        s_uk = synth_price_on_index(s_w.index, phase_shift_hours=6.0)
        st.info("Auto-filled **UK price** using a demo pattern on the wind calendar.")
    if s_dk.empty and auto_fill_missing:
        s_dk = synth_price_on_index(s_w.index, phase_shift_hours=5.0, base=65, amp1=35, amp2=25, lo=12, hi=280)
        st.info("Auto-filled **DK price** using a demo pattern on the wind calendar.")
    if s_vk.empty and auto_fill_missing:
        s_vk = synth_viking_on_index(s_w.index, export_mw=700, swing_mw=700)
        st.info("Auto-filled **Viking Link net flow** using a demo pattern on the wind calendar (− = export allowed).")

    # If still missing anything (and auto-fill is off), stop with a clear message
    still_missing = [n for n, s in [("UK price", s_uk), ("DK price", s_dk), ("Viking flow", s_vk)] if s is None or s.empty]
    if still_missing:
        st.error("Please map or re-upload: " + ", ".join(still_missing) +
                 "  — or enable **Auto-fill missing UK/DK/Viking** in the sidebar.")
        st.stop()

# Align + overlap handling happens inside the engine via dropna on the assembled DataFrame.
df_aligned = ne.align_inputs(s_w, s_uk, s_dk, s_vk)

if use_overlap_only:
    # ne.align_inputs already drops rows with NaNs → effectively intersection window.
    pass

st.write(f"Hours shared by all inputs: **{len(df_aligned):,}** ({df_aligned.index[0]:%d %b %Y} to {df_aligned.index[-1]:%d %b %Y})")
if len(df_aligned) < 8000:
    st.warning("The inputs share less than a year of data, so 'annual' figures cover only those hours.")
st.write("Preview (aligned hourly, overlap-only):")
st.dataframe(df_aligned.head(24))

# -----------------------------
# Optimisation
# -----------------------------
run_opt_btn = run_opt_btn or st.button("▶ Run now", help="Same as the sidebar button")

if run_opt_btn:
    wind_kw_base = float(nameplate_kw)
    w_low  = max(0.05, float(opt_w_low))  * wind_kw_base
    w_high = max(w_low + 1.0, float(opt_w_high) * wind_kw_base)
    w_pts  = int(opt_w_pts)
    wind_grid = np.linspace(w_low, w_high, w_pts)

    with st.spinner("Computing Profit % surface…"):
        if param_mode == "Duration (hours)":
            hours_grid = np.linspace(float(opt_h_low), max(float(opt_h_low), float(opt_h_high)), int(opt_h_pts))
            surf = ne.profit_surface(
                df_aligned=df_aligned, h2=None,
                wind_kw_grid=wind_grid, hours_grid=hours_grid,
                power_ratio=float(power_ratio), eta_rt=float(eta_rt), soc_min=float(soc_min),
                wind_capex_per_kw=float(wind_capex_per_kw), wind_fom_per_kwyr=float(wind_fom_per_kwyr),
                wind_vom_per_mwh=float(wind_vom_per_mwh), wind_life_years=int(wind_life_years),
                wacc_pct_wind=float(wacc_wind),
                batt_capex_e_gbp_per_kwh=float(batt_capex_e), batt_capex_p_gbp_per_kw=float(batt_capex_p),
                batt_fopex_pct_per_year=float(batt_fopex), batt_life_years=int(batt_life),
                wacc_pct_bess=float(wacc_bess),
            )
            y_var = "hours"; y_label = "Battery hours"
            surf["batt_e_mwh"] = surf["batt_e_kwh"] / 1000.0
        else:
            energy_grid_kwh = np.linspace(float(cap_low_mwh)*1000.0, float(cap_high_mwh)*1000.0, int(cap_pts))
            surf = ne.profit_surface_capacity(
                df_aligned=df_aligned, h2=None,
                wind_kw_grid=wind_grid, energy_grid_kwh=energy_grid_kwh,
                power_ratio=float(power_ratio), eta_rt=float(eta_rt), soc_min=float(soc_min),
                wind_capex_per_kw=float(wind_capex_per_kw), wind_fom_per_kwyr=float(wind_fom_per_kwyr),
                wind_vom_per_mwh=float(wind_vom_per_mwh), wind_life_years=int(wind_life_years),
                wacc_pct_wind=float(wacc_wind),
                batt_capex_e_gbp_per_kwh=float(batt_capex_e), batt_capex_p_gbp_per_kw=float(batt_capex_p),
                batt_fopex_pct_per_year=float(batt_fopex), batt_life_years=int(batt_life),
                wacc_pct_bess=float(wacc_bess),
            )
            y_var = "batt_e_mwh"; y_label = "Battery capacity (MWh)"
            surf["batt_e_mwh"] = surf["batt_e_kwh"] / 1000.0

    # Kept between page refreshes, so changing a slice below does not lose the results.
    st.session_state["profit_result"] = (surf, y_var, y_label)

if "profit_result" in st.session_state:
    surf, y_var, y_label = st.session_state["profit_result"]
    if surf.empty:
        st.error("Optimisation produced no rows. Check your inputs and calendars.")
    else:
        best = surf.loc[surf["profit_pct"].idxmax()].to_dict()
        best_w_mw   = best["wind_kw"] / 1000.0
        best_hours  = float(best.get("hours", 0.0) or 0.0)
        best_p_kw   = best["batt_p_kw"]
        best_e_mwh  = best["batt_e_kwh"] / 1000.0
        best_profit = best["profit_pct"]
        best_rev    = best["revenue_year"]

        st.success(
            f"**Best pairing** → Wind: **{best_w_mw:,.2f} MW**,  "
            f"Battery: **{best_hours:,.2f} h** (P≈{best_p_kw:,.0f} kW, E≈{best_e_mwh:,.2f} MWh)  \n"
            f"Profit **{best_profit:,.1f}%**, Annual revenue ≈ **£{best_rev:,.0f}/yr**"
        )
        if best_hours <= 1e-9 or best_e_mwh <= 1e-9:
            st.warning("Under current prices and finance parameters, **battery reduces profit** → best is **wind only (0 h)**.")

        pivot = surf.copy(); pivot["wind_mw"] = pivot["wind_kw"] / 1000.0
        pv = pivot.pivot_table(index=y_var, columns="wind_mw", values="profit_pct", aggfunc="mean")
        pv = pv.sort_index().sort_index(axis=1)

        st.subheader("Profit % surface (heatmap)")
        fig_hm, axhm = plt.subplots()
        im = axhm.imshow(pv.values, aspect="auto", origin="lower",
                         extent=[float(pv.columns.min()), float(pv.columns.max()), float(pv.index.min()), float(pv.index.max())])
        axhm.set_xlabel("Wind capacity (MW)"); axhm.set_ylabel(y_label); axhm.set_title("Profit %")
        cbar = plt.colorbar(im, ax=axhm); cbar.set_label("Profit %")
        st.pyplot(fig_hm, width="stretch")

        st.subheader("3D surface: Profit% across Wind × Battery")
        X = pv.columns.to_numpy(); Y = pv.index.to_numpy()
        Xg, Yg = np.meshgrid(X, Y); Z = pv.to_numpy()
        fig_surface = plt.figure(); ax3d = fig_surface.add_subplot(111, projection="3d")
        ax3d.plot_surface(Xg, Yg, Z); ax3d.set_xlabel("Wind capacity (MW)"); ax3d.set_ylabel(y_label)
        ax3d.set_zlabel("Profit (%)"); ax3d.set_title("Profit% surface")
        st.pyplot(fig_surface, width="stretch")

        st.subheader("Contour map: Profit%")
        fig_contour, axc = plt.subplots()
        CS = axc.contour(Xg, Yg, Z, levels=12); axc.clabel(CS, inline=True, fontsize=8)
        axc.set_xlabel("Wind capacity (MW)"); axc.set_ylabel(y_label); axc.set_title("Profit% contours")
        st.pyplot(fig_contour, width="stretch")

        st.subheader("Slices: Profit% vs Wind / Battery")
        def _nearest_value(arr, val):
            arr = np.asarray(arr, dtype=float)
            return float(arr[np.argmin(np.abs(arr - float(val)))])

        colA, colB = st.columns(2)
        with colA:
            target_y = st.number_input(f"Slice at {y_label}", value=float(Y[len(Y)//2]) if len(Y) else 0.0,
                                       step=0.5 if y_var == "hours" else 10.0)
            if len(Y):
                target_y = _nearest_value(Y, target_y)
                row = pv.loc[target_y]
                fig_row, axr = plt.subplots()
                axr.plot(row.index.to_numpy(), row.values)
                axr.set_xlabel("Wind capacity (MW)"); axr.set_ylabel("Profit (%)")
                unit = "h" if y_var == "hours" else "MWh"; axr.set_title(f"Profit% vs Wind (at {target_y:g} {unit})")
                st.pyplot(fig_row, width="stretch")

        with colB:
            target_w = st.number_input("Slice at Wind capacity (MW)", value=float(X[len(X)//2]) if len(X) else 0.0, step=5.0)
            if len(X):
                target_w = _nearest_value(X, target_w)
                col_series = pv[target_w]
                fig_col, axc2 = plt.subplots()
                axc2.plot(col_series.index.to_numpy(), col_series.values)
                axc2.set_xlabel(y_label); axc2.set_ylabel("Profit (%)")
                axc2.set_title(f"Profit% vs {y_label} (at {target_w:g} MW)")
                st.pyplot(fig_col, width="stretch")

        st.download_button("Download full profit surface (tidy CSV)",
                           data=surf.to_csv(index=False).encode("utf-8"),
                           file_name="profit_surface.csv", mime="text/csv")

