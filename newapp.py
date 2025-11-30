import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from new_engine import (
    _read_tabular_forgiving, _pick_dt_val_cols,
    detect_price_units, align_intersection,
    BatteryModule, Inputs, run_surfaces, dispatch_one_run,
    pick_mode1_balanced, size_electrolyzer_from_surplus, load_defaults
)

st.set_page_config(
    page_title="Planning Buddy (Capacity Calculator)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
div[data-testid="stChatInput"] {display: none !important;}
div[data-testid="stChatFloatingInput"] {display: none !important;}
div[class*="stChatFloating"] {display: none !important;}
div[class*="viewerBadge"] {display: none !important;}
button[kind="header"] {display: none !important;}
</style>
""", unsafe_allow_html=True)

st.title("Planning Buddy (Capacity Calculator)")
st.caption("Price-aware Scenario B added. Limited horizon + sampled module counts keep it fast. Click **Run** to compute.")


# ------------------------ CACHED helpers ------------------------

@st.cache_data(show_spinner=False)
def _cached_read_upload(file_bytes: bytes) -> pd.DataFrame:
    return _read_tabular_forgiving(file_bytes)

@st.cache_data(show_spinner=False)
def _cached_read_path(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        try:
            import openpyxl  # noqa: F401
        except Exception:
            raise RuntimeError("Excel support not installed. Run: conda install -c conda-forge openpyxl -y")
        return pd.read_excel(path, sheet_name=0, engine="openpyxl")
    try:
        return pd.read_csv(path, sep=None, engine="python", encoding_errors="ignore")
    except Exception:
        return pd.read_csv(path, encoding_errors="ignore")

def _numericish_cols(df: pd.DataFrame, exclude: str | None = None) -> list:
    cols = []
    for c in df.columns:
        if exclude is not None and c == exclude:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() > 0.05:
            cols.append(c)
    if not cols:
        cols = [c for c in df.columns if (exclude is None or c != exclude)]
    return cols

def _parse_datetime_smart(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False)
    if dt.notna().mean() >= 0.5:
        return dt
    dt2 = pd.to_datetime(s, errors="coerce", infer_datetime_format=True, utc=False, dayfirst=True)
    if dt2.notna().mean() >= 0.5:
        return dt2
    sn = pd.to_numeric(s, errors="coerce")
    if sn.notna().mean() >= 0.8:
        med = float(sn.median())
        if 20000 <= med <= 80000:
            dt3 = pd.to_datetime(sn, unit="D", origin="1899-12-30", errors="coerce")
            if dt3.notna().mean() >= 0.8: return dt3
        if 1e9 <= med < 2e10:
            dt4 = pd.to_datetime(sn, unit="s", origin="unix", errors="coerce")
            if dt4.notna().mean() >= 0.8: return dt4
        if 1e12 <= med < 2e13:
            dt5 = pd.to_datetime(sn, unit="ms", origin="unix", errors="coerce")
            if dt5.notna().mean() >= 0.8: return dt5
    return dt

def _to_hourly_series(df: pd.DataFrame, dt_col: str, val_col: str,
                      assume_unit: str = "kW", strict_dt: bool = False) -> pd.Series:
    dt = _parse_datetime_smart(df[dt_col])
    parse_rate = float(dt.notna().mean())

    if strict_dt:
        if parse_rate < 0.5:
            raise ValueError("Datetime parsing failed. Provide a valid datetime column.")
        if getattr(dt.dt, "tz", None) is None:
            dt = dt.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
        else:
            dt = dt.dt.tz_convert("UTC")
    else:
        if parse_rate < 0.2:
            L = len(df)
            dt = pd.date_range("2000-01-01", periods=int(L), freq="H", tz="UTC")
        else:
            if getattr(dt.dt, "tz", None) is None:
                dt = dt.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
            else:
                dt = dt.dt.tz_convert("UTC")

    val = pd.to_numeric(df[val_col], errors="coerce")
    s = pd.Series(val.values, index=dt)
    s = s[~s.index.isna() & s.notna()]
    if len(s) == 0:
        return s
    s = s.groupby(level=0).mean().sort_index()
    s = s.resample("1H").mean().interpolate(limit=2)

    if assume_unit.upper() == "MW":
        s = s * 1000.0
    return s

@st.cache_data(show_spinner=False)
def _series_from_upload(bytes_obj: bytes, assume_unit: str, strict_dt: bool) -> pd.Series:
    df = _cached_read_upload(bytes_obj)
    dt_col, val_col = _pick_dt_val_cols(df)
    return _to_hourly_series(df, dt_col, val_col, assume_unit=assume_unit, strict_dt=strict_dt)

@st.cache_data(show_spinner=False)
def _price_series_from_upload(bytes_obj: bytes, strict_dt: bool) -> pd.Series:
    df = _cached_read_upload(bytes_obj)
    dt_col, val_col = _pick_dt_val_cols(df)
    s = _to_hourly_series(df, dt_col, val_col, assume_unit="kW", strict_dt=strict_dt)
    if len(s) == 0:
        return s
    s2, _ = detect_price_units(s)
    return s2


# ------------------------ Sidebar ------------------------

def sidebar_inputs():
    st.sidebar.header("Inputs")

    # DEMAND
    demand_file = st.sidebar.file_uploader("Upload DEMAND (CSV/XLSX; ≥2 columns)", type=["csv", "xlsx"], key="demand_up")
    demand_unit = st.sidebar.selectbox("Demand units", ["kW", "MW"], index=0)
    demand_series = None
    if demand_file is not None:
        try:
            demand_series = _series_from_upload(demand_file.getvalue(), assume_unit=demand_unit, strict_dt=True)
        except Exception as e:
            st.sidebar.error(f"Demand upload error: {e}")

    # WIND
    wind_file = st.sidebar.file_uploader("Upload WIND (CSV/XLSX; ≥2 columns)", type=["csv", "xlsx"], key="wind_up")
    wind_unit = st.sidebar.selectbox("Wind units", ["kW", "MW"], index=0)
    wind_series = None
    if wind_file is not None:
        try:
            wind_series = _series_from_upload(wind_file.getvalue(), assume_unit=wind_unit, strict_dt=True)
        except Exception as e:
            st.sidebar.error(f"Wind upload error: {e}")

    # PRICE (optional)
    price_source = st.sidebar.selectbox("Price source (optional)", ["None", "Upload (any width)"], index=0)
    price_series_kwh = None
    if price_source == "Upload (any width)":
        price_file = st.sidebar.file_uploader("Upload PRICE (CSV/XLSX; ≥2 columns)", type=["csv", "xlsx"], key="price_up")
        if price_file is not None:
            try:
                price_series_kwh = _price_series_from_upload(price_file.getvalue(), strict_dt=True)
            except Exception as e:
                st.sidebar.error(f"Price upload error: {e}")

    # Wind setup
    st.sidebar.subheader("Wind setup")
    turbine_kw = st.sidebar.number_input("Turbine capacity (kW)", min_value=1.0, value=7000.0, step=100.0)
    farm_size = st.sidebar.number_input("Farm size (number of turbines)", min_value=1, value=170, step=1)

    # Capacity sweep
    st.sidebar.subheader("Capacity sweep")
    ub_value = st.sidebar.number_input("Wind capacity upper bound (value)", min_value=0.1, value=5.0, step=0.1)
    ub_unit = st.sidebar.selectbox("Upper bound units", ["kW", "MW", "GW"], index=2)
    mult = 1.0 if ub_unit == "kW" else (1000.0 if ub_unit == "MW" else 1_000_000.0)
    wind_upper_kw = ub_value * mult

    defaults = load_defaults()
    wind_points = st.sidebar.number_input("Number of wind points in sweep", min_value=5,
                                          value=int(defaults["ui_defaults"]["wind_points"]), step=1)

    # Battery
    st.sidebar.subheader("Battery module (spec-level)")
    presets = {m["name"]: m for m in defaults["battery_modules"]}
    preset_name = st.sidebar.selectbox("Choose a module preset or 'Custom'", list(presets.keys()) + ["Custom"])
    if preset_name != "Custom":
        m = presets[preset_name]
        module = BatteryModule(name=preset_name, power_kw=m["power_kw"], energy_kwh=m["energy_kwh"], round_trip_eff=m["round_trip_eff"])
    else:
        module = BatteryModule(
            name="Custom",
            power_kw=st.sidebar.number_input("Module power (kW)", min_value=0.0, value=1000.0, step=50.0),
            energy_kwh=st.sidebar.number_input("Module energy (kWh)", min_value=0.0, value=2000.0, step=50.0),
            round_trip_eff=st.sidebar.number_input("Round-trip efficiency (0–1)", min_value=0.0, max_value=1.0, value=0.92, step=0.01),
        )
    max_modules_override = st.sidebar.number_input("Optional: cap max battery modules (0 = Auto)",
                                                   min_value=0, value=0, step=1)
    max_modules_override = None if max_modules_override == 0 else max_modules_override

    # Hydrogen
    st.sidebar.subheader("Hydrogen (optional)")
    include_h2 = st.sidebar.checkbox("Include hydrogen production (electrolyzer)?", value=True)
    sec_default = defaults["electrolyzer"]["default_sec_kwh_per_kg"]
    sec_kwh_per_kg = st.sidebar.number_input("Electrolyzer SEC (kWh/kg)", min_value=30.0, max_value=80.0,
                                             value=float(sec_default), step=0.5)

    # Objective & Profit controls
    st.sidebar.subheader("Objective")
    mode = st.sidebar.radio("Choose objective", ["Minimise Unmet (then choose lowest 10-year CoE)",
                                                 "Maximise Profit % (needs price source)"])
    credit_served = st.sidebar.checkbox("Profit: credit demand served as avoided purchase @ price", value=True)
    allow_export = st.sidebar.checkbox("Profit: allow selling electricity to grid", value=True)
    h2_price_per_kg = None
    if mode.startswith("Maximise Profit"):
        h2_price_per_kg = st.sidebar.number_input("H₂ sale price (£/kg)", min_value=0.0, value=3.0, step=0.5)

    # Finance
    fin = defaults.get("finance_defaults", {})
    dr_def = float(fin.get("discount_rate", 0.07))
    capex_def = float(fin.get("capex_wind_per_kw", 1350))
    fom_def = float(fin.get("fom_wind_per_kw_yr", 45))
    vom_def = float(fin.get("vom_wind_per_mwh", 2.0))
    st.sidebar.subheader("Finance (10-year horizon; required for CoE/Profit)")
    discount_rate = st.sidebar.number_input("Discount rate (e.g., 0.07)", min_value=0.0, value=dr_def, step=0.005)
    capex_wind_per_kw = st.sidebar.number_input("Wind CAPEX (£/kW)", min_value=0.0, value=capex_def, step=50.0)
    fom_wind_per_kw_yr = st.sidebar.number_input("Wind FOM (£/kW-yr)", min_value=0.0, value=fom_def, step=5.0)
    vom_wind_per_mwh = st.sidebar.number_input("Wind VOM (£/MWh)", min_value=0.0, value=vom_def, step=1.0)

    low_q = float(defaults["ui_defaults"]["price_low_quantile"])
    high_q = float(defaults["ui_defaults"]["price_high_quantile"])

    # Performance
    st.sidebar.subheader("Performance")
    max_hours = st.sidebar.number_input("Max hours (cap horizon)", min_value=168, value=int(defaults["ui_defaults"]["max_hours"]), step=168)
    modules_points = st.sidebar.number_input("Module grid points", min_value=1, value=int(defaults["ui_defaults"]["modules_points"]), step=1)
    hard_cap_modules = st.sidebar.number_input("Hard cap on modules", min_value=1, value=int(defaults["ui_defaults"]["hard_cap_modules"]), step=1)

    return dict(
        demand_series=demand_series,
        wind_series=wind_series,
        price_series_kwh=price_series_kwh,
        turbine_kw=turbine_kw, farm_size=farm_size,
        wind_upper_kw=wind_upper_kw, upper_unit=ub_unit, wind_points=wind_points,
        module=module, max_modules_override=max_modules_override,
        include_h2=include_h2, sec_kwh_per_kg=sec_kwh_per_kg,
        mode=mode, discount_rate=discount_rate,
        capex_wind_per_kw=capex_wind_per_kw, fom_wind_per_kw_yr=fom_wind_per_kw_yr, vom_wind_per_mwh=vom_wind_per_mwh,
        h2_price_per_kg=h2_price_per_kg,
        price_low_q=low_q, price_high_q=high_q,
        credit_served=credit_served, allow_export=allow_export,
        max_hours=max_hours, modules_points=modules_points, hard_cap_modules=hard_cap_modules,
    )


# ------------------------ Main ------------------------

def main():
    st.write("We cache file reads & parsing so you can click around. Heavy calculations only run on **Run**.")

    p = sidebar_inputs()

    # Coverage preview
    rows = []
    def rng(s: pd.Series, label: str):
        if s is None or len(s) == 0:
            rows.append((label, "n/a", "n/a", 0))
            return
        idx = s.index
        rows.append((label, str(idx.min()), str(idx.max()), len(idx)))
    rng(p["wind_series"], "Wind")
    rng(p["demand_series"], "Demand")
    if p["price_series_kwh"] is not None:
        rng(p["price_series_kwh"], "Price")

    cov_df = pd.DataFrame(rows, columns=["Series", "Start", "End", "Points"])
    st.caption("Data coverage (pre-alignment)")
    st.dataframe(cov_df, use_container_width=True)

    run_clicked = st.button("🚀 Run")
    if not run_clicked:
        st.info("Adjust options on the left and click **Run** when ready.")
        return

    if p["demand_series"] is None or len(p["demand_series"]) == 0:
        st.error("Demand series is missing/empty.")
        return
    if p["wind_series"] is None or len(p["wind_series"]) == 0:
        st.error("Wind series is missing/empty.")
        return

    inp = Inputs(
        wind_series_kw=p["wind_series"],
        demand_series_kw=p["demand_series"],
        turbine_kw=p["turbine_kw"],
        farm_size=int(p["farm_size"]),
        wind_upper_kw=float(p["wind_upper_kw"]),
        wind_points=int(p["wind_points"]),
        max_modules_override=p["max_modules_override"],
        module=p["module"],
        include_h2=p["include_h2"],
        sec_kwh_per_kg=p["sec_kwh_per_kg"],
        price_kwh=p["price_series_kwh"],
        price_low_q=p["price_low_q"],
        price_high_q=p["price_high_q"],
        h2_price_per_kg=p.get("h2_price_per_kg"),
        ten_year_discount_rate=p["discount_rate"],
        capex_wind_per_kw=p["capex_wind_per_kw"] if p["capex_wind_per_kw"] > 0 else None,
        fom_wind_per_kw_yr=p["fom_wind_per_kw_yr"] if p["fom_wind_per_kw_yr"] > 0 else None,
        vom_wind_per_mwh=p["vom_wind_per_mwh"] if p["vom_wind_per_mwh"] > 0 else None,
        unmet_band_pp=0.2,
        credit_served_as_avoided=p["credit_served"],
        allow_grid_export=p["allow_export"],
        max_hours=int(p["max_hours"]),
        modules_points=int(p["modules_points"]),
        hard_cap_modules=int(p["hard_cap_modules"]),
    )

    with st.spinner("Running sweeps and building surfaces…"):
        out = run_surfaces(inp)

    df_used = out["df"]
    A = out["surface_A"]
    B = out["surface_B"]
    mode = out.get("alignment_mode", "intersection")
    overlap_hours = out.get("overlap_hours", 0)
    total_hours = out.get("hours", len(df_used))

    if mode == "intersection":
        st.success(f"Alignment: **timestamp intersection** (overlap {overlap_hours:,} hours).")
    elif mode == "short_intersection":
        st.warning(f"Alignment: **short timestamp intersection** ({overlap_hours:,} hours).")
    else:
        st.info(f"Alignment: **sample-index** (no/tiny overlap). Simulated {total_hours:,} hours by index.")

    st.success("Done! See the tabs below.")
    tabs = st.tabs(["Overview", "Unmet & CoE", "Profit", "Time-series", "Assumptions & Downloads"])

    # Overview
    with tabs[0]:
        if "safe_max_modules" in out:
            msg = f"Battery modules (auto): safe maximum computed = {out['safe_max_modules']}."
            if out.get("effective_max_modules") != out.get("safe_max_modules"):
                msg += f" (Capped to {out['effective_max_modules']} by your override/perf settings.)"
            st.info(msg)

        st.subheader("Recommended design — Mode 1 (Minimise Unmet → Lowest CoE within band)")
        try:
            wkw, nmod, min_unmet = pick_mode1_balanced(A, 0.2)
            row = A[(A["wind_kw"] == wkw) & (A["modules"] == nmod)].iloc[0]
            coe_val = row['coe_10y_pounds_per_mwh']
            st.write(f"**Wind**: {wkw/1000:.2f} MW  |  **Battery modules**: {nmod} (≈ {nmod*p['module'].energy_kwh/1000:.2f} MWh total)")
            st.write(f"**Unmet (min)**: {min_unmet:.3f} %  |  **CoE (10y)**: {coe_val if pd.notna(coe_val) else 'N/A'} £/MWh")
        except Exception as e:
            st.warning(f"Could not select Mode 1 recommendation: {e}")

        st.markdown("---")
        st.subheader("Max-profit candidate")
        if B is None or B.empty:
            st.info("No price source supplied → Profit surface not built.")
        else:
            if B["profit_pct"].notna().any():
                best_idx = B["profit_pct"].idxmax()
                best = B.loc[best_idx]
                st.write(f"**Wind**: {best['wind_kw']/1000:.2f} MW  |  **Modules**: {int(best['modules'])}  |  **Profit**: {best['profit_pct']:.2f}%")
            else:
                st.info("Profit could not be computed (check finance inputs & H₂ price if using H₂).")

    # Unmet & CoE
    with tabs[1]:
        st.subheader("Unmet % vs Wind Capacity (by selected module counts)")
        sel_modules = st.multiselect(
            "Pick module counts to plot",
            options=sorted(A["modules"].unique().tolist()),
            default=sorted(A["modules"].unique().tolist())[::max(1, len(A['modules'].unique())//4)]
        )
        fig1, ax1 = plt.subplots()
        for nm in sel_modules:
            sl = A[A["modules"] == nm].sort_values("wind_kw")
            ax1.plot(sl["wind_kw"]/1000.0, sl["unmet_pct"], label=f"{nm} modules")
        ax1.set_xlabel("Wind capacity (MW)")
        ax1.set_ylabel("Unmet (%)")
        ax1.grid(True)
        ax1.legend()
        st.pyplot(fig1)

        st.subheader("10-year Cost of Energy vs Wind (by modules)")
        fig2, ax2 = plt.subplots()
        for nm in sel_modules:
            sl = A[A["modules"] == nm].sort_values("wind_kw")
            ax2.plot(sl["wind_kw"]/1000.0, sl["coe_10y_pounds_per_mwh"], label=f"{nm} modules")
        ax2.set_xlabel("Wind capacity (MW)")
        ax2.set_ylabel("CoE (10y) [£/MWh]")
        ax2.grid(True)
        ax2.legend()
        st.pyplot(fig2)

    # Profit
    with tabs[2]:
        if B is None or B.empty:
            st.info("Provide a price series to build the Profit surface.")
        else:
            st.subheader("Profit % vs Wind (by modules)")
            P = B.dropna(subset=["profit_pct"]).copy()
            if P.empty:
                st.warning("Profit % is NaN everywhere — check finance inputs and toggles in the sidebar.")
            else:
                sel_modules2 = st.multiselect(
                    "Pick module counts to plot (Profit %)",
                    options=sorted(P["modules"].unique().tolist()),
                    default=sorted(P["modules"].unique().tolist())[::max(1, len(P['modules'].unique())//4)]
                )
                fig3, ax3 = plt.subplots()
                for nm in sel_modules2:
                    sl = P[P["modules"] == nm].sort_values("wind_kw")
                    ax3.plot(sl["wind_kw"]/1000.0, sl["profit_pct"], label=f"{nm} modules")
                ax3.set_xlabel("Wind capacity (MW)")
                ax3.set_ylabel("Profit (%)")
                ax3.grid(True)
                ax3.legend()
                st.pyplot(fig3)

                best_idx = P["profit_pct"].idxmax()
                best = P.loc[best_idx]
                st.markdown("**Max-profit candidate (details)**")
                st.write(f"- Wind: {best['wind_kw']/1000:.2f} MW, Modules: {int(best['modules'])}, Profit: {best['profit_pct']:.2f}%")
                st.write(f"- Grid export (kWh): {best['grid_export_kwh']:,.0f}")
                st.write(f"- Grid revenue (£): {best['grid_revenue_pounds']:,.0f}")
                st.write(f"- Avoided cost (£): {best['avoided_revenue_pounds']:,.0f}")
                if 'h2_energy_kwh' in best:
                    st.write(f"- H₂ energy used (kWh): {best['h2_energy_kwh']:,.0f}  →  H₂ kg/year shown via SEC in assumptions")

    # Time-series (keep simple, scenario A style preview)
    with tabs[3]:
        st.subheader("Time-series (Mode 1 recommended pair, Scenario A dispatch)")
        try:
            wkw, nmod, _ = pick_mode1_balanced(A, 0.2)
            res_ts = dispatch_one_run(
                df=df_used[["cf", "demand_kw"]],
                wind_capacity_kw=wkw,
                module=p["module"],
                n_modules=int(nmod),
                include_h2=p["include_h2"],
                record_timeseries=True
            )
            wind_kw_series = res_ts["wind_kw_series"]
            soc_kwh_series = res_ts.get("soc_kwh_series", None)
            demand_kw_series = df_used["demand_kw"].values

            fig4, ax4 = plt.subplots()
            show_h = min(168, len(wind_kw_series))
            ax4.plot(wind_kw_series[:show_h], label="Wind (kW)")
            ax4.plot(demand_kw_series[:show_h], label="Demand (kW)")
            if soc_kwh_series is not None:
                ax4.plot(soc_kwh_series[:show_h], label="Battery SoC (kWh)")
            ax4.set_title("First 168 hours — illustrative")
            ax4.set_xlabel("Hour")
            ax4.grid(True)
            ax4.legend()
            st.pyplot(fig4)
        except Exception as e:
            st.info(f"Time-series preview not available: {e}")

    # Assumptions & downloads
    with tabs[4]:
        st.subheader("Assumptions")
        denom = 1 if p['upper_unit'] == 'kW' else (1000 if p['upper_unit'] == 'MW' else 1_000_000)
        human_val = p['wind_upper_kw'] / denom
        st.write(f"- Wind upper bound: **{human_val:,.2f} {p['upper_unit']}** (internally {p['wind_upper_kw']:,.0f} kW).")
        st.write(f"- Battery module: **{p['module'].name}** — {p['module'].power_kw} kW, {p['module'].energy_kwh} kWh, RTE {p['module'].round_trip_eff:.2f}.")
        if p["include_h2"]:
            st.write(f"- Electrolyzer SEC: **{p['sec_kwh_per_kg']} kWh/kg**; H₂ price used in Profit: **{p.get('h2_price_per_kg','n/a')} £/kg**.")
        st.write(f"- Profit toggles: credit served demand = **{p['credit_served']}**, allow export = **{p['allow_export']}**.")
        st.write(f"- Performance: horizon cap = **{p['max_hours']} h**, module points = **{p['modules_points']}**, hard cap modules = **{p['hard_cap_modules']}**.")

        st.subheader("Download surfaces")
        st.download_button("Download Scenario A surface (CSV)", data=A.to_csv(index=False), file_name="surface_A.csv")
        if B is not None:
            st.download_button("Download Scenario B surface (CSV)", data=B.to_csv(index=False), file_name="surface_B.csv")


if __name__ == "__main__":
    main()
