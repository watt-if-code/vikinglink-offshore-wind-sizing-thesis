from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from engine import (
    load_two_col_csv, detect_price_units, align_intersection,
    BatteryModule, Inputs, run_surfaces, dispatch_one_run,
    pick_mode1_balanced, load_defaults
)

DATA = Path(__file__).resolve().parents[2] / "data"
EUR_TO_GBP = 0.84662  # 2024 average, European Central Bank

st.set_page_config(page_title="Planning Buddy", layout="wide")


# ------------------------ Sidebar / Inputs ------------------------

def sidebar_inputs():
    st.sidebar.header("Inputs")

    source = st.sidebar.radio("Data", ["Thesis data (2024)", "Upload files"])
    use_thesis = source.startswith("Thesis")
    wind_year = st.sidebar.number_input("Year for wind timestamps that have none", min_value=1990, max_value=2100, value=2024)

    # File uploads (ignored when the thesis data is selected)
    wind_file = st.sidebar.file_uploader("Upload WIND (CSV/XLSX; 2 columns: datetime, value)", type=["csv", "xlsx"])
    demand_file = st.sidebar.file_uploader("Upload DEMAND (CSV/XLSX; 2 columns: datetime, value)", type=["csv", "xlsx"])
    price_file = st.sidebar.file_uploader("Upload PRICE (optional; CSV/XLSX; 2 columns: datetime, value)", type=["csv", "xlsx"])

    # Unit choices
    st.sidebar.subheader("Units")
    wind_unit = st.sidebar.selectbox("Wind data units", ["kW", "MW"], index=0)
    demand_unit = st.sidebar.selectbox("Demand data units", ["kW", "MW"], index=0)
    price_unit_mode = st.sidebar.selectbox("Price units", ["Auto-detect", "£/kWh", "£/MWh"], index=0)

    # Wind setup (turbine & farm)
    st.sidebar.subheader("Wind setup")
    turbine_kw = st.sidebar.number_input("Turbine capacity (kW)", min_value=1.0, value=7000.0, step=100.0)
    farm_size = st.sidebar.number_input("Farm size (number of turbines)", min_value=1, value=170, step=1)

    # Capacity sweep (value + unit)
    st.sidebar.subheader("Capacity sweep")
    ub_value = st.sidebar.number_input("Wind capacity upper bound (value)", min_value=0.1, value=5.0, step=0.1)
    ub_unit = st.sidebar.selectbox("Upper bound units", ["kW", "MW", "GW"], index=2)  # default GW
    mult = 1.0 if ub_unit == "kW" else (1000.0 if ub_unit == "MW" else 1_000_000.0)
    wind_upper_kw = ub_value * mult

    # Sweep resolution
    defaults = load_defaults()
    wind_points = st.sidebar.number_input(
        "Number of wind points in sweep",
        min_value=5, value=int(defaults["ui_defaults"]["wind_points"]), step=1
    )

    # Battery module selection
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

    max_modules_override = st.sidebar.number_input(
        "Optional: cap max battery modules (0 = Auto)", min_value=0, value=0, step=1,
        help="Leave at 0 to let the tool auto-compute a safe maximum based on your data."
    )
    max_modules_override = None if max_modules_override == 0 else max_modules_override

    # Electrolyzer toggle + SEC
    st.sidebar.subheader("Hydrogen (optional)")
    include_h2 = st.sidebar.checkbox("Include hydrogen production (electrolyzer)?", value=True)
    sec_default = defaults["electrolyzer"]["default_sec_kwh_per_kg"]
    sec_kwh_per_kg = st.sidebar.number_input("Electrolyzer SEC (kWh/kg)", min_value=30.0, max_value=80.0, value=float(sec_default), step=0.5)

    # Objective
    st.sidebar.subheader("Objective")
    mode = st.sidebar.radio("Choose objective", ["Minimise Unmet (then choose lowest 10-year CoE)", "Maximise Profit % (needs price CSV)"])


# Comments 


    # Finance (10-year horizon) with defaults from YAML
    fin = defaults.get("finance_defaults", {})
    dr_def = float(fin.get("discount_rate", 0.07))
    capex_def = float(fin.get("capex_wind_per_kw", 0.0))
    fom_def = float(fin.get("fom_wind_per_kw_yr", 0.0))
    vom_def = float(fin.get("vom_wind_per_mwh", 0.0))

    st.sidebar.subheader("Finance (10-year horizon; required for CoE/Profit)")
    discount_rate = st.sidebar.number_input("Discount rate (e.g., 0.07)", min_value=0.0, value=dr_def, step=0.005)
    capex_wind_per_kw = st.sidebar.number_input("Wind CAPEX (£/kW)", min_value=0.0, value=capex_def, step=50.0)
    fom_wind_per_kw_yr = st.sidebar.number_input("Wind FOM (£/kW-yr)", min_value=0.0, value=fom_def, step=5.0)
    vom_wind_per_mwh = st.sidebar.number_input("Wind VOM (£/MWh)", min_value=0.0, value=vom_def, step=1.0)

    # Profit inputs
    h2_price_per_kg = None
    if mode.startswith("Maximise Profit"):
        h2_price_per_kg = st.sidebar.number_input("H₂ sale price (£/kg)", min_value=0.0, value=3.0, step=0.5)

    # Price thresholds for potential price-aware logic
    low_q = float(defaults["ui_defaults"]["price_low_quantile"])
    high_q = float(defaults["ui_defaults"]["price_high_quantile"])

    return dict(
        use_thesis=use_thesis, wind_year=int(wind_year),
        # files & units
        wind_file=wind_file, demand_file=demand_file, price_file=price_file,
        wind_unit=wind_unit, demand_unit=demand_unit, price_unit_mode=price_unit_mode,

        # wind setup & sweep
        turbine_kw=turbine_kw, farm_size=farm_size,
        wind_upper_kw=wind_upper_kw, upper_unit=ub_unit,
        wind_points=wind_points,

        # battery & H2
        module=module, max_modules_override=max_modules_override,
        include_h2=include_h2, sec_kwh_per_kg=sec_kwh_per_kg,

        # objective & finance
        mode=mode, discount_rate=discount_rate,
        capex_wind_per_kw=capex_wind_per_kw, fom_wind_per_kw_yr=fom_wind_per_kw_yr, vom_wind_per_mwh=vom_wind_per_mwh,
        h2_price_per_kg=h2_price_per_kg,

        # price quantiles
        price_low_q=low_q, price_high_q=high_q
    )


# ------------------------ Run ------------------------

def compute(params):
    """Load the inputs and run the sweep. Returns None after showing an error."""
    # Basic validation
    if not params["use_thesis"] and (params["wind_file"] is None or params["demand_file"] is None):
        st.error("Please upload both WIND and DEMAND files.")
        return None

    # Load series
    try:
        if params["use_thesis"]:
            wind_series = load_two_col_csv((DATA / "viking_hornsea_generation.csv").read_bytes(), params["wind_year"])
            demand_series = load_two_col_csv((DATA / "viking_link.csv").read_bytes())
            params["wind_unit"] = params["demand_unit"] = "kW"
        else:
            wind_series = load_two_col_csv(params["wind_file"].read(), params["wind_year"])
            demand_series = load_two_col_csv(params["demand_file"].read())
    except Exception as e:
        st.error(f"Error parsing CSV/XLSX: {e}")
        return None

    # Apply unit conversions to kW
    if params["wind_unit"] == "MW":
        wind_series = wind_series * 1000.0
    if params["demand_unit"] == "MW":
        demand_series = demand_series * 1000.0

    # Price (optional)
    price_series_kwh = None
    price_label = None
    if params["use_thesis"]:
        price_series_kwh = load_two_col_csv((DATA / "uk_day_ahead_price.csv").read_bytes()) * EUR_TO_GBP / 1000.0
    elif params["price_file"] is not None:
        try:
            raw_price = load_two_col_csv(params["price_file"].read())
            if params["price_unit_mode"] == "Auto-detect":
                price_series_kwh, price_label = detect_price_units(raw_price)
            elif params["price_unit_mode"] == "£/kWh":
                price_series_kwh, price_label = raw_price, "£/kWh (user-specified)"
            else:  # £/MWh
                price_series_kwh, price_label = (raw_price / 1000.0), "£/MWh → £/kWh (user-specified)"
        except Exception as e:
            st.warning(f"Price file could not be parsed; skipping price mode. ({e})")

    # Build input struct
    defaults = load_defaults()
    inp = Inputs(
        wind_series_kw=wind_series,
        demand_series_kw=demand_series,
        turbine_kw=params["turbine_kw"],
        farm_size=int(params["farm_size"]),
        wind_upper_kw=float(params["wind_upper_kw"]) if params["wind_upper_kw"] else float(defaults["ui_defaults"]["wind_upper_bound_kw"]),
        wind_points=int(params["wind_points"]),
        max_modules_override=params["max_modules_override"],
        module=params["module"],
        include_h2=params["include_h2"],
        sec_kwh_per_kg=params["sec_kwh_per_kg"],
        price_kwh=price_series_kwh,
        price_low_q=params["price_low_q"],
        price_high_q=params["price_high_q"],
        h2_price_per_kg=params["h2_price_per_kg"],
        ten_year_discount_rate=params["discount_rate"],
        capex_wind_per_kw=params["capex_wind_per_kw"] if params["capex_wind_per_kw"] > 0 else None,
        fom_wind_per_kw_yr=params["fom_wind_per_kw_yr"] if params["fom_wind_per_kw_yr"] > 0 else None,
        vom_wind_per_mwh=params["vom_wind_per_mwh"] if params["vom_wind_per_mwh"] > 0 else None,
        unmet_band_pp=float(defaults["ui_defaults"]["unmet_band_pp"]),
    )

    # Guard: if upper bound left at 0, default to 5 MW and warn
    if inp.wind_upper_kw <= 0:
        st.warning("Wind upper bound is zero/blank. Using default 5 MW.")
        inp.wind_upper_kw = 5000.0

    with st.spinner("Running sweeps and building surfaces…"):
        out = run_surfaces(inp)

    return params, inp, out, defaults


# ------------------------ Main App ------------------------

def main():
    st.title("Planning Buddy — Wind • Battery • (Optional) Hydrogen")
    st.write("Finds the wind and battery size that leaves the least Viking Link demand unmet.")

    params = sidebar_inputs()

    if st.button("🚀 Run"):
        st.session_state["planning_result"] = compute(params)
    # Kept between page refreshes, so changing a chart control does not lose the results.
    result = st.session_state.get("planning_result")
    if result is None:
        st.info("Click **Run** to use the thesis data, or choose **Upload files** on the left. A full run takes under a minute.")
        return
    params, inp, out, defaults = result

    df = out["df"]
    A = out["surface_A"]
    st.write(f"Hours shared by all inputs: **{len(df):,}** ({df.index[0]:%d %b %Y} to {df.index[-1]:%d %b %Y})")
    if len(df) < 8000:
        st.warning("The inputs share less than a year of data, so the results may not represent a full year.")
    B = out["surface_B"]

    st.success("Done! See the tabs below.")
    tabs = st.tabs(["Overview", "Unmet & CoE", "Profit (if any)", "Time-series", "Assumptions & Downloads"])

    # ---------------- Overview ----------------
    with tabs[0]:
        # Show auto-computed module cap info if available
        if "safe_max_modules" in out:
            msg = f"Battery modules (auto): safe maximum computed = {out['safe_max_modules']}."
            if out.get("effective_max_modules") != out.get("safe_max_modules"):
                msg += f" (Capped to {out['effective_max_modules']} by your override.)"
            st.info(msg)

        st.subheader("Recommended design — Mode 1 (Minimise Unmet → Lowest CoE within band)")
        try:
            wkw, nmod, min_unmet = pick_mode1_balanced(A, inp.unmet_band_pp)
            row = A[(A["wind_kw"] == wkw) & (A["modules"] == nmod)].iloc[0]
            st.write(f"**Wind**: {wkw/1000:.2f} MW  |  **Battery modules**: {nmod} (≈ {nmod*inp.module.energy_kwh/1000:.2f} MWh total)")
            coe_val = row['coe_10y_pounds_per_mwh']
            coe_text = f"{coe_val:.2f}" if pd.notna(coe_val) else "N/A"
            st.write(f"**Unmet (this design)**: {row['unmet_pct']:.3f} %  |  **CoE (10y)**: {coe_text} £/MWh")

            if inp.include_h2:
                st.write(f"**Electrolyzer (reverse-sized)**: {row['electrolyzer_kw']/1000:.2f} MW  |  avg H₂ ≈ {row['avg_h2_kg_per_h']:.2f} kg/h")
        except Exception as e:
            st.warning(f"Could not select Mode 1 recommendation: {e}")

        st.markdown("---")
        st.subheader("Least-unmet achievable (in search grid)")
        best_unmet_row = A.loc[A["unmet_pct"].idxmin()]
        st.write(f"**Wind**: {best_unmet_row['wind_kw']/1000:.2f} MW  |  **Modules**: {int(best_unmet_row['modules'])}  |  **Unmet**: {best_unmet_row['unmet_pct']:.3f}%")

        if B is None:
            st.info("No price file supplied → Profit mode skipped.")
        else:
            st.subheader("Max-profit candidate (requires finance & H₂ price to compute %)")
            st.write("See the **Profit** tab for details.")

    # ---------------- Unmet & CoE ----------------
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

    # ---------------- Profit ----------------
    with tabs[2]:
        if B is None or inp.h2_price_per_kg is None or inp.capex_wind_per_kw is None:
            st.info("To compute Profit %, upload a Price file and fill H₂ price + finance inputs.")
        else:
            st.subheader("Profit % vs Wind (by modules)")
            merged = pd.merge(
                B[["wind_kw", "modules", "avg_h2_kg_per_h"]],
                A[["wind_kw", "modules", "coe_10y_pounds_per_mwh", "served_kwh"]],
                on=["wind_kw", "modules"], how="left"
            )
            profit_rows = []
            hours = len(df)
            annual_scale = 8760.0 / hours if hours > 0 else 1.0
            for _, r in merged.iterrows():
                h2_year_kg = r["avg_h2_kg_per_h"] * 8760.0
                coe = r["coe_10y_pounds_per_mwh"]
                if pd.isna(coe):
                    continue
                served_year_kwh = (r["served_kwh"] * annual_scale)
                annualised_wind_cost = (coe / 1000.0) * served_year_kwh
                revenue = h2_year_kg * inp.h2_price_per_kg
                profit_pct = (revenue - annualised_wind_cost) / max(annualised_wind_cost, 1e-6) * 100.0
                profit_rows.append({"wind_kw": r["wind_kw"], "modules": r["modules"], "profit_pct": profit_pct})

            P = pd.DataFrame(profit_rows)
            if P.empty:
                st.warning("Insufficient data to compute Profit % (check finance inputs).")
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

                # Max-profit point
                best_idx = P["profit_pct"].idxmax()
                best = P.loc[best_idx]
                st.write(f"**Max-profit candidate** → Wind: {best['wind_kw']/1000:.2f} MW, Modules: {int(best['modules'])}, Profit: {best['profit_pct']:.2f}%")

    # ---------------- Time-series ----------------
    with tabs[3]:
        st.subheader("Time-series (for the Mode 1 recommended pair)")
        try:
            wkw, nmod, _ = pick_mode1_balanced(A, float(defaults["ui_defaults"]["unmet_band_pp"]))
            row = A[(A["wind_kw"] == wkw) & (A["modules"] == nmod)].iloc[0]
            surplus = dispatch_one_run(df, wkw, inp.module, nmod, inp.include_h2)["surplus_after_batt_kw"]
            wind_kw_series = np.array(df["cf"].values * wkw)
            demand = df["demand_kw"].values
            served_direct = np.minimum(wind_kw_series, demand)
            curtail = np.maximum(surplus, 0.0)

            fig4, ax4 = plt.subplots()
            show_h = min(168, len(served_direct))  # first week if available
            ax4.plot(served_direct[:show_h], label="Served (direct from wind)")
            ax4.plot(curtail[:show_h], label="Curtailment (post-battery surplus)")
            ax4.set_title("First period slice — illustrative")
            ax4.set_xlabel("Hour")
            ax4.set_ylabel("kW")
            ax4.grid(True)
            ax4.legend()
            st.pyplot(fig4)
        except Exception as e:
            st.info(f"Time-series preview not available: {e}")

    # ---------------- Assumptions & Downloads ----------------
    with tabs[4]:
        st.subheader("Assumptions")
        # Upper bound formatted in chosen unit and internal kW
        denom = 1 if params['upper_unit'] == 'kW' else (1000 if params['upper_unit'] == 'MW' else 1_000_000)
        human_val = params['wind_upper_kw'] / denom
        st.write(f"- Wind upper bound: **{human_val:,.2f} {params['upper_unit']}** (internally {params['wind_upper_kw']:,.0f} kW).")
        st.write(f"- Wind dataset units selected: **{params['wind_unit']}** (converted internally to kW).")
        st.write(f"- Demand dataset units selected: **{params['demand_unit']}** (converted internally to kW).")
        if params["price_file"] is not None:
            st.write(f"- Price units: **{params['price_unit_mode']}** (auto/forced converted to £/kWh).")
        st.write(f"- Battery module: **{params['module'].name}** — {params['module'].power_kw} kW, {params['module'].energy_kwh} kWh, RTE {params['module'].round_trip_eff:.2f}.")
        if params["include_h2"]:
            st.write(f"- Electrolyzer SEC: **{params['sec_kwh_per_kg']} kWh/kg** (user-editable).")

        finance_filled = all(v > 0 for v in [params["capex_wind_per_kw"], params["fom_wind_per_kw_yr"], params["vom_wind_per_mwh"]])
        if finance_filled:
            st.write(f"- Finance included (10-year horizon).")
        else:
            st.warning("Finance incomplete → CoE/Profit marked 'N/A' where inputs were missing.")

        st.subheader("Download surfaces")
        st.download_button("Download Scenario A surface (CSV)", data=A.to_csv(index=False), file_name="surface_A.csv")
        if B is not None:
            st.download_button("Download Scenario B surface (CSV)", data=B.to_csv(index=False), file_name="surface_B.csv")


if __name__ == "__main__":
    main()
