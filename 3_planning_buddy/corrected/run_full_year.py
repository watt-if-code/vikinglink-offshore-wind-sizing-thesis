"""Run the corrected Planning Buddy on the thesis data for 2024 and save the results."""
import warnings
from pathlib import Path

import engine

# pandas warns while it tries each date format; the formats found are correct for these files.
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


def main():
    d = engine.load_defaults()
    m, fin = d["battery_modules"][0], d["finance_defaults"]
    inp = engine.Inputs(
        wind_series_kw=engine.load_two_col_csv((DATA / "viking_hornsea_generation.csv").read_bytes(), 2024),
        demand_series_kw=engine.load_two_col_csv((DATA / "viking_link.csv").read_bytes()),
        turbine_kw=7000, farm_size=170,
        wind_upper_kw=d["ui_defaults"]["wind_upper_bound_kw"], wind_points=d["ui_defaults"]["wind_points"],
        module=engine.BatteryModule(m["name"], m["power_kw"], m["energy_kwh"], m["round_trip_eff"]),
        include_h2=True, sec_kwh_per_kg=d["electrolyzer"]["default_sec_kwh_per_kg"],
        ten_year_discount_rate=fin["discount_rate"], capex_wind_per_kw=fin["capex_wind_per_kw"],
        fom_wind_per_kw_yr=fin["fom_wind_per_kw_yr"], vom_wind_per_mwh=fin["vom_wind_per_mwh"],
        unmet_band_pp=d["ui_defaults"]["unmet_band_pp"],
    )
    out = engine.run_surfaces(inp)
    df, A = out["df"], out["surface_A"]
    wind, modules, _ = engine.pick_mode1_balanced(A, inp.unmet_band_pp)
    best = A[(A["wind_kw"] == wind) & (A["modules"] == modules)]
    least = A.loc[[A["unmet_pct"].idxmin()]]
    print(f"{len(df):,} hours, {df.index[0]} to {df.index[-1]}")
    print("Recommended design\n", best.T.to_string(header=False))
    print("Least unmet in the grid\n", least.T.to_string(header=False))
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    A.round(4).to_csv(results / "planning_surface_2024.csv", index=False)


if __name__ == "__main__":
    main()
