"""Run the corrected Profit Buddy on the thesis data for 2024 and save the results."""
import warnings
from pathlib import Path

import numpy as np
import yaml

import nengine as ne

# pandas warns while it tries each date format; the formats found are correct for these files.
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


def load(name):
    return ne.parse_two_col_debug(ne.load_any_csv_tabular_forgiving(DATA / name), assume_year=2024)


def main():
    d = yaml.safe_load((HERE / "defaults.yaml").read_text(encoding="utf-8"))
    base = d["nameplate_kw"]
    df = ne.align_inputs(
        ne.generation_to_cf(load("viking_hornsea_generation.csv"), base),
        load("uk_day_ahead_price.csv") * d["eur_to_gbp"],
        load("denmark_day_ahead_price.csv") * d["eur_to_gbp"],
        load("viking_link.csv") / 1000.0,  # kW to MW
    )
    surface = ne.profit_surface_capacity(
        df, None,
        np.linspace(d["opt_w_low_x"] * base, d["opt_w_high_x"] * base, d["opt_w_pts"]),
        np.linspace(d["cap_low_mwh"], d["cap_high_mwh"], d["cap_pts"]) * 1000.0,
        power_ratio=d["power_ratio"], eta_rt=d["battery_eta_rt"], soc_min=d["battery_soc_min"],
        wind_capex_per_kw=d["wind_capex_per_kw"], wind_fom_per_kwyr=d["wind_fom_per_kwyr"],
        wind_vom_per_mwh=d["wind_vom_per_mwh"], wind_life_years=d["wind_life_years"],
        wacc_pct_wind=d["wacc_pct_wind"] / 100.0,
        batt_capex_e_gbp_per_kwh=d["batt_capex_e_gbp_per_kwh"],
        batt_capex_p_gbp_per_kw=d["batt_capex_p_gbp_per_kw"],
        batt_fopex_pct_per_year=d["batt_fopex_pct_per_year"] / 100.0,
        batt_life_years=d["batt_life_years"], wacc_pct_bess=d["wacc_pct_bess"] / 100.0,
    )
    print(f"{len(df):,} hours, {df.index[0]} to {df.index[-1]}")
    print("Best by profit %\n", surface.loc[surface["profit_pct"].idxmax()].to_string())
    print("Best by annual profit\n", surface.loc[surface["profit_gbp"].idxmax()].to_string())
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    surface.round(4).to_csv(results / "profit_surface_2024.csv", index=False)


if __name__ == "__main__":
    main()
