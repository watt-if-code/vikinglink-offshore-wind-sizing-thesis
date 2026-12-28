"""Draw the charts in results/corrected from the saved 2024 results."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corrected"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#7db5f5", "#257de0", "#0e3d7e"]  # light to dark: more battery

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
})


def chart(title, subtitle, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.83, top=0.82, bottom=0.13)
    fig.text(0.02, 0.94, title, fontsize=13, fontweight="bold")
    fig.text(0.02, 0.885, subtitle, color=MUTED)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    return fig, ax


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center", annotation_clip=False)


def mark(ax, x, y, text, offset, ha="left"):
    ax.plot(x, y, "o", ms=9, color="#f47230", mec="white", mew=2, zorder=5, clip_on=False)
    ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 5})


def planning():
    df = pd.read_csv(ROOT / "3_planning_buddy/corrected/results/planning_surface_2024.csv")
    fig, ax = chart("Batteries help, but even 5 GW of wind leaves demand unmet",
                    "Planning Buddy, corrected run, all 8,760 hours of 2024", "Wind capacity (MW)", "Viking Link demand unmet (%)")
    for modules, colour, dy in zip([0, 1000, 2000], BLUES, [8, 1, -10]):
        d = df[df["modules"] == modules].sort_values("wind_kw")
        ax.plot(d["wind_kw"] / 1000, d["unmet_pct"], color=colour, lw=2)
        end_label(ax, d["wind_kw"].iloc[-1] / 1000, d["unmet_pct"].iloc[-1], f"{modules * 2:,} MWh" if modules else "No battery", dy)
    best = df[(df["modules"] == 2000) & (df["wind_kw"] == df["wind_kw"].max())].iloc[0]
    mark(ax, best["wind_kw"] / 1000, best["unmet_pct"],
         f"Recommended design\n5,000 MW, 4,000 MWh\n{best['unmet_pct']:.1f}% unmet, £{best['coe_10y_pounds_per_mwh']:.0f}/MWh", (-60, 105), "right")
    ax.set_xlim(0, 5000)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    fig.savefig(OUT / "planning_unmet_demand.png")


def profit():
    df = pd.read_csv(ROOT / "4_profit_buddy/corrected/results/profit_surface_2024.csv")
    winds = sorted(df["wind_kw"].unique())
    fig, ax = chart("Adding a battery lowers the return at every wind farm size",
                    "Profit Buddy, corrected run, all 8,760 hours of 2024", "Battery size (MWh)", "Profit as a share of yearly cost (%)")
    for wind, colour, dy in zip([winds[0], winds[len(winds) // 2], winds[-1]], BLUES, [0, -4, 4]):
        d = df[df["wind_kw"] == wind].sort_values("batt_e_kwh")
        ax.plot(d["batt_e_kwh"] / 1000, d["profit_pct"], color=colour, lw=2)
        end_label(ax, d["batt_e_kwh"].iloc[-1] / 1000, d["profit_pct"].iloc[-1], f"{wind / 1000:,.0f} MW wind", dy)
    best = df.loc[df["profit_pct"].idxmax()]
    mark(ax, best["batt_e_kwh"] / 1000, best["profit_pct"],
         f"Best return: {best['wind_kw'] / 1000:,.0f} MW, no battery\n{best['profit_pct']:.1f}%, £{best['revenue_year'] / 1e6:.1f}m revenue a year", (40, 14))
    ax.set_xlim(0, df["batt_e_kwh"].max() / 1000)
    ax.set_ylim(0, 120)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    fig.savefig(OUT / "profit_by_battery_size.png")


if __name__ == "__main__":
    planning()
    profit()
