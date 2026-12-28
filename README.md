# Offshore wind, battery and hydrogen sizing along UK interconnectors

Code and data for the MSc thesis "Feasibility of Offshore Wind-Integrated Hydrogen Production Along UK Interconnector Corridors" (2025). It ranks the UK interconnectors, then sizes a wind farm and battery on the Viking Link corridor in two ways:

- **Planning Buddy** looks for the design that leaves the least demand unmet.
- **Profit Buddy** looks for the design with the highest profit percentage.

Both are dashboards that run in your browser. Each comes in two versions: `as_submitted` is the code used for the thesis, unchanged, and `corrected` fixes the data problems listed below.

![Planning Buddy dashboard showing the recommended design](results/dashboards/planning_buddy.png)

## Open the dashboards

You need [Python](https://www.python.org/downloads/) 3.11 or newer (tested on 3.11, 3.13 and 3.14). On GitHub, choose **Code > Download ZIP** and unzip it. Open a terminal in the unzipped folder, the one that contains `requirements.txt`, then run these commands.

**Windows**

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run 3_planning_buddy/corrected/app.py
```

**Mac or Linux**

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run 3_planning_buddy/corrected/app.py
```

The dashboard opens at http://localhost:8501. Press **Run**. The thesis data is already loaded, and a run takes under a minute. Press Ctrl+C in the terminal to stop.

For Profit Buddy, use the last command with `4_profit_buddy/corrected/napp.py`, then press **Run now**.

## Results

| | Thesis | Corrected, full year 2024 |
| --- | --- | --- |
| **Planning Buddy:** thesis design (4,750 MW wind, 444 MWh battery) | 2.18% unmet, £202.49/MWh | 16.7% unmet, £271.44/MWh |
| **Planning Buddy:** recommended design | 4,750 MW, 444 MWh | 5,000 MW, 4,000 MWh: 10.9% unmet, £267.35/MWh |
| **Profit Buddy:** best profit percentage | 595 MW, no battery | 595 MW, no battery |
| **Profit Buddy:** profit and yearly revenue | 70.7%, £170.6 million | 100.6%, £201.7 million |

The thesis text gives 2.065% unmet for the 4,750 MW design. That figure belongs to the 5,000 MW, 243-module point.

The corrected Planning Buddy design sits at the upper limit of both search ranges, so it is not a true optimum. The corrected Profit Buddy design sits at the lower limit of the wind range.

![Unmet demand falls as wind capacity and battery size grow](results/corrected/planning_unmet_demand.png)

![Profit percentage falls as battery size grows](results/corrected/profit_by_battery_size.png)

All pictures, with captions, are in [results](results/README.md).

## What was corrected

**Planning Buddy**

- The wind file has no year. The app assumed 2023, which left only 58 hours in common with the Viking Link data. The corrected version uses 2024 and covers 8,760 hours.
- Export hours no longer reduce the total demand used for the unmet percentage.
- The app shows the unmet percentage of the recommended design, not the lowest in the grid.

**Profit Buddy**

- The thesis run used the app's made-up demo data, because `use_demo: true` ignores uploaded files. The corrected version uses the real files by default.
- Viking Link flow is converted from kW to MW and averaged to clock hours.
- Uploaded wind output is scaled to each wind size, instead of being cut off at that size.
- Both price files are converted from euros at 0.84662 GBP per EUR, the European Central Bank average for 2024. The Danish file is labelled in euros. The UK file has no currency, but its 2024 average of 85.81 converts to £72.65/MWh, close to the published £72.58/MWh.

29 February is left out of both apps because the wind year does not contain it.

## Remaining limits

These come from the method and were not changed.

- Wind is a typical year, not actual 2024 weather, so it is not matched to 2024 prices and flows.
- Planning Buddy's cost covers wind only. Batteries and the electrolyser are treated as free, which favours large batteries.
- Profit Buddy uses fixed price thresholds to run the battery. The thesis describes a 48-hour look-ahead, which is not in this code.
- Profit Buddy assumes sales do not affect prices, and limits exports to Denmark to the link's recorded export flow.

## Folders

| Folder | Contents |
| --- | --- |
| `1_interconnector_ranking` | Notebook for thesis section 4.1. Only file paths, saved warnings and an intro cell differ from the original |
| `2_wind_generation` | SAM project and weather file for the 170 x 7 MW wind farm |
| `3_planning_buddy`, `4_profit_buddy` | `as_submitted` and `corrected` versions, with 2024 results in `corrected/results` |
| `data` | Input files. The two price files were renamed, not edited |
| `results` | Captioned pictures: ranking, as submitted, corrected, and dashboard screenshots |
| `tests` | Checks that the dashboards open and give the results above |

## Repeat the results

These commands assume the setup above. On Windows, write `.venv\Scripts\python` in place of `.venv/bin/python`.

```
.venv/bin/python 3_planning_buddy/corrected/run_full_year.py
.venv/bin/python 4_profit_buddy/corrected/run_full_year.py
.venv/bin/python results/make_charts.py
```

For the notebook and the tests:

```
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests
.venv/bin/python -m jupyter lab
```

Run each `as_submitted` app from its own folder. To repeat the thesis run of Planning Buddy, upload `viking_hornsea_generation.csv` and `viking_link.csv`, then set the turbine to 7,000 kW and the farm to 170 turbines.

The ranking notebook starts from its second code cell. The first one needs the 239 MB raw flow download, which is not included.

## Data sources

These are the sources given in the thesis. The files keep their owners' terms.

| Files in `data` and `2_wind_generation` | Source | Terms |
| --- | --- | --- |
| `complete_transformed_data.csv`, `viking_link.csv`, `the_daily_interconnector_metrics.xlsx` | Elexon, Balancing Mechanism Reporting Service (BMRS), interconnector flows | [BMRS Data Licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/) |
| `uk_day_ahead_price.csv`, `denmark_day_ahead_price.csv` | [Ember, European wholesale electricity price data](https://ember-energy.org/data/european-wholesale-electricity-price-data) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `Viking_hornsea.srw` | European Commission Joint Research Centre, typical meteorological year data ([PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en)) | [Free to use, with acknowledgement](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/general-information/usage-conditions-data-protection_en) |
| `viking_hornsea_generation.csv` | Output of the wind farm model in [NREL SAM](https://sam.nrel.gov), using the weather file above | Made for this thesis |

Contains BMRS data © Elexon Limited copyright and database right 2025.

Changes to the source data: the flows were rearranged into one column per interconnector, Viking Link was converted from MW to kW, and the daily metrics were calculated from the flows. The weather data was converted to the SAM format. The price files were renamed.

## Licence

The code is under the [MIT Licence](LICENSE). The source data is not: it stays under the terms listed above.
