# Result pictures

The pictures are kept in separate folders so that thesis results and corrected results are not mixed up.

## Interconnector ranking

From the notebook in `1_interconnector_ranking`. These results are unchanged from the thesis.

![Suitability score](ranking/suitability_score.png)
*Suitability score of each interconnector. NSL ranks first (0.865), then ElecLink (0.543) and Viking Link (0.420).*

![Average flow](ranking/avg_mean_flow.png)
*Average flow.*

![Flow variability](ranking/avg_std_dev.png)
*Average standard deviation of flow.*

![Utilisation](ranking/avg_utilization.png)
*Average utilisation.*

## Corrected results

Full-year 2024 runs on the real data. `make_charts.py` draws them from the saved result tables.

![Unmet demand](corrected/planning_unmet_demand.png)
*Planning Buddy. The recommended design, 5,000 MW with a 4,000 MWh battery, leaves 10.9% of demand unmet. It is the largest design searched, so it is not a true optimum.*

![Profit percentage](corrected/profit_by_battery_size.png)
*Profit Buddy. The best return is 595 MW without a battery. It is the smallest wind farm searched.*

## Dashboards

![Planning Buddy](dashboards/planning_buddy.png)
*Planning Buddy, corrected version, after pressing Run.*

![Profit Buddy](dashboards/profit_buddy.png)
*Profit Buddy, corrected version, after pressing Run now.*

## As submitted in the thesis

**These three charts came from the app's made-up demo data, not real prices and flows.** They are kept as a record of the thesis.

![Figure 4.10](as_submitted/fig_4_10_profit_contours.png)
*Thesis Figure 4.10: profit percentage by wind capacity and battery size.*

![Figure 4.11](as_submitted/fig_4_11_profit_vs_battery.png)
*Thesis Figure 4.11: profit percentage by battery size.*

![Figure 4.12](as_submitted/fig_4_12_profit_vs_wind.png)
*Thesis Figure 4.12: profit percentage by wind capacity.*
