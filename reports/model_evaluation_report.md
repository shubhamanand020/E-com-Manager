# Model Evaluation Report

- Training date: 2026-12-14T13:51:38.174433
- Validation period: 2022-01-01 00:00:00 to 2023-12-02 00:00:00
- Test period: 2023-12-03 00:00:00 to 2024-01-01 00:00:00

## Demand model comparison

| Model | MAE | RMSE | R2 | WAPE | sMAPE |
|---|---:|---:|---:|---:|---:|
| RandomForest | 68.0512 | 86.8679 | 0.3257 | 0.5018 | 0.5807 |
| Naive | 118.0987 | 150.2858 | -1.0183 | 0.8709 | 0.9294 |
| SeasonalNaive7 | 117.6607 | 150.4230 | -1.0220 | 0.8677 | 0.9325 |

## Limitations
- Random chronological holdout is explicitly excluded; final split is chronological.
- Existing `Demand_Forecast_Source` and uplift fields were not used due to unknown provenance.
- Promotion uplift and causal ROI cannot be validated without campaign response data.