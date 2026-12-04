# Datasets

| Dataset | Region | Hourly records | Weather features | Access |
| --- | --- | ---: | ---: | --- |
| BE | Belgium | 35,064 | 8 | [HarmoNet CSV](https://github.com/wubizhi/HarmoNet-NetLoad-Forecasting/blob/b9fe99a3c683f64ba18e9cc6f68aabeeea4d55f8/BE_Net_load.csv) |
| BG | Bulgaria | 35,064 | 8 | [HarmoNet CSV](https://github.com/wubizhi/HarmoNet-NetLoad-Forecasting/blob/b9fe99a3c683f64ba18e9cc6f68aabeeea4d55f8/BG_Net_load.csv) |
| IT | Italy | 35,064 | 8 | [HarmoNet CSV](https://github.com/wubizhi/HarmoNet-NetLoad-Forecasting/blob/b9fe99a3c683f64ba18e9cc6f68aabeeea4d55f8/IT_Net_load.csv) |
| BADEN | TransnetBW control area, Germany | 59,143 | 41 | [Dataset](dataset/BADEN.csv) · [Metadata](BADEN_metadata.json) |

Each CSV contains a `date` column, historical weather features, and a `Net_load` target in MW. BE, BG, and IT retain the published timestamps and target values. Their net load equals total load minus PV output. `python data/download.py` obtains the three CSVs directly from the [HarmoNet author repository](https://github.com/wubizhi/HarmoNet-NetLoad-Forecasting) and verifies their SHA-256 hashes after normalizing line endings. The upstream electricity time series are attributed to [Open Power System Data, time series package 2020-10-06](https://doi.org/10.25832/time_series/2020-10-06). The three prepared CSVs remain subject to their upstream terms.

## BADEN attribution

`BADEN.csv` covers 2020-01-01 00:00 through 2026-09-30 06:00 UTC. The target is the TransnetBW residual load. The hourly table combines resampling and short-gap interpolation of the 15-minute electricity data with six-point aggregation of historical weather. It contains weather estimates from ECMWF IFS.

- Electricity data: **Bundesnetzagentur | SMARD.de**, [market data](https://www.smard.de/en/downloadcenter/download-market-data), [terms](https://www.smard.de/en/datennutzung).
- Weather data: **Open-Meteo**, [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) and [terms](https://open-meteo.com/en/terms), using the Integrated Forecasting System (IFS) of the **European Centre for Medium-Range Weather Forecasts (ECMWF)**.

The adapted BADEN dataset is provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its input snapshot has SHA-256 `afef71c670e7314d1e503cd38150042c2bc9f1d23d3aeeb66095a4be128ddac6`.
