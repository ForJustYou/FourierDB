# FourierDB

**A Dual-Band Fourier Network for Regional Net Load Forecasting**

FourierDB reconstructs the low- and high-frequency components of recent observations on the original hourly grid. Its Fourier Dual-Band module (FDB) uses Fourier Band Compression (FBC) and separate predictors for the two bands. A weekly phase template, calendar modulation, and a low-frequency history correction contribute to the final forecast.

![Architecture of FourierDB](assets/architecture.png)

## Project structure

| Path | Contents |
| --- | --- |
| `src/models/` | FourierDB model, frequency-band mapping, and supporting modules |
| `src/exp/` | Training and evaluation |
| `configs/paper.json` | Shared and regional paper configurations |
| `data/` | BADEN dataset, upstream benchmark downloads, and attribution |
| `paper_results/` | Main-table MAE and RMSE results |

## Experimental setup

Experiments use hourly BE, BG, IT, and BADEN data with a 336-hour lookback and 96-, 192-, 336-, and 720-hour horizons. The forecasting backbone uses the most recent 96 hours, with a 4-hour cutoff period. The data are split chronologically in a 70:10:20 ratio and standardized using training data. The model predicts the net load target using historical net load and weather observations plus known future calendar features. Training uses Adam and MSE with validation-MSE checkpoint selection. MAE and RMSE are computed in MW over every forecast step. The main table reports the mean across seeds 2026, 2027, and 2028 for trained models. Seasonal Naive is deterministic.

```sh
pip install -r requirements.txt
python data/download.py
python train.py --dataset BE --horizon 96 --seed 2027
```

See [data sources and terms](data/README.md) and [main results](paper_results/main_results.csv).

## License

Original software is provided under the [MIT License](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md) and [dataset terms](data/README.md) apply to the respective materials.
