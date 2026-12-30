# Shared settings for the random forest and the LSTM

The random forest (RF) and the LSTM must use the same settings below. Then we can compare them fairly in the report.
The LSTM notebook `03_lstm.ipynb` already follows these settings, so you can copy code from it.

## 1. Data and target

- Data: the 12 CSV files in `Air_Quality_Beijing/Air_Quality_Beijing/` (not uploaded to GitHub).
- Build a datetime column from `year, month, day, hour`. Sort by `station`, then `datetime`.
- Target: **PM2.5 one hour ahead at the same station**. Make it from the **raw** data, **before** filling missing values:

```python
data["target"] = data.groupby("station")["PM2.5"].shift(-1)
data["target_time"] = data.groupby("station")["datetime"].shift(-1)
```

- Rows with a missing target are **not used**. Never fill the target.

## 2. Train / validation / test split

Split by the time of the **target hour** (`target_time`), not randomly:

| Set | From | To |
| --- | --- | --- |
| Train | 2013-03-01 | 2015-02-28 |
| Validation | 2015-03-01 | 2016-02-29 |
| Test | 2016-03-01 | 2017-02-28 |

Each set is a full "seasonal year" (March to February), so each one has a complete winter (Zhang et al., 2017).

```python
val_start = pd.Timestamp("2015-03-01")
test_start = pd.Timestamp("2016-03-01")
train = data[data["target_time"] < val_start]
val = data[(data["target_time"] >= val_start) & (data["target_time"] < test_start)]
test = data[data["target_time"] >= test_start]
```

Use the validation set for tuning. Use the test set only once, at the end.

## 3. Missing values (inputs only)

Two steps. Both use only information known at hour t:

```python
fill_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wd_sin", "wd_cos"]

# Step 1: mean of the other stations at the same hour
same_hour_mean = data.groupby("datetime")[fill_cols].transform("mean")
data[fill_cols] = data[fill_cols].fillna(same_hour_mean)

# Step 2: forward-fill inside each station, at most 24 hours
data[fill_cols] = data.groupby("station")[fill_cols].ffill(limit=24)
```

Do this **after** making the target (section 1) and **after** making `wd_sin` / `wd_cos` (section 4).

## 4. Input variables

Both models use the same variables at hour t (and before):

- Pollutants: PM2.5, PM10, SO2, NO2, CO, O3
- Weather: TEMP, PRES, DEWP, RAIN, WSPM
- Wind direction as sin / cos of the angle (N = 0°, NNE = 22.5°, ... NNW = 337.5°)
- Time: sin / cos of hour (period 24) and month (period 12)
- Station: one-hot columns

```python
compass = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
angle = data["wd"].map({d: i * 22.5 for i, d in enumerate(compass)})
data["wd_sin"] = np.sin(np.deg2rad(angle))
data["wd_cos"] = np.cos(np.deg2rad(angle))
data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)
data["month_sin"] = np.sin(2 * np.pi * (data["month"] - 1) / 12)
data["month_cos"] = np.cos(2 * np.pi * (data["month"] - 1) / 12)
```

The LSTM reads the previous 24 hours directly. The RF needs **lag features** instead. Make them **after** filling missing values (section 3), **per station**, and only from hour t and before, for example:

```python
g = data.groupby("station")["PM2.5"]
data["pm25_lag1"] = g.shift(1)            # 1 hour before t
data["pm25_lag24"] = g.shift(24)          # same hour, previous day
data["pm25_roll6"] = g.transform(lambda s: s.rolling(6).mean())   # hours t-5 ... t
```

Do **not** use `rolling(..., center=True)`, and do not compute anything on the `target` column.

Scaling: the RF does not need it. If you scale anything, fit the scaler on the train set only.

## 5. Baseline and metrics

- Persistence: the forecast for t+1 is PM2.5 at t (after filling): `data["persistence"] = data["PM2.5"]`.
- Metrics on the test set, in µg/m³: MAE, RMSE, R² (`sklearn.metrics`: `mean_absolute_error`, `mean_squared_error` then square root, `r2_score`).
- Check: the LSTM test set has **102,753** samples. With the settings above, the RF test set should have the same number (all test rows with a non-missing target). If the number is different, tell me.

## 6. Save the test predictions

Please save one CSV so we can merge the two models on `station` + `datetime`:

`results/rf_test_predictions.csv` with columns: `station, datetime, y_true, persistence, pred_rf`

(`datetime` = the target hour.) The LSTM file is `results/lstm_test_predictions.csv` with the same columns, but `pred_lstm`.

## 7. Error analysis: use the same groups

- **Station groups** (hierarchical clustering of daily PM2.5 in the train period, as in Yan et al., 2021):
  - urban: Aotizhongxin, Dongsi, Guanyuan, Gucheng, Nongzhanguan, Tiantan, Wanliu, Wanshouxigong
  - north suburban: Changping, Dingling, Huairou, Shunyi
- **Seasons** (Zhang et al., 2017): spring Mar–May, summer Jun–Aug, autumn Sep–Nov, winter Dec–Feb.
- **Pollution levels** (µg/m³): good ≤ 35, moderate 35–75, polluted 75–150, heavy > 150.
- **Leave-one-station-out:** train on 11 stations, test on the 12th, and **remove the station one-hot columns**.

## 8. Leakage checklist (Wang & Du, 2026)

- [ ] Station isolation: lags and rolling means are made per station.
- [ ] Clock-aligned lags: every station has one row per hour (checked: no missing rows), so `shift(1)` = 1 hour before.
- [ ] Target shift: target = PM2.5 at t+1, from the raw data.
- [ ] Rolling windows do not include the target hour.
- [ ] Train, validation and test do not overlap in time.

## 9. Other

- Random seed: 42.
- Do not upload the data, the `results/` folder or model files. Add them to `.gitignore`:

```
Air_Quality_Beijing/
*.csv
results/
*.keras
```

## Current LSTM result (test set, for reference)

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Persistence | 10.26 | 19.61 | 0.944 |
| LSTM | 9.56 | 17.67 | 0.954 |
