"""Hourly net-load CSV adapter using the framework's existing feature pipeline."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from src.utils.timefeatures import time_features
from data.data_provider.data_loader import rebuild_explicit_features


class Dataset_NetLoad(Dataset):
    def __init__(self, root_path, flag='train', size=None, features='MS',
                 data_path='BE_Net_load.csv', target='Net_load', scale=True,
                 timeenc=0, freq='h', seasonal_patterns=None, cycle=168,
                 align_cycle_by_ts=False, data_preprocess_mode='full'):
        if flag not in ('train', 'val', 'test') or features not in ('S', 'M', 'MS'):
            raise ValueError('Invalid split or features mode')
        self.seq_len, self.label_len, self.pred_len = size or (96, 48, 96)
        if not (0 <= self.label_len <= self.seq_len and self.seq_len > 0 and self.pred_len > 0):
            raise ValueError('Require 0 <= label_len <= seq_len and positive seq_len/pred_len')
        if cycle <= 0:
            raise ValueError('cycle must be positive')
        if pd.tseries.frequencies.to_offset(freq) != pd.tseries.frequencies.to_offset('h'):
            raise ValueError('These net-load datasets are hourly; use --freq h')
        self.scale, self.target, self.features = scale, target, features
        path = Path(root_path) / data_path
        raw = pd.read_csv(path)
        if 'date' not in raw or target not in raw:
            raise ValueError(f'{path}: requires date and {target} columns')
        # BADEN declares UTC. Naive dates in the other files retain their supplied clock.
        # Removing tz after conversion keeps UTC clock values for BADEN calendar features.
        ts = pd.to_datetime(raw['date'], utc=True, errors='raise').dt.tz_localize(None)
        if ts.isna().any() or ts.duplicated().any() or not ts.is_monotonic_increasing:
            raise ValueError(f'{path}: dates must be valid, unique and increasing')
        if not ts.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            raise ValueError(f'{path}: expected continuous hourly rows; gaps require explicit handling')
        raw['date'] = ts
        numeric = raw.drop(columns='date').apply(pd.to_numeric, errors='raise')
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f'{path}: missing/non-finite values; no implicit interpolation')
        raw[numeric.columns] = numeric
        n = len(raw)
        ntrain, ntest = int(n * .7), int(n * .2)
        nval = n - ntrain - ntest
        if ntrain < self.seq_len + self.pred_len or min(nval, ntest) < self.pred_len:
            raise ValueError('Dataset/split too short for selected input and prediction lengths')
        split = {'train': 0, 'val': 1, 'test': 2}[flag]
        starts = [0, ntrain - self.seq_len, ntrain + nval - self.seq_len]
        ends = [ntrain, ntrain + nval, n]
        start, end = starts[split], ends[split]
        frame = (raw[[target]] if features == 'S' else rebuild_explicit_features(
            raw, 'date', target, Path(data_path).stem, (0, ntrain), data_preprocess_mode))
        self.feature_columns = list(frame.columns)
        self.scaler = StandardScaler()
        values = frame.to_numpy(dtype=float)
        if scale:
            self.scaler.fit(values[:ntrain])
            values = self.scaler.transform(values)
        self.data_x = self.data_y = values[start:end].astype(np.float32)
        stamp = ts.iloc[start:end]
        if timeenc == 1:
            self.data_stamp = time_features(pd.DatetimeIndex(stamp), freq=freq).T.astype(np.float32)
        else:
            self.data_stamp = np.column_stack([stamp.dt.month, stamp.dt.day,
                stamp.dt.dayofweek, stamp.dt.hour, stamp.dt.minute // 15]).astype(np.float32)
        # Match existing datasets: phase is relative to the first row, shared across splits.
        self.cycle_index = np.arange(n, dtype=np.int64)[start:end] % cycle
        self.num_entities = 1
        self.feature_dim = self.data_x.shape[1]
        self.split_rows = {'train': ntrain, 'val': nval, 'test': ntest}
        self.timestamps = stamp.reset_index(drop=True)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        end = index + self.seq_len
        begin_y, end_y = end - self.label_len, end + self.pred_len
        return (self.data_x[index:end], self.data_y[begin_y:end_y],
                self.data_stamp[index:end], self.data_stamp[begin_y:end_y],
                torch.tensor(self.cycle_index[end], dtype=torch.long),
                torch.tensor(0, dtype=torch.long))

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
