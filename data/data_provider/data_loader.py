def rebuild_explicit_features(df_raw, timestamp_col, target, dataset_name, train_slice, preprocess_mode='raw'):
    if preprocess_mode != 'raw':
        raise ValueError('FourierDB uses the raw data preprocessing mode.')
    excluded = {timestamp_col, target, 'hid', 'Customer', 'Building_ID'}
    columns = [name for name in df_raw.columns if name not in excluded]
    return df_raw[columns + [target]]
