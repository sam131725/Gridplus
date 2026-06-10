import numpy as np
import pandas as pd
import pygeohash as geohash
from sklearn.model_selection import KFold

try:
    from src import config
except ImportError:
    import config

def decode_geohash_coords(series):
    """
    Decodes a pandas Series of geohash strings to (latitude, longitude) coordinates.
    """
    coords = series.apply(lambda h: geohash.decode(h) if pd.notna(h) else (0.0, 0.0))
    lats = coords.apply(lambda c: c[0])
    lons = coords.apply(lambda c: c[1])
    return lats, lons

def oof_encode_column(train_df, test_df, group_keys, target='demand',
                       out_col=None, n_folds=config.N_FOLDS, seed=config.RANDOM_STATE):
    """
    Generalized Out-Of-Fold (OOF) target encoder.
    Computes mean(target) per group using only out-of-fold rows for training data
    to prevent target leakage. Uses global mean for test data.
    """
    if out_col is None:
        out_col = 'oof_' + '_x_'.join(group_keys)
    
    fallback = train_df[target].mean()
    train_out = pd.Series(np.nan, index=train_df.index, name=out_col)
    
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr_idx, val_idx in splitter.split(train_df):
        fold_tr  = train_df.iloc[tr_idx]
        fold_val = train_df.iloc[val_idx]
        
        stats = (
            fold_tr.groupby(group_keys)[target]
            .mean().reset_index()
            .rename(columns={target: '_enc'})
        )
        merged = fold_val.merge(stats, on=group_keys, how='left')
        train_out.iloc[val_idx] = merged['_enc'].values
    
    train_out.fillna(fallback, inplace=True)
    
    # Test: use global (all-train) statistics
    global_stats = (
        train_df.groupby(group_keys)[target]
        .mean().reset_index()
        .rename(columns={target: '_enc'})
    )
    test_merged = test_df.merge(global_stats, on=group_keys, how='left')
    test_out = test_merged['_enc'].fillna(fallback).values
    
    return train_out, test_out

def compute_geohash_aggregates(train_df, test_df):
    """
    Computes baseline demand, median demand, and standard deviation of demand 
    for each geohash on training data, then merges them back into both dataframes.
    """
    fallback_demand = train_df['demand'].mean()
    
    geo_baseline = (
        train_df.groupby('geohash')['demand']
        .mean().reset_index()
        .rename(columns={'demand': 'geo_avg_demand'})
    )
    geo_variability = (
        train_df.groupby('geohash')['demand']
        .std().reset_index()
        .rename(columns={'demand': 'geo_demand_std'})
    )
    geo_median = (
        train_df.groupby('geohash')['demand']
        .median().reset_index()
        .rename(columns={'demand': 'geo_median_demand'})
    )
    
    # Merge on train_df
    train_df = train_df.merge(geo_baseline,    on='geohash', how='left')
    train_df = train_df.merge(geo_variability, on='geohash', how='left')
    train_df = train_df.merge(geo_median,      on='geohash', how='left')
    
    # Merge on test_df
    test_df = test_df.merge(geo_baseline,    on='geohash', how='left')
    test_df = test_df.merge(geo_variability, on='geohash', how='left')
    test_df = test_df.merge(geo_median,      on='geohash', how='left')
    
    # High-demand zone flag (top quartile of geohashes)
    demand_q75 = geo_baseline['geo_avg_demand'].quantile(0.75)
    train_df['is_high_demand_zone'] = (train_df['geo_avg_demand'] >= demand_q75).astype(int)
    test_df['is_high_demand_zone']  = (test_df['geo_avg_demand']  >= demand_q75).astype(int)
    
    return train_df, test_df, fallback_demand

def preprocess_traffic_features(df, is_train=False, ref_temp=None, fallback_demand=0.0):
    """
    Transforms raw traffic dataframe into model-ready features.
    Handles cyclic time encoding, binary mapping, imputation, and interactions.
    """
    df = df.copy()
    
    # -- Cyclic time encoding (preserves continuity, e.g., 23:59 ≈ 00:00) --
    time_parts   = df['timestamp'].str.split(':', expand=True).astype(int)
    mins_elapsed = time_parts[0] * 60 + time_parts[1]
    df['time_sin'] = np.sin(2 * np.pi * mins_elapsed / 1440)
    df['time_cos'] = np.cos(2 * np.pi * mins_elapsed / 1440)
    df['time_quadrant'] = (mins_elapsed // 360).astype(int)
    df.drop(columns=['timestamp'], inplace=True)
    
    # -- Categorical imputation --
    df['RoadType'] = df['RoadType'].fillna('Unknown')
    df['Weather']  = df['Weather'].fillna('Clear')
    
    # -- Temperature: fit median on train, apply to both --
    if is_train:
        ref_temp = df['Temperature'].median()
    df['Temperature'] = df['Temperature'].fillna(ref_temp)
    
    # -- Binary encoding --
    binary_map = {'Yes': 1, 'No': 0, 'Allowed': 1, 'Not Allowed': 0}
    df['Landmarks']     = df['Landmarks'].map(binary_map).fillna(0).astype(float)
    df['LargeVehicles'] = df['LargeVehicles'].map(binary_map).fillna(0).astype(float)
    
    # -- Interaction features --
    df['lane_temp_interact']    = df['NumberofLanes'] * df['Temperature']
    df['lane_rush_interact']    = df['NumberofLanes'] * df['is_rush_hour']
    df['dist_x_rush']           = df['dist_from_center'] * df['is_rush_hour']
    df['dist_x_lanes']          = df['dist_from_center'] * df['NumberofLanes']

    # -- Fill geo aggregate NaNs (for unseen geohashes in test) --
    for col in ['geo_avg_demand', 'geo_demand_std', 'geo_median_demand']:
        df[col] = df[col].fillna(fallback_demand)
    
    return df, ref_temp
