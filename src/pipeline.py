import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd

import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from catboost import CatBoostRegressor
import lightgbm as lgb

warnings.filterwarnings('ignore')

try:
    from src import config
    from src import features
    from src import models
except ImportError:
    import config
    import features
    import models

# Set seeds
np.random.seed(config.RANDOM_STATE)
torch.manual_seed(config.RANDOM_STATE)

def run_pipeline(dry_run=False):
    print("=" * 60)
    print(f"Starting Traffic Demand Forecasting Pipeline (Dry Run: {dry_run})")
    print("=" * 60)

    # ── Step 1: Load Data ─────────────────────────────────────────────────────
    print(f"Loading data from: {config.DATA_DIR}...")
    if not os.path.exists(config.TRAIN_PATH) or not os.path.exists(config.TEST_PATH):
        raise FileNotFoundError(f"Datasets not found in {config.DATA_DIR}. Please check paths.")

    raw_train = pd.read_csv(config.TRAIN_PATH)
    raw_test = pd.read_csv(config.TEST_PATH)

    if dry_run:
        print("Dry run active: limiting datasets to 1000 rows.")
        raw_train = raw_train.head(1000)
        raw_test = raw_test.head(500)

    print(f"Loaded Train: {raw_train.shape} | Test: {raw_test.shape}")

    # Extract temporary hour for OOF target encoding
    for df in [raw_train, raw_test]:
        df['hour_of_day'] = df['timestamp'].str.split(':', expand=True)[0].astype(int)

    # ── Step 2: Decode Geohash Coords ─────────────────────────────────────────
    print("Decoding geohash to coordinates...")
    for df in [raw_train, raw_test]:
        df['geo_lat'], df['geo_lon'] = features.decode_geohash_coords(df['geohash'])

    city_center_lat = raw_train['geo_lat'].mean()
    city_center_lon = raw_train['geo_lon'].mean()

    for df in [raw_train, raw_test]:
        df['dist_from_center'] = np.sqrt(
            (df['geo_lat'] - city_center_lat) ** 2 +
            (df['geo_lon'] - city_center_lon) ** 2
        )
        df['city_sector'] = (
            (df['geo_lat'] >= city_center_lat).astype(int) * 2 +
            (df['geo_lon'] >= city_center_lon).astype(int)
        )

    # ── Step 3: Out-Of-Fold Target Encoding ───────────────────────────────────
    print("Computing out-of-fold target encodings...")
    for df in [raw_train, raw_test]:
        df['is_rush_hour'] = df['hour_of_day'].isin(config.RUSH_HOURS).astype(int)

    encoding_specs = [
        (['geohash', 'hour_of_day'],  'enc_geo_x_hour'),
        (['geohash', 'day'],          'enc_geo_x_day'),
        (['geohash', 'is_rush_hour'], 'enc_geo_x_rush'),
        (['RoadType', 'hour_of_day'], 'enc_roadtype_x_hour'),
    ]

    for group_keys, col_name in encoding_specs:
        tr_col, te_col = features.oof_encode_column(
            raw_train, raw_test, group_keys, target='demand', out_col=col_name,
            n_folds=2 if dry_run else config.N_FOLDS, seed=config.RANDOM_STATE
        )
        raw_train[col_name] = tr_col.values
        raw_test[col_name] = te_col

    # Drop helper hour column
    raw_train.drop(columns=['hour_of_day'], inplace=True)
    raw_test.drop(columns=['hour_of_day'],  inplace=True)

    # ── Step 4: Geohash Aggregates & Preprocessing ────────────────────────────
    print("Computing geohash baseline demand and variability...")
    raw_train, raw_test, fallback_demand = features.compute_geohash_aggregates(raw_train, raw_test)

    print("Running main preprocessing (imputation, binary mapping, interactions)...")
    processed_train, ref_temp = features.preprocess_traffic_features(
        raw_train, is_train=True, fallback_demand=fallback_demand
    )
    processed_test, _ = features.preprocess_traffic_features(
        raw_test, is_train=False, ref_temp=ref_temp, fallback_demand=fallback_demand
    )

    # ── Step 5: Encode and Scale for Neural Network & Trees ───────────────────
    print("Scaling and encoding for Neural Net vs. Decision Trees...")
    nn_train = processed_train.copy()
    nn_test = processed_test.copy()

    demand_scaler = MinMaxScaler()
    nn_train['demand_scaled'] = demand_scaler.fit_transform(nn_train[['demand']])

    label_encoders = {}
    for col in config.CAT_COLS:
        enc = LabelEncoder()
        all_vals = pd.concat([nn_train[col], nn_test[col]]).astype(str)
        enc.fit(all_vals)
        nn_train[col] = enc.transform(nn_train[col].astype(str))
        nn_test[col] = enc.transform(nn_test[col].astype(str))
        label_encoders[col] = enc

    feature_scaler = StandardScaler()
    nn_train[config.NN_CONT_COLS] = feature_scaler.fit_transform(nn_train[config.NN_CONT_COLS])
    nn_test[config.NN_CONT_COLS] = feature_scaler.transform(nn_test[config.NN_CONT_COLS])

    tree_feature_cols = [c for c in processed_train.columns if c not in ['Index', 'demand']]
    tree_train_X = processed_train[tree_feature_cols]
    tree_train_y = processed_train['demand']
    tree_test_X = processed_test[tree_feature_cols]

    lgb_train_X = tree_train_X.copy()
    lgb_test_X = tree_test_X.copy()
    for col in config.CAT_COLS:
        lgb_train_X[col] = lgb_train_X[col].astype('category')
        lgb_test_X[col] = lgb_test_X[col].astype('category')

    # ── Step 6: 5-Fold Cross Validation & Stacking OOF Training ────────────────
    print("Initiating cross-validation stacking pipeline...")
    device = config.DEVICE
    print(f"Computing on device: {device}")

    embed_config = [
        (len(label_encoders[col].classes_), min(50, (len(label_encoders[col].classes_) + 1) // 2))
        for col in config.CAT_COLS
    ]

    n_folds = 2 if dry_run else config.N_FOLDS
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=config.RANDOM_STATE)

    oof_nn = np.zeros(len(nn_train))
    oof_cb = np.zeros(len(tree_train_X))
    oof_lgb = np.zeros(len(lgb_train_X))
    actual_demand = processed_train['demand'].values

    test_nn_preds = np.zeros(len(nn_test))
    test_cb_preds = np.zeros(len(tree_test_X))
    test_lgb_preds = np.zeros(len(lgb_test_X))

    for fold_num, (tr_idx, val_idx) in enumerate(kf.split(nn_train), 1):
        print(f"\n--- FOLD {fold_num}/{n_folds} ---")
        
        # 1. Neural Network
        print("  [NN] Training...")
        nn_tr = nn_train.iloc[tr_idx]
        nn_val = nn_train.iloc[val_idx]
        nn_epochs = 1 if dry_run else config.NN_EPOCHS
        nn_val_p, nn_te_p = models.train_nn_one_fold(
            nn_tr, nn_val, nn_test, config.CAT_COLS, config.NN_CONT_COLS,
            embed_config, device, demand_scaler, n_epochs=nn_epochs
        )
        oof_nn[val_idx] = np.clip(nn_val_p, 0, None)
        test_nn_preds += np.clip(nn_te_p, 0, None) / n_folds
        print(f"  [NN] Fold R2: {r2_score(actual_demand[val_idx], oof_nn[val_idx]):.4f}")

        # 2. CatBoost
        print("  [CatBoost] Training...")
        cb_tr_X, cb_val_X = tree_train_X.iloc[tr_idx], tree_train_X.iloc[val_idx]
        cb_tr_y, cb_val_y = tree_train_y.iloc[tr_idx], tree_train_y.iloc[val_idx]
        
        cb_params = config.CATBOOST_PARAMS.copy()
        if dry_run:
            cb_params['iterations'] = 10
        
        cb_model = CatBoostRegressor(**cb_params)
        cb_model.fit(cb_tr_X, cb_tr_y, eval_set=(cb_val_X, cb_val_y), early_stopping_rounds=50)
        oof_cb[val_idx] = np.clip(cb_model.predict(cb_val_X), 0, None)
        test_cb_preds += np.clip(cb_model.predict(tree_test_X), 0, None) / n_folds
        print(f"  [CatBoost] Fold R2: {r2_score(actual_demand[val_idx], oof_cb[val_idx]):.4f}")

        # 3. LightGBM
        print("  [LightGBM] Training...")
        lgb_tr_X = lgb_train_X.iloc[tr_idx]
        lgb_val_X = lgb_train_X.iloc[val_idx]
        lgb_tr_y = tree_train_y.iloc[tr_idx]
        lgb_val_y = tree_train_y.iloc[val_idx]

        lgb_params = config.LGBM_PARAMS.copy()
        if dry_run:
            lgb_params['n_estimators'] = 10
            
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_model.fit(
            lgb_tr_X, lgb_tr_y,
            eval_set=[(lgb_val_X, lgb_val_y)],
            callbacks=[lgb.early_stopping(10 if dry_run else 50, verbose=False)]
        )
        oof_lgb[val_idx] = np.clip(lgb_model.predict(lgb_val_X), 0, None)
        test_lgb_preds += np.clip(lgb_model.predict(lgb_test_X), 0, None) / n_folds
        print(f"  [LightGBM] Fold R2: {r2_score(actual_demand[val_idx], oof_lgb[val_idx]):.4f}")

    print("\n" + "=" * 50)
    print("  OVERALL OOF RESULTS")
    print(f"  NN        R2: {r2_score(actual_demand, oof_nn):.4f}")
    print(f"  CatBoost  R2: {r2_score(actual_demand, oof_cb):.4f}")
    print(f"  LightGBM  R2: {r2_score(actual_demand, oof_lgb):.4f}")
    print("=" * 50)

    # ── Step 7: Ridge Stacking Meta-Learner ───────────────────────────────────
    print("\nTraining Ridge meta-learner on full OOF predictions...")
    meta_train_X = np.column_stack([oof_nn, oof_cb, oof_lgb])
    meta_test_X  = np.column_stack([test_nn_preds, test_cb_preds, test_lgb_preds])

    meta_learner = Ridge(alpha=config.RIDGE_ALPHA)
    meta_learner.fit(meta_train_X, actual_demand)

    stacked_train_preds = meta_learner.predict(meta_train_X)
    stacked_test_preds  = meta_learner.predict(meta_test_X)

    print("\n" + "=" * 50)
    print("  Stacked Ensemble - Full OOF Metrics")
    print(f"  R2  : {r2_score(actual_demand, stacked_train_preds):.4f}")
    print(f"  MAE : {mean_absolute_error(actual_demand, stacked_train_preds):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(actual_demand, stacked_train_preds)):.4f}")
    print("=" * 50)
    coeffs = meta_learner.coef_
    print(f"  Meta-weights -> NN: {coeffs[0]:.4f} | CB: {coeffs[1]:.4f} | LGB: {coeffs[2]:.4f}")

    # ── Step 8: Confident Pseudo-Labeling ─────────────────────────────────────
    print("\nRunning confident pseudo-labeling...")
    model_preds_matrix = np.column_stack([test_nn_preds, test_cb_preds, test_lgb_preds])
    prediction_disagreement = model_preds_matrix.std(axis=1)

    confidence_threshold = np.quantile(prediction_disagreement, config.PSEUDO_LABEL_CONFIDENCE_THRESHOLD)
    confident_mask = prediction_disagreement <= confidence_threshold

    print(f"  Total test rows        : {len(confident_mask):,}")
    print(f"  Confident rows (used)  : {confident_mask.sum():,} ({100*confident_mask.mean():.0f}%)")

    pseudo_X = tree_test_X[confident_mask].copy()
    pseudo_y = pd.Series(
        np.clip(stacked_test_preds[confident_mask], 0, None), name='demand'
    )

    expanded_X = pd.concat([tree_train_X, pseudo_X], axis=0, ignore_index=True)
    expanded_y = pd.concat([tree_train_y, pseudo_y], axis=0, ignore_index=True)

    print(f"  Original train size: {len(tree_train_X):,}")
    print(f"  Expanded train size: {len(expanded_X):,}")

    print("\nTraining final model on expanded dataset...")
    final_params = config.CATBOOST_PARAMS.copy()
    if dry_run:
        final_params['iterations'] = 15
    else:
        final_params['iterations'] = int(final_params.get('iterations', 1000) * config.FINAL_CATBOOST_ITER_MULTIPLIER)
    
    final_model = CatBoostRegressor(**final_params)
    final_model.fit(expanded_X, expanded_y)

    print("\nGenerating final predictions...")
    final_preds = np.clip(final_model.predict(tree_test_X), a_min=0, a_max=None)

    # 60% Stacked + 40% Final Pseudo-labeled model
    ultimate_preds = config.STACKED_WEIGHT * stacked_test_preds + config.FINAL_PSEUDO_WEIGHT * final_preds
    ultimate_preds = np.clip(ultimate_preds, 0, None)

    # ── Step 9: Export Submission ─────────────────────────────────────────────
    submission = pd.DataFrame({
        'Index' : raw_test['Index'],
        'demand': ultimate_preds
    })

    submission.to_csv(config.OUTPUT_PATH, index=False)
    print("\n" + "=" * 50)
    print(f"Submission saved: '{config.OUTPUT_PATH}'")
    print(f"  Rows        : {len(submission):,}")
    print(f"  Demand min  : {ultimate_preds.min():.4f}")
    print(f"  Demand max  : {ultimate_preds.max():.4f}")
    print(f"  Demand mean : {ultimate_preds.mean():.4f}")
    print(f"  Demand std  : {ultimate_preds.std():.4f}")
    print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Demand Forecasting Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Run with subset of data and fewer iterations for testing")
    args = parser.parse_args()
    
    run_pipeline(dry_run=args.dry_run)
