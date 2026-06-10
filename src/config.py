import os
import torch

# ── General Settings ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
N_FOLDS = 5

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
TEST_PATH = os.path.join(DATA_DIR, 'test.csv')
SUBMISSION_PATH = os.path.join(DATA_DIR, 'sample_submission.csv')
OUTPUT_PATH = os.path.join(BASE_DIR, 'upgraded_final_submission.csv')

# ── Feature Engineering Settings ──────────────────────────────────────────────
RUSH_HOURS = {8, 9, 17, 18, 19}

# Categorical columns (used across models)
CAT_COLS = ['geohash', 'RoadType', 'Weather']

# Continuous columns specifically used by Neural Network
NN_CONT_COLS = [
    'day', 'time_sin', 'time_cos', 'time_quadrant',
    'NumberofLanes', 'Temperature', 'Landmarks', 'LargeVehicles',
    'enc_geo_x_hour', 'enc_geo_x_day', 'enc_geo_x_rush', 'enc_roadtype_x_hour',
    'geo_avg_demand', 'geo_demand_std', 'geo_median_demand',
    'geo_lat', 'geo_lon', 'dist_from_center', 'city_sector',
    'is_rush_hour', 'is_high_demand_zone',
    'lane_temp_interact', 'lane_rush_interact', 'dist_x_rush', 'dist_x_lanes'
]

# ── Model Hyperparameters ─────────────────────────────────────────────────────

# Tabular Neural Network settings
NN_EPOCHS = 20
NN_BATCH_SIZE = 256
NN_LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# CatBoost parameters (tuned via Optuna)
CATBOOST_PARAMS = {
    'iterations': 1385,
    'learning_rate': 0.04466726105463085,
    'depth': 8,
    'l2_leaf_reg': 1.0020065514645082,
    'bagging_temperature': 0.2200057438200556,
    'random_strength': 1.411480350140347,
    'cat_features': CAT_COLS,
    'random_seed': RANDOM_STATE,
    'verbose': 0
}

# LightGBM parameters
LGBM_PARAMS = {
    'n_estimators': 1200,
    'learning_rate': 0.05,
    'num_leaves': 63,
    'max_depth': 7,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_lambda': 3.0,
    'random_state': RANDOM_STATE,
    'verbose': -1
}

# Ridge Meta-Learner settings
RIDGE_ALPHA = 0.5

# Pseudo-Labeling settings
PSEUDO_LABEL_CONFIDENCE_THRESHOLD = 0.60
FINAL_CATBOOST_ITER_MULTIPLIER = 1.3
STACKED_WEIGHT = 0.6
FINAL_PSEUDO_WEIGHT = 0.4
