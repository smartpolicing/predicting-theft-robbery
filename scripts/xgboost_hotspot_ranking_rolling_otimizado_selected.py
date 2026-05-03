#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hotspot Prediction with Selected Features — Rolling Horizon Evaluation
- Hotspot target based on ranking by time window
- Threshold fixed at 75%
- Rolling horizon: 30-day train / 7-day test / 7-day step
- Uses previously selected features from feature-selection run
- SHAP disabled by default for faster full execution
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from sklearn.base import clone
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from imblearn.under_sampling import RandomUnderSampler

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================

BASE_PATH = Path('/Users/')
INPUT_FILE = BASE_PATH / 'RESULTADO_CORRIGIDO.csv'
SELECTED_FEATURES_FILE = BASE_PATH / 'RESULTS_HOTSPOT_RANKING_ROLLING_75_FS_selected_features.csv'
USE_SELECTED_FEATURES = True

TRAIN_DAYS = 30
TEST_DAYS = 7
STEP_DAYS = 7
HOTSPOT_THRESHOLDS = [0.75]
SEEDS = [42, 7, 123, 2024, 33, 99, 555, 8080, 2718, 31415]
PRIMARY_THRESHOLD = 0.75
SHAP_ENABLED = False
SHAP_TARGET_THRESHOLD = 0.75
SHAP_MAX_BACKGROUND = 150
SHAP_MAX_SAMPLE = 150

# ============================================================
# COLUMN RENAMING
# ============================================================

COLUMN_MAPPING = {
    'Ano': 'Year',
    'Mes': 'Month',
    'Dia': 'Day',
    '4Horas': 'FourHourWindow',
    'Dia_Semana': 'DayOfWeek',
    'Final_de_Semana': 'Weekend',
    'Estacao': 'Season',
    'Temperatura': 'Temperature',
    'Nebulosidade': 'Cloudiness',
    'Soma_Total_Vizinhos': 'Total_Neighbor_Events',
    'comercio': 'commerce',
    'arte': 'art',
    'parque': 'park',
    'banco': 'bank',
    'bar': 'bar',
    'restaurante': 'restaurant',
    'parada_onibus': 'bus_stop',
    'estacionamento': 'parking',
    'igreja': 'church',
    'policia': 'police',
    'educacao': 'education',
    'esporte': 'sports',
    'saude': 'health',
    'centro_comunitario': 'community_center',
    'posto_de_gasolina': 'gas_station',
    'governo': 'government',
    'hotel': 'hotel',
    'industria': 'industry',
    'loterica': 'lottery_shop',
    'ponto_taxi': 'taxi_stand',
    'banheiro_publico': 'public_restroom',
    'eventos_2dias': 'events_2days',
    'eventos_7dias': 'events_7days',
    'eventos_30dias': 'events_30days'
}

MINMAX_COLS = [
    'Year', 'Month', 'Day', 'FourHourWindow',
    'DayOfWeek', 'Weekend', 'Season',
    'Temperature', 'Cloudiness'
]

Z_COLS = [
    'events_2days', 'events_7days', 'events_30days',
    'commerce', 'art', 'park', 'bank', 'bar', 'restaurant',
    'bus_stop', 'parking', 'church', 'police',
    'education', 'sports', 'health', 'community_center',
    'gas_station', 'government', 'hotel', 'industry',
    'lottery_shop', 'taxi_stand', 'public_restroom',
    'Total_Neighbor_Events'
]

LABEL_COLS = ['id']
TIME_GROUP_COLS = ['Year', 'Month', 'Day', 'FourHourWindow']
CRIME_COL = 'PED_FURTO_ROUBO'

# ============================================================
# HELPERS
# ============================================================


def safe_roc_auc(y_true, y_prob):
    """Return AUC when both classes are present; otherwise NaN."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)



def evaluate_model(model_name, threshold_label, fold_id, seed, y_test, y_prob, y_pred,
                   train_start, train_end, test_start, test_end):
    return {
        'HotspotThreshold': threshold_label,
        'Fold': fold_id,
        'Seed': seed,
        'Model': model_name,
        'TrainStart': train_start,
        'TrainEnd': train_end,
        'TestStart': test_start,
        'TestEnd': test_end,
        'TestSize': int(len(y_test)),
        'PositiveRate_Test': float(np.mean(y_test)),
        'AUC': safe_roc_auc(y_test, y_prob),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1': f1_score(y_test, y_pred, zero_division=0)
    }



def apply_transformations_train_test(X_train, X_test, minmax_cols, z_cols, label_cols):
    X_train_t = X_train.copy()
    X_test_t = X_test.copy()

    valid_minmax = [c for c in minmax_cols if c in X_train_t.columns]
    valid_z = [c for c in z_cols if c in X_train_t.columns]
    valid_label = [c for c in label_cols if c in X_train_t.columns]

    if valid_minmax:
        mm = MinMaxScaler()
        X_train_t[valid_minmax] = mm.fit_transform(X_train_t[valid_minmax])
        X_test_t[valid_minmax] = mm.transform(X_test_t[valid_minmax])

    if valid_z:
        ss = StandardScaler()
        X_train_t[valid_z] = ss.fit_transform(X_train_t[valid_z])
        X_test_t[valid_z] = ss.transform(X_test_t[valid_z])

    for col in valid_label:
        le = LabelEncoder()
        combined = pd.concat([X_train_t[col], X_test_t[col]], axis=0).astype(str)
        le.fit(combined)
        X_train_t[col] = le.transform(X_train_t[col].astype(str))
        X_test_t[col] = le.transform(X_test_t[col].astype(str))

    return X_train_t, X_test_t



def define_hotspots_by_ranking(df, crime_col, group_cols, thresholds):
    """
    For each time window, mark as hotspot the minimum set of grids whose cumulative
    crime count reaches a threshold. Ties at the cutoff crime count are fully included.
    """
    df = df.copy()
    for thr in thresholds:
        thr_label = int(thr * 100)
        df[f'target_{thr_label}'] = 0

    for _, idx in df.groupby(group_cols).groups.items():
        g = df.loc[idx].copy()
        total_crime = g[crime_col].sum()

        if pd.isna(total_crime) or total_crime <= 0:
            continue

        g = g.sort_values(by=crime_col, ascending=False)
        g['cum_crime'] = g[crime_col].cumsum()

        for thr in thresholds:
            thr_label = int(thr * 100)
            cutoff = total_crime * thr
            eligible = g[g['cum_crime'] >= cutoff]
            if eligible.empty:
                selected_idx = g.index
            else:
                cutoff_crime_value = eligible.iloc[0][crime_col]
                selected_idx = g[g[crime_col] >= cutoff_crime_value].index
            df.loc[selected_idx, f'target_{thr_label}'] = 1

    return df



def build_rolling_folds(df, date_col, train_days=30, test_days=7, step_days=7):
    """Create calendar-based rolling horizon folds."""
    min_date = df[date_col].min()
    max_date = df[date_col].max()

    folds = []
    fold_id = 1
    current_train_start = min_date

    while True:
        train_start = current_train_start
        train_end = train_start + pd.Timedelta(days=train_days - 1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.Timedelta(days=test_days - 1)

        if test_end > max_date:
            break

        train_mask = (df[date_col] >= train_start) & (df[date_col] <= train_end)
        test_mask = (df[date_col] >= test_start) & (df[date_col] <= test_end)

        if train_mask.sum() > 0 and test_mask.sum() > 0:
            folds.append({
                'Fold': fold_id,
                'train_start': train_start,
                'train_end': train_end,
                'test_start': test_start,
                'test_end': test_end,
                'train_mask': train_mask,
                'test_mask': test_mask
            })
            fold_id += 1

        current_train_start = current_train_start + pd.Timedelta(days=step_days)

    return folds



def summarize_results(df_results):
    metric_cols = ['AUC', 'Precision', 'Recall', 'F1']
    summary_mean = df_results.groupby(['HotspotThreshold', 'Model'])[metric_cols].mean().reset_index()
    summary_std = df_results.groupby(['HotspotThreshold', 'Model'])[metric_cols].std().reset_index()

    formatted_rows = []
    for _, row_mean in summary_mean.iterrows():
        mask = (
            (summary_std['HotspotThreshold'] == row_mean['HotspotThreshold']) &
            (summary_std['Model'] == row_mean['Model'])
        )
        row_std = summary_std.loc[mask].iloc[0]
        formatted_rows.append({
            'HotspotThreshold': row_mean['HotspotThreshold'],
            'Model': row_mean['Model'],
            'AUC': f"{row_mean['AUC']:.3f} ± {row_std['AUC']:.3f}",
            'Precision': f"{row_mean['Precision']:.3f} ± {row_std['Precision']:.3f}",
            'Recall': f"{row_mean['Recall']:.3f} ± {row_std['Recall']:.3f}",
            'F1': f"{row_mean['F1']:.3f} ± {row_std['F1']:.3f}"
        })

    summary_formatted = pd.DataFrame(formatted_rows)
    return summary_mean, summary_std, summary_formatted



def load_selected_features(selected_features_file):
    if not selected_features_file.exists():
        raise FileNotFoundError(f'Selected features file not found: {selected_features_file}')

    df_sel = pd.read_csv(selected_features_file)

    if 'SelectedFeature' not in df_sel.columns:
        raise ValueError("Selected features file must contain a column named 'SelectedFeature'.")

    selected_features = (
        df_sel['SelectedFeature']
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    if not selected_features:
        raise ValueError('Selected features file is empty.')

    return selected_features


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

print('\nLoading data...')
if not INPUT_FILE.exists():
    raise FileNotFoundError(f'Input file not found: {INPUT_FILE}')

data = pd.read_csv(INPUT_FILE)
data = data.rename(columns=COLUMN_MAPPING)
data = data.drop(columns=['Unnamed: 0', 'OUTROS'], errors='ignore')

required_cols = ['Year', 'Month', 'Day', 'FourHourWindow', CRIME_COL, 'id']
missing_required = [c for c in required_cols if c not in data.columns]
if missing_required:
    raise ValueError(f'Missing required columns: {missing_required}')

data['Date'] = pd.to_datetime(
    data[['Year', 'Month', 'Day']].astype(int).rename(
        columns={'Year': 'year', 'Month': 'month', 'Day': 'day'}
    ),
    errors='coerce'
)

if data['Date'].isna().any():
    bad_rows = int(data['Date'].isna().sum())
    raise ValueError(f'Could not parse Date for {bad_rows} rows.')

print('Defining hotspot targets by ranking...')
data = define_hotspots_by_ranking(
    df=data,
    crime_col=CRIME_COL,
    group_cols=TIME_GROUP_COLS,
    thresholds=HOTSPOT_THRESHOLDS
)

target_cols = [f'target_{int(t * 100)}' for t in HOTSPOT_THRESHOLDS]

# Keep PED_FURTO_ROUBO out of features; keep neighbor counts as predictor.
feature_data = data.drop(columns=[CRIME_COL], errors='ignore').copy()

feature_cols = [c for c in feature_data.columns if c not in target_cols + ['Date']]
feature_cols = [c for c in feature_cols if c not in ['cum_crime']]

if USE_SELECTED_FEATURES:
    selected_features = load_selected_features(SELECTED_FEATURES_FILE)

    missing_selected = [c for c in selected_features if c not in feature_cols]
    if missing_selected:
        print('\nWarning: the following selected features were not found in the dataset:')
        print(missing_selected)

    feature_cols = [c for c in selected_features if c in feature_cols]

    if not feature_cols:
        raise ValueError('No selected features matched the available dataset columns.')

    print(f'\nUsing {len(feature_cols)} selected features:')
    print(feature_cols)
else:
    print(f'\nUsing all available features: {len(feature_cols)}')

# Report target prevalence
prevalence_rows = []
for thr in HOTSPOT_THRESHOLDS:
    thr_label = int(thr * 100)
    prevalence_rows.append({
        'HotspotThreshold': thr_label,
        'PositiveRate': float(data[f'target_{thr_label}'].mean())
    })

df_prevalence = pd.DataFrame(prevalence_rows)
print('\nTarget prevalence:')
print(df_prevalence)

# ============================================================
# BUILD ROLLING FOLDS
# ============================================================

folds = build_rolling_folds(
    df=feature_data,
    date_col='Date',
    train_days=TRAIN_DAYS,
    test_days=TEST_DAYS,
    step_days=STEP_DAYS
)

if not folds:
    raise ValueError('No valid rolling folds were created. Check the date range in RESULTADO.csv.')

print(f"\nCreated {len(folds)} rolling folds: {TRAIN_DAYS}d train / {TEST_DAYS}d test / {STEP_DAYS}d step")

# ============================================================
# MODEL DEFINITIONS
# ============================================================

base_models = {
    'RandomForest': RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight={0: 1, 1: 5},
        max_features='sqrt',
        n_jobs=-1
    ),
    'HGB': HistGradientBoostingClassifier(
        max_depth=10,
        learning_rate=0.05,
        max_iter=500,
        min_samples_leaf=20,
        l2_regularization=1.0,
    )
}

# ============================================================
# TRAIN / TEST LOOP
# ============================================================

results = []
shap_importances = {'RandomForest': [], 'HGB': [], 'XGBoost': []}

for thr in HOTSPOT_THRESHOLDS:
    thr_label = int(thr * 100)
    target_col = f'target_{thr_label}'

    print(f"\n{'=' * 80}\nHOTSPOT THRESHOLD = {thr_label}%\n{'=' * 80}")

    y_all = feature_data[target_col].copy()
    X_all = feature_data[feature_cols].copy()

    for fold in folds:
        print(
            f"\nFold {fold['Fold']}: train {fold['train_start'].date()} to {fold['train_end'].date()} | "
            f"test {fold['test_start'].date()} to {fold['test_end'].date()}"
        )

        X_train_raw = X_all.loc[fold['train_mask']].copy()
        X_test_raw = X_all.loc[fold['test_mask']].copy()
        y_train = y_all.loc[fold['train_mask']].copy()
        y_test = y_all.loc[fold['test_mask']].copy()

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            print('Skipped fold due to single-class train or test target.')
            continue

        for seed in SEEDS:
            X_train, X_test = apply_transformations_train_test(
                X_train_raw, X_test_raw,
                minmax_cols=MINMAX_COLS,
                z_cols=Z_COLS,
                label_cols=LABEL_COLS
            )

            rus = RandomUnderSampler(sampling_strategy=1.0, random_state=seed + 1000)
            X_train_res, y_train_res = rus.fit_resample(X_train, y_train)

            # ------------------------------
            # RF / HGB
            # ------------------------------
            for model_name, base_model in base_models.items():
                model = clone(base_model)
                if hasattr(model, 'random_state'):
                    model.set_params(random_state=seed)

                model.fit(X_train_res, y_train_res)
                y_prob = model.predict_proba(X_test)[:, 1]
                y_pred = (y_prob > 0.5).astype(int)

                results.append(evaluate_model(
                    model_name=model_name,
                    threshold_label=thr_label,
                    fold_id=fold['Fold'],
                    seed=seed,
                    y_test=y_test,
                    y_prob=y_prob,
                    y_pred=y_pred,
                    train_start=fold['train_start'].date(),
                    train_end=fold['train_end'].date(),
                    test_start=fold['test_start'].date(),
                    test_end=fold['test_end'].date()
                ))

                if SHAP_ENABLED and thr == SHAP_TARGET_THRESHOLD and model_name in shap_importances:
                    bg_n = min(SHAP_MAX_BACKGROUND, len(X_train_res))
                    sample_n = min(SHAP_MAX_SAMPLE, len(X_test))
                    if bg_n >= 10 and sample_n >= 10:
                        X_background = X_train_res.sample(bg_n, random_state=seed)
                        X_shap_sample = X_test.sample(sample_n, random_state=seed)
                        try:
                            expl = shap.PermutationExplainer(model.predict_proba, X_background)
                            shap_values = expl(X_shap_sample).values[:, :, 1]
                            shap_importances[model_name].append(np.abs(shap_values).mean(axis=0))
                        except Exception as e:
                            print(f'SHAP failed for {model_name}, fold {fold["Fold"]}, seed {seed}: {e}')

            # ------------------------------
            # XGBoost
            # ------------------------------
            n_pos = (y_train == 1).sum()
            n_neg = (y_train == 0).sum()
            scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

            dtrain = xgb.DMatrix(X_train_res, label=y_train_res)
            dtest = xgb.DMatrix(X_test)
            xgb_params = {
                'objective': 'binary:logistic',
                'learning_rate': 0.05,
                'eval_metric': 'aucpr',
                'max_depth': 8,
                'subsample': 0.8,
                'scale_pos_weight': scale_pos_weight,
                'colsample_bytree': 0.8,
                'gamma': 1,
                'min_child_weight': 3,
                'seed': seed,
                'nthread': -1
            }
            xgb_model = xgb.train(xgb_params, dtrain, num_boost_round=400)
            y_prob = xgb_model.predict(dtest)
            y_pred = (y_prob > 0.5).astype(int)

            results.append(evaluate_model(
                model_name='XGBoost',
                threshold_label=thr_label,
                fold_id=fold['Fold'],
                seed=seed,
                y_test=y_test,
                y_prob=y_prob,
                y_pred=y_pred,
                train_start=fold['train_start'].date(),
                train_end=fold['train_end'].date(),
                test_start=fold['test_start'].date(),
                test_end=fold['test_end'].date()
            ))

            if SHAP_ENABLED and thr == SHAP_TARGET_THRESHOLD:
                bg_n = min(SHAP_MAX_BACKGROUND, len(X_train_res))
                sample_n = min(SHAP_MAX_SAMPLE, len(X_test))
                if bg_n >= 10 and sample_n >= 10:
                    X_shap_sample = X_test.sample(sample_n, random_state=seed)
                    try:
                        expl_xgb = shap.TreeExplainer(xgb_model)
                        shap_x = expl_xgb.shap_values(X_shap_sample)
                        if isinstance(shap_x, list):
                            shap_x = shap_x[1]
                        shap_importances['XGBoost'].append(np.abs(shap_x).mean(axis=0))
                    except Exception as e:
                        print(f'SHAP failed for XGBoost, fold {fold["Fold"]}, seed {seed}: {e}')

# ============================================================
# SAVE RESULTS
# ============================================================

if not results:
    raise ValueError('No model results were generated.')

df_results = pd.DataFrame(results)
summary_mean, summary_std, summary_formatted = summarize_results(df_results)

print('\nMean results:')
print(summary_mean)
print('\nStd results:')
print(summary_std)
print('\nFormatted summary:')
print(summary_formatted)

output_prefix = BASE_PATH / 'RESULTS_HOTSPOT_RANKING_ROLLING_75_SELECTED'

df_results.to_csv(f'{output_prefix}_detailed.csv', index=False)
summary_mean.to_csv(f'{output_prefix}_summary_mean.csv', index=False)
summary_std.to_csv(f'{output_prefix}_summary_std.csv', index=False)
summary_formatted.to_csv(f'{output_prefix}_summary_formatted.csv', index=False)
df_prevalence.to_csv(f'{output_prefix}_target_prevalence.csv', index=False)

# ============================================================
# SHAP AGGREGATION AND HEATMAP
# ============================================================

if SHAP_ENABLED:
    shap_frames = []
    for model_name, values_list in shap_importances.items():
        if values_list:
            arr = np.vstack(values_list)
            df_shap = pd.DataFrame({
                'Feature': X_all.columns,
                'Model': model_name,
                'MeanAbsSHAP': arr.mean(axis=0),
                'StdAbsSHAP': arr.std(axis=0),
                'Threshold': int(SHAP_TARGET_THRESHOLD * 100)
            })
            shap_frames.append(df_shap)

    if shap_frames:
        df_shap_all = pd.concat(shap_frames, ignore_index=True)
        df_shap_all.to_csv(f'{output_prefix}_shap_summary.csv', index=False)

        df_heat = df_shap_all.pivot(index='Feature', columns='Model', values='MeanAbsSHAP')
        plt.figure(figsize=(12, max(8, len(df_heat) * 0.35)))
        sns.heatmap(df_heat, cmap='Reds', annot=True, fmt='.3f')
        plt.title(f'SHAP Feature Importance — Rolling Horizon — Hotspot {int(SHAP_TARGET_THRESHOLD * 100)}%')
        plt.xlabel('Models')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.savefig(f'{output_prefix}_shap_heatmap_{int(SHAP_TARGET_THRESHOLD * 100)}.png', dpi=300)
        plt.close()

print(f"\nDone. Files saved with prefix: {output_prefix}")
