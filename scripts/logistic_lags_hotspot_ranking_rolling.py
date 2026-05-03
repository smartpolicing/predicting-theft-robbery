#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Logistic Regression with Lags — Rolling Horizon Evaluation
- Hotspot target based on ranking by time window
- Thresholds: 50%, 75%, 90%, 95%
- Rolling horizon: 30-day train / 7-day test / 7-day step
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from imblearn.under_sampling import RandomUnderSampler

BASE_PATH = Path('/Users/')
INPUT_FILE = BASE_PATH / 'RESULTADO_CORRIGIDO.csv'
TRAIN_DAYS = 30
TEST_DAYS = 7
STEP_DAYS = 7
HOTSPOT_THRESHOLDS = [0.75]
#[0.50, 0.75, 0.90, 0.95]
SEEDS = [42, 7, 123, 2024, 33, 99, 555, 8080, 2718, 31415]
TIME_GROUP_COLS = ['Year', 'Month', 'Day', 'FourHourWindow']
CRIME_COL = 'PED_FURTO_ROUBO'

COLUMN_MAPPING = {
    'Ano': 'Year', 'Mes': 'Month', 'Dia': 'Day', '4Horas': 'FourHourWindow',
    'Dia_Semana': 'DayOfWeek', 'Final_de_Semana': 'Weekend', 'Estacao': 'Season',
    'Temperatura': 'Temperature', 'Nebulosidade': 'Cloudiness',
    'Soma_Total_Vizinhos': 'Total_Neighbor_Events', 'comercio': 'commerce',
    'arte': 'art', 'parque': 'park', 'banco': 'bank', 'bar': 'bar',
    'restaurante': 'restaurant', 'parada_onibus': 'bus_stop',
    'estacionamento': 'parking', 'igreja': 'church', 'policia': 'police',
    'educacao': 'education', 'esporte': 'sports', 'saude': 'health',
    'centro_comunitario': 'community_center', 'posto_de_gasolina': 'gas_station',
    'governo': 'government', 'hotel': 'hotel', 'industria': 'industry',
    'loterica': 'lottery_shop', 'ponto_taxi': 'taxi_stand',
    'banheiro_publico': 'public_restroom', 'eventos_2dias': 'events_2days',
    'eventos_7dias': 'events_7days', 'eventos_30dias': 'events_30days'
}

LOGISTIC_LAGS_FEATURES = [
    'Year',
    'Month',
    'Day',
    'FourHourWindow',
    'DayOfWeek',
    'Weekend',
    'Season',
    'events_2days',
    'events_7days',
    'events_30days',
    'Total_Neighbor_Events'
]

MINMAX_COLS = ['Year', 'Month', 'Day', 'FourHourWindow', 'DayOfWeek', 'Weekend', 'Season', 'Temperature', 'Cloudiness']
#'events_2days', 'events_7days', 'events_30days', 'Total_Neighbor_Events',
Z_COLS = [
    'events_2days', 'events_7days', 'events_30days', 'Total_Neighbor_Events',
    'commerce', 'art', 'park', 'bank', 'bar', 'restaurant', 'bus_stop', 'parking',
    'church', 'police', 'education', 'sports', 'health', 'community_center',
    'gas_station', 'government', 'hotel', 'industry', 'lottery_shop',
    'taxi_stand', 'public_restroom'
]
LABEL_COLS = ['id']


def safe_roc_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)

def define_predicted_hotspots_by_score(test_df, y_prob, group_cols, threshold):
    temp = test_df[group_cols].copy()
    temp["risk_score"] = y_prob
    temp["original_index"] = test_df.index

    y_pred = pd.Series(0, index=test_df.index, dtype=int)

    for _, group in temp.groupby(group_cols):
        group = group.sort_values("risk_score", ascending=False).copy()
        total_risk = group["risk_score"].sum()

        if pd.isna(total_risk) or total_risk <= 0:
            continue

        group["cum_risk"] = group["risk_score"].cumsum()
        cutoff = total_risk * threshold
        eligible = group[group["cum_risk"] >= cutoff]

        if eligible.empty:
            selected_idx = group["original_index"]
        else:
            cutoff_score = eligible.iloc[0]["risk_score"]
            selected_idx = group[group["risk_score"] >= cutoff_score]["original_index"]

        y_pred.loc[selected_idx] = 1

    return y_pred.loc[test_df.index].to_numpy()


def evaluate_model(model_name, threshold_label, fold_id, seed, y_test, y_prob, y_pred,
                   train_start, train_end, test_start, test_end):
    return {
        'HotspotThreshold': threshold_label, 'Fold': fold_id, 'Seed': seed, 'Model': model_name,
        'TrainStart': train_start, 'TrainEnd': train_end, 'TestStart': test_start, 'TestEnd': test_end,
        'TestSize': int(len(y_test)), 'PositiveRate_Test': float(np.mean(y_test)),
        'AUC': safe_roc_auc(y_test, y_prob),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1': f1_score(y_test, y_pred, zero_division=0)
    }


def define_hotspots_by_ranking(df, crime_col, group_cols, thresholds):
    df = df.copy()
    for thr in thresholds:
        df[f'target_{int(thr * 100)}'] = 0
    for _, idx in df.groupby(group_cols).groups.items():
        g = df.loc[idx].copy()
        total = g[crime_col].sum()
        if pd.isna(total) or total <= 0:
            continue
        g = g.sort_values(by=crime_col, ascending=False)
        g['cum_crime'] = g[crime_col].cumsum()
        for thr in thresholds:
            cutoff = total * thr
            thr_label = int(thr * 100)
            eligible = g[g['cum_crime'] >= cutoff]
            if eligible.empty:
                selected = g.index
            else:
                cutoff_value = eligible.iloc[0][crime_col]
                selected = g[g[crime_col] >= cutoff_value].index
            df.loc[selected, f'target_{thr_label}'] = 1
    return df


def build_rolling_folds(df, date_col, train_days, test_days, step_days):
    min_date = df[date_col].min(); max_date = df[date_col].max()
    folds = []; fold_id = 1; current_train_start = min_date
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
            folds.append({'Fold': fold_id, 'train_start': train_start, 'train_end': train_end,
                          'test_start': test_start, 'test_end': test_end,
                          'train_mask': train_mask, 'test_mask': test_mask})
            fold_id += 1
        current_train_start += pd.Timedelta(days=step_days)
    return folds


def transform_train_test(X_train, X_test):
    Xtr = X_train.copy(); Xte = X_test.copy()
    valid_minmax = [c for c in MINMAX_COLS if c in Xtr.columns]
    valid_z = [c for c in Z_COLS if c in Xtr.columns]
    valid_label = [c for c in LABEL_COLS if c in Xtr.columns]
    if valid_minmax:
        mm = MinMaxScaler()
        Xtr[valid_minmax] = mm.fit_transform(Xtr[valid_minmax])
        Xte[valid_minmax] = mm.transform(Xte[valid_minmax])
    if valid_z:
        ss = StandardScaler()
        Xtr[valid_z] = ss.fit_transform(Xtr[valid_z])
        Xte[valid_z] = ss.transform(Xte[valid_z])
    for col in valid_label:
        le = LabelEncoder()
        combo = pd.concat([Xtr[col].astype(str), Xte[col].astype(str)], axis=0)
        le.fit(combo)
        Xtr[col] = le.transform(Xtr[col].astype(str))
        Xte[col] = le.transform(Xte[col].astype(str))
    return Xtr, Xte


def summarize_results(df_results):
    metric_cols = ['AUC', 'Precision', 'Recall', 'F1']
    summary_mean = df_results.groupby(['HotspotThreshold', 'Model'])[metric_cols].mean().reset_index()
    summary_std = df_results.groupby(['HotspotThreshold', 'Model'])[metric_cols].std().reset_index()
    rows = []
    for _, row_mean in summary_mean.iterrows():
        row_std = summary_std[(summary_std['HotspotThreshold'] == row_mean['HotspotThreshold']) &
                              (summary_std['Model'] == row_mean['Model'])].iloc[0]
        rows.append({
            'HotspotThreshold': row_mean['HotspotThreshold'], 'Model': row_mean['Model'],
            'AUC': f"{row_mean['AUC']:.3f} ± {row_std['AUC']:.3f}",
            'Precision': f"{row_mean['Precision']:.3f} ± {row_std['Precision']:.3f}",
            'Recall': f"{row_mean['Recall']:.3f} ± {row_std['Recall']:.3f}",
            'F1': f"{row_mean['F1']:.3f} ± {row_std['F1']:.3f}",
        })
    return summary_mean, summary_std, pd.DataFrame(rows)


print('\nLoading data...')
if not INPUT_FILE.exists():
    raise FileNotFoundError(f'Input file not found: {INPUT_FILE}')

data = pd.read_csv(INPUT_FILE).rename(columns=COLUMN_MAPPING)
data = data.drop(columns=['Unnamed: 0', 'OUTROS'], errors='ignore')
#'events_2days', 'events_7days', 'events_30days', , 'Total_Neighbor_Events'
required_cols = ['Year', 'Month', 'Day', 'FourHourWindow', CRIME_COL, 'id']
missing = [c for c in required_cols if c not in data.columns]
if missing:
    raise ValueError(f'Missing required columns: {missing}')

data['Date'] = pd.to_datetime(data[['Year', 'Month', 'Day']].astype(int).rename(columns={'Year': 'year', 'Month': 'month', 'Day': 'day'}), errors='coerce')
if data['Date'].isna().any():
    raise ValueError(f'Could not parse Date for {int(data["Date"].isna().sum())} rows.')

data['id'] = data['id'].astype(str)
print('Defining hotspot targets by ranking...')
data = define_hotspots_by_ranking(data, CRIME_COL, TIME_GROUP_COLS, HOTSPOT_THRESHOLDS)

target_cols = [f'target_{int(t * 100)}' for t in HOTSPOT_THRESHOLDS]
feature_data = data.drop(columns=[CRIME_COL], errors='ignore').copy()
#feature_cols = [c for c in feature_data.columns if c not in target_cols + ['Date', 'cum_crime']]
feature_cols = [c for c in LOGISTIC_LAGS_FEATURES if c in feature_data.columns]
folds = build_rolling_folds(feature_data, 'Date', TRAIN_DAYS, TEST_DAYS, STEP_DAYS)
if not folds:
    raise ValueError('No valid rolling folds were created.')

results = []
for thr in HOTSPOT_THRESHOLDS:
    thr_label = int(thr * 100)
    target_col = f'target_{thr_label}'
    print(f"\n{'='*80}\nHOTSPOT THRESHOLD = {thr_label}%\n{'='*80}")
    y_all = feature_data[target_col].astype(int)
    X_all = feature_data[feature_cols].copy()
    for fold in folds:
        print(f"Fold {fold['Fold']}: train {fold['train_start'].date()} to {fold['train_end'].date()} | test {fold['test_start'].date()} to {fold['test_end'].date()}")
        X_train_raw = X_all.loc[fold['train_mask']].copy(); X_test_raw = X_all.loc[fold['test_mask']].copy()
        y_train = y_all.loc[fold['train_mask']].copy(); y_test = y_all.loc[fold['test_mask']].copy()
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            print('Skipped fold due to single-class train or test target.')
            continue
        for seed in SEEDS:
            X_train, X_test = transform_train_test(X_train_raw, X_test_raw)
            rus = RandomUnderSampler(sampling_strategy=1.0, random_state=seed + 1000)
            X_train_res, y_train_res = rus.fit_resample(X_train, y_train)
            model = LogisticRegression(max_iter=3000, solver='liblinear', random_state=seed)
            model.fit(X_train_res, y_train_res)
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = define_predicted_hotspots_by_score(
                test_df=feature_data.loc[fold['test_mask']].copy(),
                y_prob=y_prob,
                group_cols=TIME_GROUP_COLS,
                threshold=thr
                )   
            results.append(evaluate_model('LogisticLags', thr_label, fold['Fold'], seed, y_test, y_prob, y_pred,
                                          fold['train_start'].date(), fold['train_end'].date(),
                                          fold['test_start'].date(), fold['test_end'].date()))

if not results:
    raise ValueError('No logistic-lags results were generated.')

df_results = pd.DataFrame(results)
summary_mean, summary_std, summary_formatted = summarize_results(df_results)
output_prefix = BASE_PATH / 'RESULTS_LOGISTIC_LAGS_HOTSPOT_RANKING_ROLLING'
df_results.to_csv(f'{output_prefix}_detailed.csv', index=False)
summary_mean.to_csv(f'{output_prefix}_summary_mean.csv', index=False)
summary_std.to_csv(f'{output_prefix}_summary_std.csv', index=False)
summary_formatted.to_csv(f'{output_prefix}_summary_formatted.csv', index=False)
print('\nSaved logistic-lags rolling-horizon results.')
