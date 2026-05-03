#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KDE Hotspot Baseline — Rolling Horizon Evaluation (CORRIGIDO)
- Hotspot target based on ranking by time window
- Thresholds: 50%, 75%, 90%, 95%
- Rolling horizon: 30-day train / 7-day test / 7-day step
- Uses RESULTADO_CORRIGIDO.csv and HEXAGONOS-CPC-400.shp
- For each analytical id X_Y, links the centroid of hexagon X from the shapefile
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.neighbors import KernelDensity

BASE_PATH = Path('/Users/')
INPUT_FILE = BASE_PATH / 'RESULTADO_CORRIGIDO.csv'
SHAPEFILE = BASE_PATH / 'HEXAGONOS-CPC-400.shp'
CENTROIDS_FILE = BASE_PATH / 'GRID_CENTROIDS_FROM_HEX_ONLY.csv'

TRAIN_DAYS = 30
TEST_DAYS = 7
STEP_DAYS = 7
HOTSPOT_THRESHOLDS = [0.75]
#[0.50, 0.75, 0.90, 0.95]
KDE_BANDWIDTH = 400.0
TIME_GROUP_COLS = ['Year', 'Month', 'Day', 'FourHourWindow']
CRIME_COL = 'PED_FURTO_ROUBO'
ID_CANDIDATES = ['id', 'ID', 'Id', 'grid_id', 'GRID_ID']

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


def safe_roc_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


def evaluate_model(model_name, threshold_label, fold_id, y_test, y_prob, y_pred,
                   train_start, train_end, test_start, test_end):
    return {
        'HotspotThreshold': threshold_label,
        'Fold': fold_id,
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

def define_hotspots_by_ranking(df, crime_col, group_cols, thresholds):
    df = df.copy()
    for thr in thresholds:
        df[f'target_{int(thr * 100)}'] = 0

    for _, idx in df.groupby(group_cols).groups.items():
        g = df.loc[idx].copy()
        total_crime = g[crime_col].sum()
        if pd.isna(total_crime) or total_crime <= 0:
            continue
        g = g.sort_values(by=crime_col, ascending=False)
        g['cum_crime'] = g[crime_col].cumsum()
        for thr in thresholds:
            cutoff = total_crime * thr
            thr_label = int(thr * 100)
            eligible = g[g['cum_crime'] >= cutoff]
            if eligible.empty:
                selected_idx = g.index
            else:
                cutoff_value = eligible.iloc[0][crime_col]
                selected_idx = g[g[crime_col] >= cutoff_value].index
            df.loc[selected_idx, f'target_{thr_label}'] = 1
    return df


def build_rolling_folds(df, date_col, train_days, test_days, step_days):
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
                'train_start': train_start, 'train_end': train_end,
                'test_start': test_start, 'test_end': test_end,
                'train_mask': train_mask, 'test_mask': test_mask
            })
            fold_id += 1
        current_train_start += pd.Timedelta(days=step_days)
    return folds


def summarize_results(df_results):
    metric_cols = ['AUC', 'Precision', 'Recall', 'F1']
    summary_mean = df_results.groupby(['HotspotThreshold', 'Model'])[metric_cols].mean().reset_index()
    summary_std = df_results.groupby(['HotspotThreshold', 'Model'])[metric_cols].std().reset_index()
    rows = []
    for _, row_mean in summary_mean.iterrows():
        row_std = summary_std[(summary_std['HotspotThreshold'] == row_mean['HotspotThreshold']) &
                              (summary_std['Model'] == row_mean['Model'])].iloc[0]
        rows.append({
            'HotspotThreshold': row_mean['HotspotThreshold'],
            'Model': row_mean['Model'],
            'AUC': f"{row_mean['AUC']:.3f} ± {row_std['AUC']:.3f}",
            'Precision': f"{row_mean['Precision']:.3f} ± {row_std['Precision']:.3f}",
            'Recall': f"{row_mean['Recall']:.3f} ± {row_std['Recall']:.3f}",
            'F1': f"{row_mean['F1']:.3f} ± {row_std['F1']:.3f}",
        })
    return summary_mean, summary_std, pd.DataFrame(rows)


#def extract_hex_part(value):
 #   """For an analytical id X_Y, return X. If no underscore exists, return the full value."""
  #  text = str(value)
   # return text.split('_')[0]


def load_centroids(shapefile_path):
    """
    Load centroids from HEXAGONOS-CPC-400.shp using the original hexagon id only.
    The analytical dataset may have ids like X_Y, but this function intentionally
    stores centroids keyed by the hexagon part X.
    """
    if not shapefile_path.exists():
        raise FileNotFoundError(f'Shapefile not found: {shapefile_path}')

    gdf = gpd.read_file(shapefile_path)
    id_col = next((c for c in ID_CANDIDATES if c in gdf.columns), None)
    if id_col is None:
        raise ValueError(f'No grid id column found in shapefile. Expected one of: {ID_CANDIDATES}. Available columns: {list(gdf.columns)}')
    if gdf.crs is None:
        raise ValueError('Shapefile has no CRS defined.')
    if gdf.crs.is_geographic:
        gdf = gdf.to_crs(gdf.estimate_utm_crs())

    cent = gdf.copy()
    cent['geometry'] = cent.geometry.centroid
    coords = pd.DataFrame({
        #'hex_id': cent[id_col].astype(str),
        'hex_id': cent[id_col].apply(normalize_hex_id),
        'x': cent.geometry.x,
        'y': cent.geometry.y
    }).drop_duplicates('hex_id')

    coords.to_csv(CENTROIDS_FILE, index=False)
    return coords


def fit_kde_for_fold(train_df, coords_df, bandwidth):
    """Fit KDE over hexagon centroids weighted by crime count in training window."""
    temp = train_df.copy()
    #temp['hex_id'] = temp['id'].astype(str).apply(extract_hex_part)
    temp['hex_id'] = temp['id'].apply(normalize_hex_id)
    agg = temp.groupby('hex_id', as_index=False)[CRIME_COL].sum()
    agg = agg[agg[CRIME_COL] > 0].copy()
    agg['hex_id'] = agg['hex_id'].astype(str)

    pts = coords_df.merge(agg, on='hex_id', how='inner')
    if pts.empty:
        return None

    repeated = np.repeat(
        pts[['x', 'y']].to_numpy(),
        pts[CRIME_COL].round().astype(int).clip(lower=1).to_numpy(),
        axis=0
    )
    if len(repeated) < 2:
        return None

    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
    kde.fit(repeated)
    return kde

#def extract_hex_part(x):
 #   return str(x).split('_')[0]

def normalize_hex_id(value):
    text = str(value).strip()
    if '_' in text:
        text = text.split('_')[0]
    if text.endswith('.0'):
        text = text[:-2]
    return text

print('\nLoading data...')
if not INPUT_FILE.exists():
    raise FileNotFoundError(f'Input file not found: {INPUT_FILE}')

data = pd.read_csv(INPUT_FILE)
data = data.rename(columns=COLUMN_MAPPING)
data = data.drop(columns=['Unnamed: 0', 'OUTROS'], errors='ignore')
required_cols = ['Year', 'Month', 'Day', 'FourHourWindow', CRIME_COL, 'id']
missing = [c for c in required_cols if c not in data.columns]
if missing:
    raise ValueError(f'Missing required columns: {missing}')

data['Date'] = pd.to_datetime(
    data[['Year', 'Month', 'Day']].astype(int).rename(columns={'Year': 'year', 'Month': 'month', 'Day': 'day'}),
    errors='coerce'
)
if data['Date'].isna().any():
    raise ValueError(f'Could not parse Date for {int(data["Date"].isna().sum())} rows.')

data['id'] = data['id'].astype(str)
print('Defining hotspot targets by ranking...')
data = define_hotspots_by_ranking(data, CRIME_COL, TIME_GROUP_COLS, HOTSPOT_THRESHOLDS)

coords_df = load_centroids(SHAPEFILE)
feature_data = data.copy()
folds = build_rolling_folds(feature_data, 'Date', TRAIN_DAYS, TEST_DAYS, STEP_DAYS)
if not folds:
    raise ValueError('No valid rolling folds were created.')

results = []
for thr in HOTSPOT_THRESHOLDS:
    thr_label = int(thr * 100)
    target_col = f'target_{thr_label}'
    print(f"\n{'='*80}\nHOTSPOT THRESHOLD = {thr_label}%\n{'='*80}")
    for fold in folds:
        print(f"Fold {fold['Fold']}: train {fold['train_start'].date()} to {fold['train_end'].date()} | test {fold['test_start'].date()} to {fold['test_end'].date()}")
        train_df = feature_data.loc[fold['train_mask']].copy()
        test_df = feature_data.loc[fold['test_mask']].copy()
        y_test = test_df[target_col].astype(int)
        if y_test.nunique() < 2:
            print('Skipped fold due to single-class test target.')
            continue

        kde_model = fit_kde_for_fold(train_df, coords_df, KDE_BANDWIDTH)

        score_df = test_df[['id']].copy()
        #score_df['hex_id'] = score_df['id'].astype(str).apply(extract_hex_part)
        #score_df['hex_id'] = score_df['id'].astype(str).apply(extract_hex_part)
        score_df['hex_id'] = score_df['id'].apply(normalize_hex_id)
        score_df = score_df.merge(coords_df, on='hex_id', how='left')

        y_prob = np.zeros(len(test_df), dtype=float)
        valid_mask = score_df[['x', 'y']].notna().all(axis=1)

        if kde_model is not None and valid_mask.any():
            valid_xy = score_df.loc[valid_mask, ['x', 'y']].to_numpy()
            valid_scores = np.exp(kde_model.score_samples(valid_xy))
            if np.ptp(valid_scores) > 0:
                valid_scores = (valid_scores - valid_scores.min()) / (valid_scores.max() - valid_scores.min())
            else:
                valid_scores = np.zeros_like(valid_scores)
            y_prob[valid_mask.to_numpy()] = valid_scores

        # Keep same classification rule used before; ranking-based thresholding can be added later.
        y_pred = define_predicted_hotspots_by_score(
            test_df=test_df,
            y_prob=y_prob,
            group_cols=TIME_GROUP_COLS,
            threshold=thr
            )
        results.append(evaluate_model(
            'KDE', thr_label, fold['Fold'], y_test, y_prob, y_pred,
            fold['train_start'].date(), fold['train_end'].date(), fold['test_start'].date(), fold['test_end'].date()
        ))

if not results:
    raise ValueError('No KDE results were generated.')

df_results = pd.DataFrame(results)
summary_mean, summary_std, summary_formatted = summarize_results(df_results)

output_prefix = BASE_PATH / 'RESULTS_KDE_HOTSPOT_RANKING_ROLLING'
df_results.to_csv(f'{output_prefix}_detailed.csv', index=False)
summary_mean.to_csv(f'{output_prefix}_summary_mean.csv', index=False)
summary_std.to_csv(f'{output_prefix}_summary_std.csv', index=False)
summary_formatted.to_csv(f'{output_prefix}_summary_formatted.csv', index=False)

print('\nSaved KDE rolling-horizon results.')
