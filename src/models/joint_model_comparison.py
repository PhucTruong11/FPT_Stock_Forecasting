"""Retrain Ridge, multi-seed LSTM and Prophet on shared causal FPT cohorts.

LSTM chooses epochs inside each training cutoff, then refits all training rows.
The outer 2022-25 years choose architecture; inspected 2026 is diagnostic only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import logging
import platform
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.contracts import BASE_DIR, file_sha256, utc_now
from src.features.build_features import build_dataset, TARGET_COLUMN, TARGET_DATE_COLUMN
from src.models.final_window_comparison import metric_table, training_rows
from src.models.forecast_path import return_features
from src.models.local_demo import FEATURES, LocalRidgeService, save_json
from src.models.prophet_comparison import prophet_frame, predict_returns, calibration, export_predictions
from src.models.recursive_bootstrap_evaluation import protected_hashes


def inner_split(part, fraction):
    """No stopping label may enter the pilot fit; all rows stay inside Train."""
    part = part.sort_values('Date').copy()
    if not 0 < fraction < .5 or len(part) < 100:
        raise ValueError('Insufficient rows or invalid inner validation fraction.')
    count = max(20, int(np.ceil(len(part)*fraction)))
    stopping = part.iloc[-count:].copy()
    cutoff = stopping.Date.min() - pd.Timedelta(days=1)
    pilot = part.loc[part.Date.le(cutoff) & part[TARGET_DATE_COLUMN].le(cutoff)].copy()
    if len(pilot) < 50 or pilot[TARGET_DATE_COLUMN].max() >= stopping.Date.min():
        raise ValueError('Inner chronological split leaked a label.')
    return pilot, stopping


def sequence_tensor(features, rows, lookback, scaler):
    positions = pd.DatetimeIndex(features.Date).get_indexer(pd.DatetimeIndex(rows.Date))
    if (positions < lookback-1).any():
        raise ValueError('Missing origin or insufficient causal sequence context.')
    values = scaler.transform(features[FEATURES].to_numpy(float))
    indices = positions[:, None] - np.arange(lookback-1, -1, -1)
    return values[indices].astype(np.float32)


def close_sequence(log_contexts, lookback):
    """Exact six returns for each of the last lookback origins; no synthetic OHLCV."""
    history = np.asarray(log_contexts, float)
    if history.ndim != 2 or history.shape[1] < lookback+20 or not np.isfinite(history).all():
        raise ValueError('LSTM needs lookback+20 finite closes.')
    windows = np.lib.stride_tricks.sliding_window_view(history, 21, axis=1)[:, -lookback:, :]
    return return_features(windows.reshape(-1, 21)).to_numpy().reshape(len(history), lookback, len(FEATURES))


def recursive_forecast(predictor, log_contexts, origin_dates, schedule, bias, policy):
    if policy not in {'raw', 'first_step', 'every_step'}:
        raise ValueError('Unknown bias policy.')
    history = np.asarray(log_contexts, float).copy()
    targets = np.asarray(schedule, dtype='datetime64[ns]')
    origins = pd.DatetimeIndex(origin_dates)
    bias = np.asarray(bias, float)
    if (history.ndim != 2 or targets.ndim != 2 or len(history) != len(targets)
            or len(origins) != len(history) or bias.shape != (len(history),)
            or not np.isfinite(history).all() or not np.isfinite(bias).all()):
        raise ValueError('Invalid recursive context.')
    if not (targets[:, 0] > origins.to_numpy()).all() or not (targets[:, 1:] > targets[:, :-1]).all():
        raise ValueError('Future observation dates must strictly increase.')
    anchor = history[:, -1].copy()
    out = []
    for step in range(targets.shape[1]):
        dates = origins if step == 0 else pd.DatetimeIndex(targets[:, step-1])
        prediction = np.asarray(predictor(history, dates), float)
        if prediction.shape != bias.shape or not np.isfinite(prediction).all():
            raise ValueError('Invalid predicted returns.')
        correction = bias if policy == 'every_step' or (policy == 'first_step' and step == 0) else 0.
        next_close = history[:, -1] + prediction + correction
        out.append(next_close - anchor)
        history = np.column_stack([history[:, 1:], next_close])
    return np.asarray(out).T


def ensemble_prediction(predictions):
    values = np.asarray(predictions, float)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid equal-seed predictions.')
    return values.mean(axis=0)


def select_lstm(metrics, config):
    rows = []
    for priority, spec in enumerate(config['lstm']['candidates']):
        part = metrics.loc[metrics.phase.eq('validation') & metrics.model.eq('LSTM/'+spec['id']) & metrics.horizon.eq(1)]
        if len(part) != len(config['validation_years']) or set(part.year) != set(config['validation_years']):
            raise ValueError('Each LSTM candidate must cover all validation years.')
        rows.append({'candidate': spec['id'], 'priority': priority, 'mean_year_rmse': float(part.rmse_log_return.mean()),
                     'worst_year_rmse': float(part.rmse_log_return.max())})
    table = pd.DataFrame(rows).sort_values(['mean_year_rmse', 'priority'], kind='stable')
    return str(table.iloc[0].candidate), table


def lstm_predict(member, features, rows):
    model, xs, ys, spec = member
    x = sequence_tensor(features, rows, spec['lookback'], xs)
    return ys.inverse_transform(model(x, training=False).numpy()).ravel().astype(float)


def lstm_predict_context(members, history):
    predictions = []
    for model, xs, ys, spec in members:
        raw = close_sequence(history, spec['lookback'])
        x = xs.transform(raw.reshape(-1, len(FEATURES))).reshape(raw.shape).astype(np.float32)
        predictions.append(ys.inverse_transform(model(x, training=False).numpy()).ravel())
    return ensemble_prediction(predictions)


def paired_loss_intervals(predictions, cfg):
    rows = []
    for (phase, horizon), group in predictions.groupby(['phase', 'horizon'], sort=False):
        for name in group.model.unique():
            if name.startswith(('Ridge', 'LSTM_seed')) or name in {'Zero-Return', 'TrainMean'}:
                continue
            control = 'Ridge+bias60' if name.endswith('+bias60') else 'Ridge'
            if horizon > 1:
                control = 'Ridge/' + name.rsplit('/', 1)[-1]
            chunks, point = [], []
            spec = cfg['paired_ci']; rng = np.random.default_rng(spec['seed'])
            for year, part in group.groupby('year', sort=True):
                a = part.loc[part.model.eq(name)].sort_values('origin_date')
                b = part.loc[part.model.eq(control)].sort_values('origin_date')
                if a.origin_date.to_list() != b.origin_date.to_list() or len(a) == 0:
                    raise ValueError('Loss comparison must pair identical dates.')
                np.testing.assert_allclose(a.actual_log_return, b.actual_log_return, rtol=0, atol=1e-12)
                delta = (a.predicted_log_return.to_numpy()-a.actual_log_return.to_numpy())**2 - (b.predicted_log_return.to_numpy()-b.actual_log_return.to_numpy())**2
                n = len(delta); block = spec['block_origins']
                starts = rng.integers(0, n, (spec['resamples'], (n+block-1)//block))
                indices = ((starts[:, :, None]+np.arange(block)) % n).reshape(spec['resamples'], -1)[:, :n]
                chunks.append(delta[indices].mean(axis=1)); point.append(float(delta.mean()))
            lo, hi = np.quantile(np.mean(chunks, axis=0), [.025, .975])
            rows.append({'phase': phase, 'horizon': int(horizon), 'model': name, 'control': control,
                         'mean_year_mse_delta': float(np.mean(point)), 'descriptive_ci95_low': float(lo),
                         'descriptive_ci95_high': float(hi), **spec,
                         'meaning': 'negative favors candidate; adaptive already-inspected history, not independent confirmation'})
    return pd.DataFrame(rows)


def plot_comparison(metrics, predictions, histories, study):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'Ridge': '#2b6d9d', 'LSTM': '#ba6e30', 'Prophet_returns6': '#278467', 'Zero-Return': '#777777'}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    for name, color in colors.items():
        part = metrics.loc[metrics.phase.eq('validation') & metrics.model.eq(name)].sort_values('year')
        axes[0, 0].plot(part.year, part.rmse_log_return, 'o-', color=color, label=name)
    axes[0, 0].set_title('Validation 2022-25 / all choices frozen before 2026'); axes[0, 0].set_xticks([2022, 2023, 2024, 2025]); axes[0, 0].legend(fontsize=8)
    names = ['Ridge', 'Ridge+bias60', 'LSTM', 'LSTM+bias60', 'Prophet_returns6', 'Prophet_returns6+bias60', 'Zero-Return']
    data = metrics.loc[metrics.phase.eq('diagnostic_2026') & metrics.horizon.eq(1)].set_index('model').loc[names]
    bars = axes[0, 1].barh(names, data.rmse_log_return, color=['#2b6d9d', '#5e9abe', '#ba6e30', '#dba272', '#278467', '#64af93', '#777777'])
    axes[0, 1].bar_label(bars, fmt='%.6f', padding=3, fontsize=8); axes[0, 1].margins(x=.28); axes[0, 1].set_title('2026 inspected diagnostic / h=1 / n=202')
    for name in ['Ridge+bias60', 'LSTM', 'Prophet_returns6']:
        p = predictions.loc[predictions.phase.eq('diagnostic_2026') & predictions.horizon.eq(1) & predictions.model.eq(name)].sort_values('target_date')
        axes[1, 0].plot(pd.to_datetime(p.target_date), p.predicted_close, lw=1, label=name)
    axes[1, 0].plot(pd.to_datetime(p.target_date), p.actual_close, color='#333333', lw=1.5, label='Actual Close')
    axes[1, 0].set_title('Daily predictions re-anchored at observed origin Close'); axes[1, 0].legend(fontsize=8); axes[1, 0].tick_params(axis='x', rotation=25)
    for name, color in colors.items():
        model = name+'/raw' if name != 'Zero-Return' else name
        p = metrics.loc[metrics.phase.eq('diagnostic_2026') & metrics.model.eq(model) & metrics.horizon.isin([5, 22])].sort_values('horizon')
        axes[1, 1].plot(p.horizon, p.rmse_log_return, 'o-', color=color, label=model)
    axes[1, 1].set_xticks([5, 22]); axes[1, 1].set_title('Recursive cumulative-return RMSE / same 121 origins'); axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    fig.suptitle('FPT / freshly fitted Ridge, 3-seed LSTM and Prophet\nSame source, labels, 3-year window and outer dates; LSTM epochs chosen inside Train; no serving promotion', fontsize=12)
    fig.savefig(study/'comparison.png', dpi=160); plt.close(fig)
    # Curves are INNER validation only. They do not show performance on 2026.
    examples = [x for x in histories if x['phase'] == 'diagnostic_2026']
    fig, axes = plt.subplots(1, len(examples), figsize=(13, 3.6), layout='constrained', squeeze=False)
    for ax, item in zip(axes[0], examples):
        ax.plot(item['history']['loss'], label='Inner train Huber'); ax.plot(item['history']['val_loss'], label='Inner validation Huber')
        ax.axvline(item['best_epoch']-1, ls='--', color='#777777'); ax.set_title(f'Seed {item["seed"]} / epoch {item["best_epoch"]}'); ax.set_xlabel('Epoch - 1'); ax.legend(fontsize=7)
    fig.suptitle('LSTM epoch selection inside training cutoff 2025-12-31 / no 2026 labels', fontsize=11)
    fig.savefig(study/'lstm_inner_learning_curves.png', dpi=160); plt.close(fig)


def run(config_path):
    config_path = Path(config_path); cfg = json.loads(config_path.read_text(encoding='utf-8'))
    if cfg['automatic_promotion'] is not False or cfg['selection_on_2026'] is not False:
        raise ValueError('No selection or promotion using inspected 2026.')
    import tensorflow as tf
    from prophet import Prophet
    from prophet.serialize import model_to_json, model_from_json
    tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism(); tf.get_logger().setLevel('ERROR')
    logging.getLogger('cmdstanpy').disabled = True; logging.getLogger('prophet').setLevel(logging.WARNING)
    source = BASE_DIR/cfg['evaluation_snapshot']; control_dir = BASE_DIR/cfg['control_study']
    acquisition = json.loads((source/'acquisition.json').read_text())
    if file_sha256(source/'data_snapshot.zip') != acquisition['zip_sha256']:
        raise ValueError('Source snapshot changed.')
    with zipfile.ZipFile(source/'data_snapshot.zip') as archive:
        data_bytes = archive.read('vci.csv')
    if hashlib.sha256(data_bytes).hexdigest() != acquisition['files']['vci.csv']:
        raise ValueError('Vietcap member changed.')
    raw = pd.read_csv(io.BytesIO(data_bytes), parse_dates=['Date'])
    features, labels, _, quality = build_dataset(raw)
    controls = pd.read_csv(control_dir/'predictions.csv.gz'); controls = controls.loc[controls.window.eq('3y')].copy()
    def template(phase, year, horizon=1, model='Ridge'):
        return controls.loc[controls.phase.eq(phase) & controls.year.eq(year) & controls.horizon.eq(horizon) & controls.model.eq(model)].sort_values('origin_date').reset_index(drop=True)
    def rows_for(t):
        part = labels.set_index(labels.Date.dt.strftime('%Y-%m-%d'), drop=False).loc[t.origin_date].reset_index(drop=True)
        if part[TARGET_DATE_COLUMN].dt.strftime('%Y-%m-%d').to_list() != t.target_date.to_list():
            raise ValueError('Target dates do not match.')
        np.testing.assert_allclose(part[TARGET_COLUMN], t.actual_log_return, rtol=0, atol=1e-12)
        np.testing.assert_allclose(part.Close, t.origin_close, rtol=0, atol=1e-8)
        return part
    for year in [*cfg['validation_years'], 2026]:
        rows_for(template('validation' if year < 2026 else 'diagnostic_2026', year))
    before = protected_hashes(BASE_DIR); serving_before = LocalRidgeService().predict()
    study = BASE_DIR/'reports/joint_model_comparison'/pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')
    artifacts = BASE_DIR/'models/research'/('joint_'+study.name); study.mkdir(parents=True); artifacts.mkdir(parents=True)
    code = ['src/models/joint_model_comparison.py', 'tests/test_joint_model_comparison.py', 'src/models/prophet_comparison.py',
            'src/models/final_window_comparison.py', 'src/models/recency_bias.py', 'src/models/forecast_path.py',
            'src/models/local_demo.py', 'src/features/build_features.py', 'src/data/contracts.py']
    protocol = {'registered_before_fpt_fit_utc': utc_now(), 'config': cfg, 'config_sha256': file_sha256(config_path),
                'python': platform.python_version(), 'packages': {p: importlib.metadata.version(p) for p in ['tensorflow', 'keras', 'prophet', 'cmdstanpy', 'numpy', 'pandas', 'scikit-learn']},
                'source_sha256': {p: file_sha256(BASE_DIR/p) for p in code}, 'protected_before': before,
                'vci_csv_sha256': acquisition['files']['vci.csv'], 'input_zip_sha256': acquisition['zip_sha256'],
                'controls_sha256': file_sha256(control_dir/'predictions.csv.gz'), 'data_quality': quality,
                'device': str(tf.config.list_physical_devices()), 'target': 'next eligible-session log return; origin information only',
                'input_difference': 'same six return definitions; LSTM consumes 20/30 consecutive feature vectors; Ridge and Prophet consume last vector',
                'evaluation_role': 'all years already inspected/adaptive research; 2026 not a fresh holdout',
                'multistep_dates': 'historical observation schedule only, not future prices', 'intervals_compared': False}
    save_json(study/'protocol.json', protocol)
    with zipfile.ZipFile(study/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in code:
            archive.write(BASE_DIR/p, p)
        archive.write(config_path, 'config.json')
    with zipfile.ZipFile(study/'input_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('vci.csv', data_bytes)
    registry, train_dates, stop_dates, histories, trials, frames = [], [], [], [], [], []
    def register(name, family, stage, part, cutoff, paths, extra):
        registry.append({'id': name, 'family': family, 'stage': stage, 'cutoff': cutoff, 'train_n': len(part),
                         'train_origin_start': str(part.Date.min().date()), 'train_origin_end': str(part.Date.max().date()),
                         'train_target_end': str(part[TARGET_DATE_COLUMN].max().date()),
                         'artifacts': {p.relative_to(BASE_DIR).as_posix(): file_sha256(p) for p in paths}, **extra})
        train_dates.append(part[['Date', TARGET_DATE_COLUMN]].assign(fit_id=name))
        save_json(study/'fit_registry.json', registry)
        save_json(study/'status.json', {'status': 'running', 'completed_fit_calls': len(registry), 'maximum_fit_calls': cfg['maximum_fit_calls'], 'last_fit': name})
    def start(name):
        print(f'FIT {len(registry)+1}/{cfg["maximum_fit_calls"]} {name}', flush=True)
        return time.perf_counter()
    def fit_tabular(family, cutoff, phase):
        part = training_rows(labels, cutoff, cfg['training_window_years']); name = f'{phase}_{cutoff}_{family}'; tick = start(name)
        if family == 'Ridge':
            model = make_pipeline(StandardScaler(), Ridge(alpha=cfg['ridge_alpha'])); model.fit(part[FEATURES], part[TARGET_COLUMN])
            path = artifacts/(name+'.pkl'); joblib.dump(model, path); restored = joblib.load(path)
            np.testing.assert_allclose(model.predict(part[FEATURES].tail()), restored.predict(part[FEATURES].tail()), rtol=0, atol=1e-12)
        else:
            spec = {k: v for k, v in cfg['prophet'].items() if k not in {'seed', 'regressor_prior_scale'}}
            model = Prophet(**spec)
            for column in FEATURES:
                model.add_regressor(column, prior_scale=cfg['prophet']['regressor_prior_scale'], standardize=True)
            model.fit(prophet_frame(part, with_target=True, regressors=True), seed=cfg['prophet']['seed'], algorithm='LBFGS')
            path = artifacts/(name+'.json'); path.write_text(model_to_json(model), encoding='utf-8'); restored = model_from_json(path.read_text(encoding='utf-8'))
            np.testing.assert_allclose(predict_returns(model, part.tail(), True), predict_returns(restored, part.tail(), True), rtol=0, atol=1e-12)
        register(name, family, 'full_train', part, cutoff, [path], {'phase': phase, 'seconds': time.perf_counter()-tick, 'reload_verified': True})
        return restored, part
    def build_lstm(spec, seed):
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
        model = tf.keras.Sequential([tf.keras.layers.Input((spec['lookback'], len(FEATURES))),
            tf.keras.layers.LSTM(spec['units'], kernel_regularizer=tf.keras.regularizers.l2(cfg['lstm']['kernel_l2'])),
            tf.keras.layers.Dropout(spec['dropout']), tf.keras.layers.Dense(cfg['lstm']['dense_units'], activation='relu'), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg['lstm']['learning_rate'], clipnorm=cfg['lstm']['clipnorm']), loss=cfg['lstm']['loss'])
        return model
    def dataset(x, y):
        options = tf.data.Options(); options.threading.private_threadpool_size = 2; options.experimental_deterministic = True
        return tf.data.Dataset.from_tensor_slices((x, np.asarray(y, np.float32))).batch(cfg['lstm']['batch_size']).with_options(options)
    def fit_lstm(spec, seed, cutoff, phase):
        part = training_rows(labels, cutoff, cfg['training_window_years']); pilot, stopping = inner_split(part, cfg['lstm']['inner_validation_fraction'])
        stem = f'{phase}_{cutoff}_LSTM_{spec["id"]}_s{seed}'; name = stem+'_pilot'; tick = start(name)
        xs = StandardScaler().fit(pilot[FEATURES].to_numpy(float)); ys = StandardScaler().fit(pilot[[TARGET_COLUMN]].to_numpy(float))
        train = dataset(sequence_tensor(features, pilot, spec['lookback'], xs), ys.transform(pilot[[TARGET_COLUMN]].to_numpy(float)).ravel())
        val = dataset(sequence_tensor(features, stopping, spec['lookback'], xs), ys.transform(stopping[[TARGET_COLUMN]].to_numpy(float)).ravel())
        model = build_lstm(spec, seed)
        history = model.fit(train, validation_data=val, epochs=cfg['lstm']['epochs_maximum'], shuffle=False, verbose=0,
                            callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=cfg['lstm']['early_stopping_patience'], restore_best_weights=True)])
        losses = {k: [float(v) for v in values] for k, values in history.history.items()}
        if not all(np.isfinite(values).all() for values in losses.values()):
            raise ValueError('Non-finite LSTM history.')
        best = int(np.argmin(losses['val_loss']))+1
        path = artifacts/(name+'.keras'); scales = artifacts/(name+'_scalers.pkl'); model.save(path); joblib.dump({'features': xs, 'target': ys}, scales)
        histories.append({'id': name, 'phase': phase, 'seed': seed, 'candidate': spec['id'], 'best_epoch': best, 'history': losses})
        stop_dates.append(stopping[['Date', TARGET_DATE_COLUMN]].assign(fit_id=name))
        register(name, 'LSTM', 'inner_pilot', pilot, cutoff, [path, scales], {'phase': phase, 'candidate': spec['id'], 'seed': seed,
                 'stopping_n': len(stopping), 'stopping_origin_start': str(stopping.Date.min().date()), 'best_epoch': best,
                 'epochs_ran': len(losses['loss']), 'seconds': time.perf_counter()-tick})
        save_json(study/'lstm_histories.json', histories)
        name = stem+'_refit'; tick = start(name)
        xs = StandardScaler().fit(part[FEATURES].to_numpy(float)); ys = StandardScaler().fit(part[[TARGET_COLUMN]].to_numpy(float))
        train = dataset(sequence_tensor(features, part, spec['lookback'], xs), ys.transform(part[[TARGET_COLUMN]].to_numpy(float)).ravel())
        model = build_lstm(spec, seed); model.fit(train, epochs=best, shuffle=False, verbose=0)
        path = artifacts/(name+'.keras'); scales = artifacts/(name+'_scalers.pkl'); model.save(path); joblib.dump({'features': xs, 'target': ys}, scales)
        restored = tf.keras.models.load_model(path, compile=False)
        probe = sequence_tensor(features, part.tail(5), spec['lookback'], xs)
        np.testing.assert_allclose(model(probe, training=False).numpy(), restored(probe, training=False).numpy(), rtol=0, atol=1e-7)
        register(name, 'LSTM', 'full_refit', part, cutoff, [path, scales], {'phase': phase, 'candidate': spec['id'], 'seed': seed,
                 'epochs': best, 'parameter_count': int(model.count_params()), 'seconds': time.perf_counter()-tick, 'reload_verified': True})
        return restored, xs, ys, spec
    save_json(study/'status.json', {'status': 'running', 'completed_fit_calls': 0})
    try:
        for year in cfg['validation_years']:
            cutoff = f'{year-1}-12-31'; t = template('validation', year); cohort = rows_for(t)
            for family in ['Ridge', 'Prophet_returns6']:
                model, part = fit_tabular(family, cutoff, 'validation')
                pred = model.predict(cohort[FEATURES]) if family == 'Ridge' else predict_returns(model, cohort, True)
                if family == 'Ridge':
                    np.testing.assert_allclose(pred, t.predicted_log_return, rtol=0, atol=1e-12)
                frames.append(export_predictions(t, family, pred, len(part)))
            for spec in cfg['lstm']['candidates']:
                seeds = []
                for seed in cfg['lstm']['seeds']:
                    member = fit_lstm(spec, seed, cutoff, 'validation')
                    pred = lstm_predict(member, features, cohort); seeds.append(pred)
                    trials.append(export_predictions(t, f'LSTM/{spec["id"]}/s{seed}', pred))
                trials.append(export_predictions(t, 'LSTM/'+spec['id'], ensemble_prediction(seeds)))
            pd.concat(trials, ignore_index=True).to_csv(study/'validation_predictions.csv.gz', index=False)
        trial_predictions = pd.concat(trials, ignore_index=True); trial_metrics = metric_table(trial_predictions)
        selected, selection_table = select_lstm(trial_metrics, cfg)
        save_json(study/'selection.json', {'selected_lstm': selected, 'frozen_before_2026_prediction_utc': utc_now(), 'rule': cfg['lstm']['selection'], 'automatic_promotion': False})
        selection_table.to_csv(study/'validation_selection.csv', index=False); trial_metrics.to_csv(study/'validation_trials.csv', index=False)
        selected_spec = next(x for x in cfg['lstm']['candidates'] if x['id'] == selected)
        for seed in [None, *cfg['lstm']['seeds']]:
            name = 'LSTM/'+selected + ('' if seed is None else '/s'+str(seed)); out = trial_predictions.loc[trial_predictions.model.eq(name)].copy()
            out['model'] = 'LSTM' if seed is None else 'LSTM_seed'+str(seed); frames.append(out)
        frames.append(controls.loc[controls.horizon.eq(1) & controls.model.isin(['Zero-Return', 'TrainMean'])].copy())
        t = template('diagnostic_2026', 2026); cohort = rows_for(t); predictors, calibrated = {}, {}
        for family in ['Ridge', 'Prophet_returns6']:
            model, _ = fit_tabular(family, cfg['diagnostic_cutoff'], 'diagnostic_2026'); predictors[family] = model
        members = [fit_lstm(selected_spec, seed, cfg['diagnostic_cutoff'], 'diagnostic_2026') for seed in cfg['lstm']['seeds']]
        seed_predictions = [lstm_predict(member, features, cohort) for member in members]
        for seed, pred in zip(cfg['lstm']['seeds'], seed_predictions):
            frames.append(export_predictions(t, 'LSTM_seed'+str(seed), pred))
        prediction_map = {'Ridge': predictors['Ridge'].predict(cohort[FEATURES]), 'LSTM': ensemble_prediction(seed_predictions),
                          'Prophet_returns6': predict_returns(predictors['Prophet_returns6'], cohort, True)}
        np.testing.assert_allclose(prediction_map['Ridge'], t.predicted_log_return, rtol=0, atol=1e-12)
        for family, pred in prediction_map.items():
            corrected = calibration(cohort, pred, cfg); calibrated[family] = corrected
            frames.extend([export_predictions(t, family, pred), export_predictions(t, family+'+bias60', corrected.prediction)])
            corrected.to_csv(study/(family+'_causal_calibration.csv.gz'), index=False)
        np.testing.assert_allclose(calibrated['Ridge'].prediction, template('diagnostic_2026', 2026, model='Ridge+bias60').predicted_log_return, rtol=0, atol=1e-12)
        prior = pd.read_csv(BASE_DIR/cfg['prior_prophet_study']/'predictions.csv.gz')
        prior = prior.loc[prior.phase.eq('diagnostic_2026') & prior.horizon.eq(1) & prior.model.eq('Prophet_returns6')].sort_values('origin_date')
        np.testing.assert_allclose(prediction_map['Prophet_returns6'], prior.predicted_log_return, rtol=0, atol=1e-10)
        eligible = raw.loc[raw.Volume.gt(0)].sort_values('Date').reset_index(drop=True)
        mt = template('diagnostic_2026', 2026, 5); origins = pd.DatetimeIndex(pd.to_datetime(mt.origin_date))
        positions = pd.DatetimeIndex(eligible.Date).get_indexer(origins); context_n = max(x['lookback'] for x in cfg['lstm']['candidates'])+20
        if (positions < context_n-1).any():
            raise ValueError('Insufficient initial LSTM context.')
        context = np.array([np.log(eligible.Close.iloc[i-context_n+1:i+1].to_numpy()) for i in positions])
        schedule = np.array([eligible.Date.iloc[i+1:i+max(cfg['multistep_horizons'])+1].to_numpy() for i in positions])
        for family in ['Ridge', 'LSTM', 'Prophet_returns6']:
            def recursive_predict(history, dates, family=family):
                if family == 'LSTM':
                    return lstm_predict_context(members, history)
                rows = return_features(history); rows['Date'] = dates.to_numpy()
                return predictors['Ridge'].predict(rows[FEATURES]) if family == 'Ridge' else predict_returns(predictors['Prophet_returns6'], rows, True)
            bias = calibrated[family].set_index('Date').loc[origins, 'bias_offset'].to_numpy(float)
            for policy in cfg['bias_policies']:
                point = recursive_forecast(recursive_predict, context, origins, schedule, bias, policy)
                for horizon in cfg['multistep_horizons']:
                    ht = template('diagnostic_2026', 2026, horizon)
                    np.testing.assert_array_equal(pd.to_datetime(ht.target_date).to_numpy(), schedule[:, horizon-1])
                    if family == 'Ridge' and policy in {'raw', 'first_step'}:
                        old = template('diagnostic_2026', 2026, horizon, 'Ridge' if policy == 'raw' else 'Ridge+bias60')
                        np.testing.assert_allclose(point[:, horizon-1], old.predicted_log_return, rtol=0, atol=1e-11)
                    frames.append(export_predictions(ht, family+'/'+policy, point[:, horizon-1]))
        frames.append(controls.loc[controls.horizon.isin(cfg['multistep_horizons']) & controls.model.isin(['Zero-Return', 'TrainMean'])].copy())
        asof = []
        for family in ['Ridge', 'Prophet_returns6']:
            model, _ = fit_tabular(family, cfg['asof_cutoff'], 'asof_research_only')
            pred = float(model.predict(features[FEATURES].tail(1))[0]) if family == 'Ridge' else float(predict_returns(model, features.tail(1), True)[0])
            if family == 'Ridge':
                np.testing.assert_allclose(pred, LocalRidgeService().loaded.predict(features[FEATURES].tail(1))[0], rtol=0, atol=1e-12)
            asof.append({'model': family, 'predicted_log_return_raw': pred, 'predicted_close_raw': float(features.Close.iloc[-1]*np.exp(pred))})
        asof_members = [fit_lstm(selected_spec, seed, cfg['asof_cutoff'], 'asof_research_only') for seed in cfg['lstm']['seeds']]
        p = float(ensemble_prediction([lstm_predict(member, features, features.tail(1)) for member in asof_members])[0])
        asof.append({'model': 'LSTM', 'predicted_log_return_raw': p, 'predicted_close_raw': float(features.Close.iloc[-1]*np.exp(p))})
        if len(registry) != cfg['maximum_fit_calls']:
            raise ValueError('Unexpected fit count.')
        predictions = pd.concat(frames, ignore_index=True); predictions['lower_log_return'] = np.nan; predictions['upper_log_return'] = np.nan
        if predictions.duplicated(['phase', 'year', 'horizon', 'model', 'origin_date', 'target_date']).any():
            raise ValueError('Duplicate scored prediction.')
        metrics = metric_table(predictions); predictions.to_csv(study/'predictions.csv.gz', index=False); metrics.to_csv(study/'metrics.csv', index=False)
        paired_loss_intervals(predictions, cfg).to_csv(study/'paired_loss_ci.csv', index=False)
        pd.concat(train_dates, ignore_index=True).to_csv(study/'training_dates.csv.gz', index=False); pd.concat(stop_dates, ignore_index=True).to_csv(study/'inner_stopping_dates.csv.gz', index=False)
        save_json(study/'asof_estimates.json', {'origin_date': str(features.Date.max().date()), 'estimates': asof, 'ridge_serving': serving_before,
                  'role': 'historical as-of estimates made after outcomes may be known; no accuracy or forward claim; no in-sample bias applied'})
        plot_comparison(metrics, predictions, histories, study)
        with zipfile.ZipFile(study/'weights_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for fit in registry:
                for path in fit['artifacts']:
                    archive.write(BASE_DIR/path, path)
        after = protected_hashes(BASE_DIR); prefixes = [study.relative_to(BASE_DIR).as_posix()+'/', artifacts.relative_to(BASE_DIR).as_posix()+'/']
        existing = {k: v for k, v in after.items() if not any(k.startswith(prefix) for prefix in prefixes)}
        if before != existing:
            raise ValueError('Existing data/models/evidence changed.')
        serving_after = LocalRidgeService().predict()
        for key in ['as_of', 'model_version', 'predicted_log_return', 'predicted_close_adjusted', 'bias_offset']:
            if serving_after[key] != serving_before[key]:
                raise ValueError('Serving behavior changed.')
        counts = {name: sum(x['family'] == name for x in registry) for name in ['Ridge', 'Prophet_returns6']}
        counts.update({f'LSTM_{stage}': sum(x['stage'] == stage for x in registry) for stage in ['inner_pilot', 'full_refit']})
        if counts != cfg['expected_fit_calls']:
            raise ValueError('Family/stage fit accounting mismatch.')
        save_json(study/'manifest.json', {'completed_utc': utc_now(), 'selected_lstm': selected, 'fit_calls': counts, 'fits': registry,
                  'ensemble_seeds': cfg['lstm']['seeds'], 'automatic_promotion': False})
        save_json(study/'verification.json', {'completed_fit_calls': len(registry), 'existing_protected_files_unchanged': True,
                  'serving_predictions_unchanged': True, 'label_cohorts_aligned': True, 'new_Ridge_matches_old_h1_h5_h22': True,
                  'new_Prophet_matches_previous_run': True, 'lstm_epochs_do_not_use_outer_year_labels': True,
                  'full_refit_models_reload_verified': True, 'selection_frozen_before_2026': True})
        save_json(study/'status.json', {'status': 'completed', 'completed_fit_calls': len(registry)})
        print('COMPLETED '+str(study), flush=True)
        print(metrics.loc[metrics.phase.eq('diagnostic_2026') & metrics.horizon.eq(1), ['model', 'rmse_log_return', 'mae_price_vnd', 'hit_rate_pct', 'balanced_accuracy_pct']].to_string(index=False), flush=True)
        return study
    except Exception as exc:
        save_json(study/'status.json', {'status': 'failed', 'completed_fit_calls': len(registry), 'error': repr(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE_DIR/'configs/joint_model_comparison_v1.json')
    run(parser.parse_args().config)
