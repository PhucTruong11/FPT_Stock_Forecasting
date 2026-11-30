"""Compare Prophet next-session returns with frozen Ridge controls; no promotion.

Prophet's ds is the origin date, y is the NEXT eligible-session log return.
Regressors are known after the origin close. No future OHLCV is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import logging
import platform
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.contracts import BASE_DIR, file_sha256, utc_now
from src.features.build_features import build_dataset, TARGET_COLUMN, TARGET_DATE_COLUMN
from src.models.final_window_comparison import metric_table, training_rows
from src.models.forecast_path import return_features
from src.models.local_demo import FEATURES, LocalRidgeService, records, save_json
from src.models.recency_bias import causal_calibration
from src.models.recursive_bootstrap_evaluation import protected_hashes


def prophet_frame(rows, *, with_target=False, regressors=False):
    """Only explicit origin information is allowed into the estimator."""
    frame = pd.DataFrame({'ds': pd.to_datetime(rows.Date).to_numpy()})
    if regressors:
        for column in FEATURES:
            frame[column] = rows[column].to_numpy(float)
    if with_target:
        frame['y'] = rows[TARGET_COLUMN].to_numpy(float)
    return frame


def choose_candidates(metrics, config):
    selected, summaries = {}, []
    for variant in config['variants']:
        scores = []
        for priority, candidate in enumerate(config['grid']):
            name = variant + '/' + candidate['id']
            part = metrics.loc[metrics.phase.eq('validation') & metrics.model.eq(name) & metrics.horizon.eq(1)]
            if len(part) != len(config['validation_years']) or set(part.year) != set(config['validation_years']):
                raise ValueError('Every candidate must cover every registered validation year exactly once.')
            scores.append({'variant': variant, 'candidate': candidate['id'], 'priority': priority,
                           'mean_year_rmse': float(part.rmse_log_return.mean()),
                           'worst_year_rmse': float(part.rmse_log_return.max())})
        ranked = pd.DataFrame(scores).sort_values(['mean_year_rmse', 'priority'], kind='stable')
        selected[variant] = str(ranked.iloc[0].candidate)
        summaries.extend(ranked.to_dict('records'))
    return selected, pd.DataFrame(summaries)


def predict_returns(model, rows, regressors):
    frame = prophet_frame(rows, regressors=regressors)
    # Prophet sorts ds internally. Restore input order explicitly.
    out = model.predict(frame).set_index('ds')['yhat']
    values = out.reindex(pd.DatetimeIndex(frame.ds)).to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite Prophet prediction.')
    return values


def recursive_points(predictor, log_contexts, origin_dates, target_dates, bias, policy):
    """Batch independent origins; only initial closes and future DATES are inputs.

    predictor(origin rows) -> next-session returns. Subsequent features come
    entirely from each origin's synthetic context, never observed future prices.
    """
    if policy not in {'raw', 'first_step', 'every_step'}:
        raise ValueError('Unknown bias policy.')
    history = np.asarray(log_contexts, float).copy()
    schedule = np.asarray(target_dates, dtype='datetime64[ns]')
    dates = pd.DatetimeIndex(origin_dates)
    offsets = np.asarray(bias, float)
    if history.ndim != 2 or history.shape[1] < 21 or schedule.ndim != 2 or len(history) != len(schedule):
        raise ValueError('Need 21 initial closes and a schedule per origin.')
    if len(dates) != len(history) or offsets.shape != (len(history),) or not np.isfinite(history).all():
        raise ValueError('Invalid origin context.')
    if not np.isfinite(offsets).all() or not (schedule[:, 0] > dates.to_numpy()).all():
        raise ValueError('Dates must follow origin and bias must be finite.')
    if schedule.shape[1] > 1 and not (schedule[:, 1:] > schedule[:, :-1]).all():
        raise ValueError('Target dates must increase.')
    initial = history[:, -1].copy()
    predictions = []
    for step in range(schedule.shape[1]):
        rows = return_features(history)
        rows['Date'] = dates.to_numpy() if step == 0 else schedule[:, step - 1]
        predicted = np.asarray(predictor(rows), float)
        if predicted.shape != offsets.shape or not np.isfinite(predicted).all():
            raise ValueError('Invalid recursive returns.')
        correction = offsets if policy == 'every_step' or (policy == 'first_step' and step == 0) else 0.
        next_close = history[:, -1] + predicted + correction
        predictions.append(next_close - initial)
        history = np.column_stack([history[:, 1:], next_close])
    return np.asarray(predictions).T


def calibration(rows, predictions, config):
    f = rows[['Date', TARGET_DATE_COLUMN]].reset_index(drop=True).copy()
    f['Reference_Return'] = rows[TARGET_COLUMN].to_numpy(float)
    f['raw_prediction'] = predictions
    return causal_calibration(f, config['bias'], config['interval'])


def export_predictions(template, model, predictions, train_n=None):
    result = template.copy()
    result['model'] = model
    result['predicted_log_return'] = np.asarray(predictions, float)
    result['predicted_close'] = result.origin_close * np.exp(result.predicted_log_return)
    # Intervals are deliberately not compared: this study tests point forecasts.
    result['lower_log_return'] = np.nan
    result['upper_log_return'] = np.nan
    if train_n is not None:
        result['train_n'] = train_n
    return result


def paired_intervals(predictions, config):
    """Descriptive block CIs, not significance claims after repeated inspection."""
    output = []
    cfg = config['paired_ci']
    for phase in ['validation', 'diagnostic_2026']:
        for horizon in sorted(predictions.loc[predictions.phase.eq(phase), 'horizon'].unique()):
            group = predictions.loc[predictions.phase.eq(phase) & predictions.horizon.eq(horizon)]
            for name in group.model.unique():
                if not name.startswith('Prophet'):
                    continue
                control = 'Ridge+bias60' if name.endswith('+bias60') else 'Ridge'
                if horizon > 1 and '/' in name:
                    control = 'Ridge/' + name.rsplit('/', 1)[-1]
                chunks, means = [], []
                rng = np.random.default_rng(config['seed'])
                for year, part in group.groupby('year', sort=True):
                    a = part.loc[part.model.eq(name)].sort_values('origin_date')
                    b = part.loc[part.model.eq(control)].sort_values('origin_date')
                    if a.empty or len(a) != len(b) or a.origin_date.to_list() != b.origin_date.to_list():
                        raise ValueError('Paired comparison requires identical origin dates.')
                    np.testing.assert_allclose(a.actual_log_return, b.actual_log_return, rtol=0, atol=1e-12)
                    delta = (a.predicted_log_return.to_numpy() - a.actual_log_return.to_numpy())**2 - (b.predicted_log_return.to_numpy() - b.actual_log_return.to_numpy())**2
                    n = len(delta)
                    starts = rng.integers(0, n, (cfg['resamples'], (n + cfg['block_origins'] - 1)//cfg['block_origins']))
                    indices = ((starts[:, :, None] + np.arange(cfg['block_origins'])) % n).reshape(cfg['resamples'], -1)[:, :n]
                    chunks.append(delta[indices].mean(axis=1)); means.append(float(delta.mean()))
                lo, hi = np.quantile(np.mean(chunks, axis=0), [.025, .975])
                output.append({'phase': phase, 'horizon': int(horizon), 'model': name, 'control': control,
                               'mean_year_mse_delta': float(np.mean(means)), 'descriptive_ci95_low': float(lo),
                               'descriptive_ci95_high': float(hi), 'block_origins': cfg['block_origins'],
                               'resamples': cfg['resamples'], 'meaning': 'negative favors Prophet; adaptive retrospective evidence only'})
    return pd.DataFrame(output)


def plot_results(metrics, predictions, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    colors = {'Ridge': '#24649b', 'Prophet_calendar': '#d08c27', 'Prophet_returns6': '#368d69', 'Zero-Return': '#777777'}
    for name, color in colors.items():
        p = metrics.loc[metrics.phase.eq('validation') & metrics.model.eq(name)].sort_values('year')
        axes[0, 0].plot(p.year, p.rmse_log_return, 'o-', label=name, color=color)
    axes[0, 0].set_xticks([2022, 2023, 2024, 2025]); axes[0, 0].set_title('Validation RMSE / selected configurations'); axes[0, 0].legend(fontsize=8)
    d = metrics.loc[metrics.phase.eq('diagnostic_2026') & metrics.horizon.eq(1)]
    labels = ['Zero-Return', 'Ridge', 'Ridge+bias60', 'Prophet_calendar', 'Prophet_calendar+bias60', 'Prophet_returns6', 'Prophet_returns6+bias60']
    d = d.set_index('model').loc[labels]
    bars = axes[0, 1].barh(labels, d.rmse_log_return, color=['#777777', '#24649b', '#427fbd', '#d08c27', '#e2ae5c', '#368d69', '#67b28d'])
    axes[0, 1].bar_label(bars, fmt='%.5f', padding=3, fontsize=8); axes[0, 1].margins(x=.25)
    axes[0, 1].set_title('2026 retrospective h=1 / n=202 / lower is better')
    for name in ['Ridge+bias60', 'Prophet_calendar+bias60', 'Prophet_returns6+bias60']:
        p = predictions.loc[predictions.phase.eq('diagnostic_2026') & predictions.horizon.eq(1) & predictions.model.eq(name)].sort_values('target_date')
        axes[1, 0].plot(pd.to_datetime(p.target_date), p.predicted_close, lw=1, label=name)
    axes[1, 0].plot(pd.to_datetime(p.target_date), p.actual_close, color='#30343b', lw=1.5, label='Actual close')
    axes[1, 0].set_title('One-step predictions: re-anchored to actual origin close'); axes[1, 0].legend(fontsize=7); axes[1, 0].tick_params(axis='x', rotation=25)
    for name, color in colors.items():
        model = name + '/first_step' if name != 'Zero-Return' else name
        p = metrics.loc[metrics.phase.eq('diagnostic_2026') & metrics.model.eq(model) & metrics.horizon.isin([5, 22])].sort_values('horizon')
        axes[1, 1].plot(p.horizon, p.rmse_log_return, 'o-', label=model, color=color)
    axes[1, 1].set_xticks([5, 22]); axes[1, 1].set_title('Recursive cumulative-return RMSE / 121 same origins'); axes[1, 1].legend(fontsize=7)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    fig.suptitle('FPT: Prophet vs Ridge / same source, target, 3-year window and dates\n2026 already inspected; point forecasts only; no serving-model change', fontsize=13)
    fig.savefig(path, dpi=160); plt.close(fig)


def run(config_path):
    config_path = Path(config_path)
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    if cfg['automatic_promotion'] is not False or cfg['selection_on_2026'] is not False:
        raise ValueError('Inspected 2026 cannot select or promote models.')
    from prophet import Prophet
    from prophet.serialize import model_to_json, model_from_json
    logging.getLogger('cmdstanpy').disabled = True
    logging.getLogger('prophet').setLevel(logging.WARNING)
    evaluation = BASE_DIR / cfg['evaluation_snapshot']
    reference = BASE_DIR / cfg['ridge_control_study']
    acquisition = json.loads((evaluation/'acquisition.json').read_text())
    if file_sha256(evaluation/'data_snapshot.zip') != acquisition['zip_sha256']:
        raise ValueError('Frozen snapshot hash changed.')
    with zipfile.ZipFile(evaluation/'data_snapshot.zip') as archive:
        data_bytes = archive.read('vci.csv')
    if hashlib.sha256(data_bytes).hexdigest() != acquisition['files']['vci.csv']:
        raise ValueError('Vietcap CSV hash changed.')
    raw = pd.read_csv(io.BytesIO(data_bytes), parse_dates=['Date'])
    features, labels, _, quality = build_dataset(raw)
    controls = pd.read_csv(reference/'predictions.csv.gz')
    controls = controls.loc[controls.window.eq('3y')].copy()
    old_manifest = json.loads((reference/'manifest.json').read_text())
    for year in [*cfg['validation_years'], 2026]:
        phase = 'validation' if year < 2026 else 'diagnostic_2026'
        a = controls.loc[controls.phase.eq(phase) & controls.year.eq(year) & controls.horizon.eq(1) & controls.model.eq('Ridge')]
        b = a.merge(labels, left_on=['origin_date', 'target_date'], right_on=[labels.Date.dt.strftime('%Y-%m-%d'), labels[TARGET_DATE_COLUMN].dt.strftime('%Y-%m-%d')], validate='one_to_one')
        if len(a) != len(b):
            raise ValueError('Control dates missing from frozen labels.')
        np.testing.assert_allclose(b.actual_log_return, b[TARGET_COLUMN], rtol=0, atol=1e-12)
        np.testing.assert_allclose(b.origin_close, b.Close, rtol=0, atol=1e-7)
    before = protected_hashes(BASE_DIR)
    service = LocalRidgeService()
    serving_before = service.predict()
    study = BASE_DIR/'reports/prophet_comparison'/pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')
    artifacts = BASE_DIR/'models/research'/('prophet_'+study.name)
    study.mkdir(parents=True); artifacts.mkdir(parents=True)
    code = ['src/models/prophet_comparison.py', 'tests/test_prophet_comparison.py', 'src/models/recency_bias.py',
            'src/models/final_window_comparison.py', 'src/models/forecast_path.py', 'src/models/local_demo.py',
            'src/features/build_features.py', 'src/data/contracts.py', 'requirements.txt']
    protocol = {'registered_before_fpt_fit_utc': utc_now(), 'config': cfg,
                'config_sha256': file_sha256(config_path), 'python': platform.python_version(),
                'packages': {p: importlib.metadata.version(p) for p in ['prophet', 'cmdstanpy', 'numpy', 'pandas', 'scikit-learn']},
                'source_sha256': {p: file_sha256(BASE_DIR/p) for p in code},
                'input_zip_sha256': acquisition['zip_sha256'], 'vci_csv_sha256': acquisition['files']['vci.csv'],
                'controls_sha256': file_sha256(reference/'predictions.csv.gz'), 'protected_before': before,
                'target': 'ds=origin t; y=log(next eligible Close/Close_t); regressors known after t close',
                'validation_role': 'reused/adaptive historical validation; not a new independent holdout',
                'multistep_schedule': 'historical next-observation DATES only; no future prices enter recursion',
                'intervals': 'disabled; native Prophet uncertainty is not comparable to Ridge residual bootstrap',
                'synthetic_setup': 'separate synthetic installation smoke; not counted as an FPT fit', 'data_quality': quality}
    save_json(study/'protocol.json', protocol)
    with zipfile.ZipFile(study/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in code:
            archive.write(BASE_DIR/p, p)
        archive.write(config_path, 'config.json')
    with zipfile.ZipFile(study/'input_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('vci.csv', data_bytes)
    registry, dates, trials, frames = [], [], [], []
    save_json(study/'status.json', {'status': 'running', 'completed_fits': 0})

    def fit(variant, candidate_id, cutoff, phase):
        candidate = next(x for x in cfg['grid'] if x['id'] == candidate_id)
        part = training_rows(labels, cutoff, cfg['training_window_years'])
        params = {**cfg['fixed'], **{k: v for k, v in candidate.items() if k != 'id'}}
        model = Prophet(**params)
        regressors = variant == 'Prophet_returns6'
        if regressors:
            for column in FEATURES:
                model.add_regressor(column, prior_scale=cfg['regressor_prior_scale'], standardize=True)
        name = f'{phase}_{cutoff}_{variant}_{candidate_id}'
        print(f'FIT {len(registry)+1}/{cfg["model_fits_maximum"]} {name} n={len(part)}', flush=True)
        model.fit(prophet_frame(part, with_target=True, regressors=regressors), seed=cfg['seed'], algorithm='LBFGS')
        file = artifacts/(name+'.json')
        file.write_text(model_to_json(model), encoding='utf-8')
        restored = model_from_json(file.read_text(encoding='utf-8'))
        probe = part.tail(5)
        np.testing.assert_allclose(predict_returns(model, probe, regressors), predict_returns(restored, probe, regressors), rtol=0, atol=1e-12)
        signature = hashlib.sha256(pd.util.hash_pandas_object(part[['Date', TARGET_DATE_COLUMN, *FEATURES, TARGET_COLUMN]], index=False).values.tobytes()).hexdigest()
        registry.append({'id': name, 'variant': variant, 'candidate': candidate_id, 'phase': phase, 'cutoff': cutoff,
                         'train_n': len(part), 'train_origin_start': str(part.Date.min().date()),
                         'train_origin_end': str(part.Date.max().date()), 'train_target_end': str(part[TARGET_DATE_COLUMN].max().date()),
                         'path': file.relative_to(BASE_DIR).as_posix(), 'sha256': file_sha256(file),
                         'training_signature': signature, 'json_reload_verified': True})
        dates.append(part[['Date', TARGET_DATE_COLUMN]].assign(fit_id=name))
        save_json(study/'status.json', {'status': 'running', 'completed_fits': len(registry), 'last_fit': name})
        return restored, part

    def matched_rows(template):
        index = labels.set_index(labels.Date.dt.strftime('%Y-%m-%d'), drop=False)
        return index.loc[template.origin_date.to_list()].reset_index(drop=True)

    try:
        for variant in cfg['variants']:
            for candidate in cfg['grid']:
                for year in cfg['validation_years']:
                    cutoff = f'{year-1}-12-31'
                    template = controls.loc[controls.phase.eq('validation') & controls.year.eq(year) & controls.horizon.eq(1) & controls.model.eq('Ridge')].sort_values('origin_date')
                    model, part = fit(variant, candidate['id'], cutoff, 'validation')
                    prediction = predict_returns(model, matched_rows(template), variant == 'Prophet_returns6')
                    trials.append(export_predictions(template, variant+'/'+candidate['id'], prediction, len(part)))
        trial_predictions = pd.concat(trials, ignore_index=True)
        trial_metrics = metric_table(trial_predictions)
        selection, summary = choose_candidates(trial_metrics, cfg)
        # Freeze this file before loading/scoring any new 2026 Prophet predictions.
        save_json(study/'selection.json', {'frozen_before_2026_prediction_utc': utc_now(), 'selected': selection,
                                          'rule': cfg['selection'], 'automatic_promotion': False})
        summary.to_csv(study/'validation_selection.csv', index=False)
        trial_metrics.to_csv(study/'validation_trials.csv', index=False)
        trial_predictions.to_csv(study/'validation_predictions.csv.gz', index=False)
        frames.append(controls.loc[controls.horizon.eq(1)].copy())
        for variant, candidate in selection.items():
            p = trial_predictions.loc[trial_predictions.model.eq(variant+'/'+candidate)].copy()
            p['model'] = variant; frames.append(p)
        template = controls.loc[controls.phase.eq('diagnostic_2026') & controls.horizon.eq(1) & controls.model.eq('Ridge')].sort_values('origin_date')
        cohort = matched_rows(template)
        models, calibrated = {}, {}
        for variant, candidate in selection.items():
            model, part = fit(variant, candidate, cfg['diagnostic_cutoff'], 'diagnostic_2026')
            models[variant] = model
            prediction = predict_returns(model, cohort, variant == 'Prophet_returns6')
            corrected = calibration(cohort, prediction, cfg); calibrated[variant] = corrected
            frames.extend([export_predictions(template, variant, prediction, len(part)),
                           export_predictions(template, variant+'+bias60', corrected.prediction, len(part))])
        spec = next(x for x in old_manifest['conditions'] if x['id'] == cfg['diagnostic_cutoff']+'_3y')
        with zipfile.ZipFile(reference/'weights_snapshot.zip') as archive:
            weights = archive.read(spec['path'])
        if hashlib.sha256(weights).hexdigest() != spec['sha256']:
            raise ValueError('Historical Ridge artifact hash mismatch.')
        ridge = joblib.load(io.BytesIO(weights))
        ridge_prediction = ridge.predict(cohort[FEATURES])
        np.testing.assert_allclose(ridge_prediction, template.predicted_log_return, rtol=0, atol=1e-12)
        corrected = calibration(cohort, ridge_prediction, cfg); calibrated['Ridge'] = corrected
        saved_bias = controls.loc[controls.phase.eq('diagnostic_2026') & controls.horizon.eq(1) & controls.model.eq('Ridge+bias60')].sort_values('origin_date')
        np.testing.assert_allclose(corrected.prediction, saved_bias.predicted_log_return, rtol=0, atol=1e-12)
        eligible = raw.loc[raw.Volume.gt(0)].sort_values('Date').reset_index(drop=True)
        multistep = controls.loc[controls.phase.eq('diagnostic_2026') & controls.horizon.eq(5) & controls.model.eq('Ridge')].sort_values('origin_date')
        origins = pd.DatetimeIndex(pd.to_datetime(multistep.origin_date))
        positions = eligible.set_index('Date').index.get_indexer(origins)
        if (positions < 20).any() or (positions + max(cfg['multistep_horizons']) >= len(eligible)).any():
            raise ValueError('Insufficient context or observed targets.')
        context = np.array([np.log(eligible.Close.iloc[i-20:i+1].to_numpy()) for i in positions])
        schedule = np.array([eligible.Date.iloc[i+1:i+max(cfg['multistep_horizons'])+1].to_numpy() for i in positions])
        for name in [*cfg['variants'], 'Ridge']:
            if name == 'Ridge':
                predictor = lambda rows: ridge.predict(rows[FEATURES])
            else:
                predictor = lambda rows, name=name: predict_returns(models[name], rows, name == 'Prophet_returns6')
            offsets = calibrated[name].set_index('Date').loc[origins, 'bias_offset'].to_numpy(float)
            for policy in cfg['bias_policies']:
                points = recursive_points(predictor, context, origins, schedule, offsets, policy)
                for horizon in cfg['multistep_horizons']:
                    t = controls.loc[controls.phase.eq('diagnostic_2026') & controls.horizon.eq(horizon) & controls.model.eq('Ridge')].sort_values('origin_date')
                    if t.origin_date.to_list() != multistep.origin_date.to_list():
                        raise ValueError('Multi-step origin alignment failed.')
                    np.testing.assert_array_equal(pd.to_datetime(t.target_date).to_numpy(), schedule[:, horizon-1])
                    if name == 'Ridge' and policy in {'raw', 'first_step'}:
                        old_name = 'Ridge' if policy == 'raw' else 'Ridge+bias60'
                        old = controls.loc[controls.phase.eq('diagnostic_2026') & controls.horizon.eq(horizon) & controls.model.eq(old_name)].sort_values('origin_date')
                        np.testing.assert_allclose(points[:, horizon-1], old.predicted_log_return, rtol=0, atol=1e-11)
                    frames.append(export_predictions(t, name+'/'+policy, points[:, horizon-1]))
        frames.append(controls.loc[controls.horizon.isin(cfg['multistep_horizons']) & controls.model.isin(['Zero-Return', 'TrainMean'])].copy())
        asof = []
        for variant, candidate in selection.items():
            model, part = fit(variant, candidate, cfg['asof_candidate_cutoff'], 'asof_research_only')
            prediction = float(predict_returns(model, features.tail(1), variant == 'Prophet_returns6')[0])
            train_predictions = predict_returns(model, part, variant == 'Prophet_returns6')
            # Use a causal, prequential sequence only: fitted residuals from all
            # train rows would be optimistic and are NOT used for as-of bias.
            asof.append({'model': variant, 'origin_date': str(features.Date.max().date()),
                         'predicted_log_return_raw': prediction, 'predicted_close_raw': float(features.Close.iloc[-1]*np.exp(prediction)),
                         'bias_applied': False, 'role': 'research-only historical as-of estimate; not issued before outcome; no accuracy claim'})
        if len(registry) != cfg['model_fits_maximum']:
            raise ValueError('Unexpected FPT fit count.')
        predictions = pd.concat(frames, ignore_index=True)
        predictions['lower_log_return'] = np.nan; predictions['upper_log_return'] = np.nan
        keys = ['phase', 'year', 'horizon', 'model', 'origin_date', 'target_date']
        if predictions.duplicated(keys).any():
            raise ValueError('Duplicate scored prediction.')
        metrics = metric_table(predictions)
        predictions.to_csv(study/'predictions.csv.gz', index=False)
        metrics.to_csv(study/'metrics.csv', index=False)
        paired_intervals(predictions, cfg).to_csv(study/'paired_loss_ci.csv', index=False)
        pd.concat(dates, ignore_index=True).to_csv(study/'training_dates.csv.gz', index=False)
        save_json(study/'asof_estimates.json', {'prophet': asof, 'ridge_serving_snapshot': serving_before,
                                              'warning': 'as-of estimates are not out-of-sample scores'})
        for name, frame in calibrated.items():
            frame.to_csv(study/(name+'_causal_calibration.csv.gz'), index=False)
        plot_results(metrics, predictions, study/'comparison.png')
        with zipfile.ZipFile(study/'weights_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for item in registry:
                archive.write(BASE_DIR/item['path'], item['path'])
        after = protected_hashes(BASE_DIR)
        new_prefixes = [study.relative_to(BASE_DIR).as_posix()+'/', artifacts.relative_to(BASE_DIR).as_posix()+'/']
        existing_after = {k: v for k, v in after.items() if not any(k.startswith(prefix) for prefix in new_prefixes)}
        if before != existing_after:
            raise ValueError('Existing data/models/reports changed.')
        serving_after = LocalRidgeService().predict()
        for key in ['model_version', 'predicted_log_return', 'predicted_close_adjusted', 'bias_offset', 'as_of']:
            if serving_before[key] != serving_after[key]:
                raise ValueError('Serving prediction changed.')
        manifest = {'completed_utc': utc_now(), 'new_prophet_fits': len(registry), 'new_ridge_fits': 0,
                    'selected': selection, 'fits': registry, 'automatic_promotion': False,
                    'reused_ridge_control': spec, 'point_forecasts_only': True}
        save_json(study/'manifest.json', manifest)
        save_json(study/'verification.json', {'existing_protected_files_unchanged': True,
                  'serving_predictions_unchanged': True, 'json_roundtrip_all_fits': True,
                  'historical_ridge_h1_and_h5_h22_reproduced': True, 'selection_frozen_before_2026': True,
                  'new_prophet_fits': len(registry), 'new_ridge_fits': 0, 'scored_rows': len(predictions),
                  'prophet_package': importlib.metadata.version('prophet')})
        save_json(study/'status.json', {'status': 'completed', 'completed_fits': len(registry)})
        print('COMPLETED '+str(study), flush=True)
        print(metrics.loc[metrics.phase.eq('diagnostic_2026') & metrics.horizon.eq(1), ['model', 'n', 'rmse_log_return', 'mae_price_vnd', 'hit_rate_pct', 'balanced_accuracy_pct']].to_string(index=False), flush=True)
        return study
    except Exception as exc:
        save_json(study/'status.json', {'status': 'failed', 'completed_fits': len(registry), 'error': repr(exc)})
        if registry:
            save_json(study/'partial_manifest.json', {'fits': registry})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE_DIR/'configs/prophet_comparison_v1.json')
    run(parser.parse_args().config)
