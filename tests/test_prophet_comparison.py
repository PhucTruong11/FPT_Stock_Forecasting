"""Causal inputs, validation selection and recursive forecast information flow."""
import unittest
import numpy as np
import pandas as pd
from src.models.prophet_comparison import prophet_frame, choose_candidates, recursive_points
from src.models.forecast_path import return_features, recursive_paths
from src.models.local_demo import FEATURES
from src.models.final_window_comparison import training_rows


class ProphetComparisonTests(unittest.TestCase):
    def test_unmatured_labels_excluded_and_future_columns_not_inputs(self):
        rows = pd.DataFrame({'Date': pd.to_datetime(['2022-12-30', '2023-01-03', '2025-12-30', '2025-12-31']),
                             'Target_Date_1d': pd.to_datetime(['2023-01-03', '2023-01-04', '2025-12-31', '2026-01-05']),
                             'Target_Return_1d': [.9, .1, .2, 999.]})
        for feature in FEATURES:
            rows[feature] = .01
        part = training_rows(rows, '2025-12-31', 3)
        self.assertEqual(part.Target_Return_1d.to_list(), [.1, .2])
        x = prophet_frame(rows, regressors=True)
        rows['Target_Return_1d'] = -1000.
        rows['future_close'] = 999999.
        pd.testing.assert_frame_equal(x, prophet_frame(rows, regressors=True))
        self.assertEqual(list(x.columns), ['ds', *FEATURES])
        self.assertEqual(list(prophet_frame(rows).columns), ['ds'])

    def test_selection_ignores_diagnostic_and_rejects_missing_fold(self):
        config = {'variants': ['Prophet_calendar'], 'grid': [{'id': 'a'}, {'id': 'b'}], 'validation_years': [2022, 2023]}
        rows = [dict(phase='validation', year=year, horizon=1, model='Prophet_calendar/'+c, rmse_log_return=s)
                for year in [2022, 2023] for c, s in [('a', .02), ('b', .019)]]
        rows += [dict(phase='diagnostic_2026', year=2026, horizon=1, model='Prophet_calendar/a', rmse_log_return=0.)]
        frame = pd.DataFrame(rows)
        self.assertEqual(choose_candidates(frame, config)[0]['Prophet_calendar'], 'b')
        frame.loc[frame.phase.eq('diagnostic_2026'), 'rmse_log_return'] = 999.
        self.assertEqual(choose_candidates(frame, config)[0]['Prophet_calendar'], 'b')
        with self.assertRaises(ValueError):
            choose_candidates(frame.drop(index=0), config)
        frame.loc[frame.phase.eq('validation'), 'rmse_log_return'] = .02
        self.assertEqual(choose_candidates(frame, config)[0]['Prophet_calendar'], 'a')

    def test_recursive_points_match_shared_serving_math_for_both_bias_policies(self):
        class Estimator:
            def predict(self, x):
                return .2*x.Log_Return.to_numpy() + .03*x.Return_20.to_numpy()
        estimator = Estimator()
        history = np.log(np.linspace(100., 109., 21))
        dates = pd.bdate_range('2026-01-06', periods=5).to_numpy()[None, :]
        for policy, repeat in [('first_step', False), ('every_step', True)]:
            p = recursive_points(lambda rows: estimator.predict(rows[FEATURES]), history[None, :],
                                 ['2026-01-05'], dates, np.array([-.003]), policy)
            reference, _, _ = recursive_paths(estimator, history, np.zeros((1, 5)), bias=-.003, repeat_bias=repeat)
            np.testing.assert_allclose(p[0], reference-history[-1], rtol=0, atol=1e-12)

    def test_recursion_uses_synthetic_features_and_next_origin_date(self):
        seen = []
        def predictor(rows):
            seen.append(rows.copy())
            return np.full(len(rows), .01)
        history = np.log(np.linspace(100., 110., 21))[None, :]
        schedule = np.array([['2026-01-06', '2026-01-07']], dtype='datetime64[ns]')
        predicted = recursive_points(predictor, history, ['2026-01-05'], schedule, np.array([.002]), 'first_step')
        np.testing.assert_allclose(predicted, [[.012, .022]])
        self.assertEqual(seen[0].Date.iloc[0], pd.Timestamp('2026-01-05'))
        self.assertEqual(seen[1].Date.iloc[0], pd.Timestamp('2026-01-06'))
        self.assertAlmostEqual(seen[1].Log_Return.iloc[0], .012)
        self.assertNotIn('Target_Return_1d', seen[1])
        pd.testing.assert_frame_equal(seen[0][FEATURES], return_features(history))


if __name__ == '__main__':
    unittest.main()
