"""Information boundaries of the nested LSTM and shared three-model study."""
import unittest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.models.local_demo import FEATURES
from src.models.forecast_path import return_features
from src.models.joint_model_comparison import inner_split, sequence_tensor, close_sequence, recursive_forecast, select_lstm, ensemble_prediction


class JointModelComparisonTests(unittest.TestCase):
    def test_inner_stopping_labels_never_enter_pilot_training(self):
        d = pd.bdate_range('2020-01-02', periods=151)
        rows = pd.DataFrame({'Date': d[:-1], 'Target_Date_1d': d[1:], 'Target_Return_1d': np.arange(150)})
        pilot, stop = inner_split(rows, .2)
        self.assertEqual(len(stop), 30)
        self.assertLess(pilot.Target_Date_1d.max(), stop.Date.min())
        self.assertEqual(len(pilot), 119)
        rows.loc[rows.index.isin(stop.index), 'Target_Return_1d'] = 999999.
        pd.testing.assert_frame_equal(pilot, inner_split(rows, .2)[0])

    def test_sequence_is_past_only_and_cannot_see_target_column(self):
        f = pd.DataFrame({'Date': pd.bdate_range('2025-01-01', periods=50)})
        for i, column in enumerate(FEATURES):
            f[column] = np.arange(50)+i
        scaler = StandardScaler().fit(f[FEATURES].iloc[:20].to_numpy())
        rows = f.iloc[[20, 30]].copy(); x = sequence_tensor(f, rows, 5, scaler)
        np.testing.assert_allclose(x[0], scaler.transform(f[FEATURES].iloc[16:21].to_numpy()), rtol=0, atol=1e-6)
        f.loc[31:, FEATURES] = 99999.; rows['Target_Return_1d'] = 9999.
        np.testing.assert_array_equal(x, sequence_tensor(f, rows, 5, scaler))
        with self.assertRaises(ValueError):
            sequence_tensor(f, f.head(1), 5, scaler)

    def test_synthetic_close_sequence_matches_each_feature_origin(self):
        history = np.log(np.linspace(100, 150, 50))[None, :]
        tensor = close_sequence(history, 30)
        self.assertEqual(tensor.shape, (1, 30, 6))
        for i in range(30):
            np.testing.assert_allclose(tensor[0, i], return_features(history[:, i:i+21]).iloc[0], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            close_sequence(history[:, :49], 30)

    def test_recursion_appends_prediction_not_future_observation(self):
        seen = []
        def predictor(history, dates):
            seen.append((history.copy(), list(dates)))
            return np.array([.01])
        context = np.log(np.linspace(100, 150, 50))[None, :]
        dates = np.array([['2026-01-06', '2026-01-07']], dtype='datetime64[ns]')
        out = recursive_forecast(predictor, context, ['2026-01-05'], dates, np.array([-.003]), 'first_step')
        np.testing.assert_allclose(out, [[.007, .017]])
        self.assertAlmostEqual(seen[1][0][0, -1]-context[0, -1], .007)
        self.assertEqual(seen[1][1], [pd.Timestamp('2026-01-06')])

    def test_select_architecture_on_validation_not_2026_or_best_seed(self):
        config = {'validation_years': [2022, 2023], 'lstm': {'candidates': [{'id': 'a'}, {'id': 'b'}]}}
        rows = [dict(phase='validation', year=y, horizon=1, model='LSTM/'+c, rmse_log_return=r)
                for y in [2022, 2023] for c, r in [('a', .02), ('b', .019)]]
        rows += [dict(phase='diagnostic_2026', year=2026, horizon=1, model='LSTM/a', rmse_log_return=0.),
                 dict(phase='validation', year=2022, horizon=1, model='LSTM/a/s42', rmse_log_return=0.)]
        frame = pd.DataFrame(rows)
        self.assertEqual(select_lstm(frame, config)[0], 'b')
        frame.loc[frame.phase.eq('diagnostic_2026'), 'rmse_log_return'] = 999.
        self.assertEqual(select_lstm(frame, config)[0], 'b')
        with self.assertRaises(ValueError):
            select_lstm(frame.drop(index=0), config)

    def test_seed_mean_has_equal_weights_and_requires_finite_predictions(self):
        np.testing.assert_allclose(ensemble_prediction([[1., 2.], [3., 2.], [5., 5.]]), [3., 3.])
        with self.assertRaises(ValueError):
            ensemble_prediction([[np.nan]])


if __name__ == '__main__':
    unittest.main()
