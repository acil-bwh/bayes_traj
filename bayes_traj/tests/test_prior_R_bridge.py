"""Regression tests for optional ID-aligned prior responsibility initialization."""

import numpy as np
import pandas as pd
import pytest
import torch

from bayes_traj.generate_prior import PriorGenerator
from bayes_traj.bayes_traj_main import _align_prior_group_R, _canonical_group_id


class _FakeBackboneModel:
    def __init__(self):
        self.K_ = 4
        self.target_names_ = ['y1', 'y2']
        self.predictor_names_ = ['intercept', 'time']
        self.sig_trajs_ = torch.ones(4, dtype=torch.bool)
        self.v_a_ = torch.tensor([11., 22., 33., 44.], dtype=torch.float64)
        self.v_b_ = torch.tensor([101., 202., 303., 404.], dtype=torch.float64)
        self.alpha_ = 1.0
        # Row order intentionally differs from pandas GroupBy internal order.
        self.df_ = pd.DataFrame({
            'id': ['c', 'c', 'a', 'a', 'b', 'b'],
            'intercept': 1.0,
            'time': [0.0, 1.0] * 3,
            'y1': 0.0,
            'y2': 0.0,
        })
        self.gb_ = self.df_.groupby('id')
        # Internal group order is a, b, c.
        self._rg = torch.tensor([
            [0.7, 0.1, 0.2, 0.0],
            [0.2, 0.3, 0.5, 0.0],
            [0.4, 0.4, 0.2, 0.0],
        ], dtype=torch.float64)

    def get_reportable_trajectory_ids(self):
        return np.array([0, 2])

    def get_traj_probs(self):
        return np.array([0.4, 0.1, 0.5, 0.0])

    def to_df(self):
        return self.df_.copy()

    def _get_group_responsibilities(self):
        return self._rg.clone()


def _make_prior_with_R():
    pg = PriorGenerator(['y1', 'y2'], ['intercept', 'time'])
    pg.set_model(_FakeBackboneModel())
    pg.store_model_group_responsibilities()
    return pg.prior_info_


def test_generate_prior_stores_id_aligned_selected_group_R():
    prior = _make_prior_with_R()
    assert list(prior['R_group_ids']) == ['a', 'b', 'c']
    assert prior['R_storage_version'] == 'group_aligned_v1'
    assert np.array_equal(prior['R_model_trajs'], np.array([0, 2]))
    assert prior['R_group'].shape == (3, 4)
    np.testing.assert_allclose(prior['R_group'].sum(axis=1), 1.0)
    np.testing.assert_allclose(prior['R_group'][:, 1], 0.0)
    np.testing.assert_allclose(prior['R_group'][:, 3], 0.0)
    np.testing.assert_allclose(
        prior['R_group'][0, [0, 2]], [0.7 / 0.9, 0.2 / 0.9])


def test_align_prior_R_is_independent_of_row_order_and_visit_count():
    prior = _make_prior_with_R()
    df = pd.DataFrame({'id': ['b', 'a', 'c', 'b', 'c']})
    out = _align_prior_group_R(prior, df, 'id', K=6)
    assert out.shape == (5, 6)

    source = {
        group_id: prior['R_group'][i]
        for i, group_id in enumerate(prior['R_group_ids'])
    }
    for i, group_id in enumerate(df['id']):
        np.testing.assert_allclose(out[i, :4], source[group_id])
        np.testing.assert_allclose(out[i, 4:], 0.0)


def test_use_prior_R_rejects_new_subjects_with_portability_message():
    prior = _make_prior_with_R()
    with pytest.raises(ValueError, match='omit --use_prior_R'):
        _align_prior_group_R(prior, pd.DataFrame({'id': ['new_subject']}), 'id', K=4)


def test_group_id_alignment_accepts_integer_float_csv_equivalence():
    prior = {
        'R_group': np.array([[0.6, 0.4], [0.1, 0.9]]),
        'R_group_ids': np.array([1, 2], dtype=object),
    }
    df = pd.DataFrame({'id': [1.0, 2.0, 1.0]})
    out = _align_prior_group_R(prior, df, 'id', K=2)
    np.testing.assert_allclose(out[0], [0.6, 0.4])
    np.testing.assert_allclose(out[1], [0.1, 0.9])
    np.testing.assert_allclose(out[2], [0.6, 0.4])


def test_missing_group_ids_are_rejected():
    with pytest.raises(ValueError, match='Missing group identifier'):
        _canonical_group_id(np.nan)


def test_selected_R_and_traj_probs_preserve_source_component_columns():
    prior = _make_prior_with_R()
    # The selected/reportable source components are 0 and 2.  They must remain
    # in columns 0 and 2 rather than being compacted to columns 0 and 1.
    np.testing.assert_array_equal(prior['R_model_trajs'], np.array([0, 2]))
    np.testing.assert_allclose(prior['traj_probs'], [0.4 / 0.9, 0.0, 0.5 / 0.9, 0.0])
    np.testing.assert_allclose(prior['R_group'][:, 1], 0.0)
    np.testing.assert_allclose(prior['R_group'][:, 3], 0.0)

    # Full-K stick arrays are copied without reindexing.  Unique values make
    # accidental K-column compaction detectable.
    np.testing.assert_allclose(
        np.asarray(prior['v_a'], dtype=float), [11., 22., 33., 44.])
    np.testing.assert_allclose(
        np.asarray(prior['v_b'], dtype=float), [101., 202., 303., 404.])
