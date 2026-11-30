"""Regression tests for structured random-only predictors.

Run in the bayes_traj source checkout with:
    python -m pytest -q test_random_only_ranefs.py

Requires normal bayes_traj dependencies (torch, pyro-ppl, etc.).
"""
import numpy as np
import pandas as pd
import pytest
import torch

from bayes_traj.mult_dp_regression import MultDPRegression


def make_data(n_subjects=12, visits=4, seed=891):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_subjects):
        class_id = i % 2
        baseline_age = 27. + 30. * class_id + rng.normal(0, 1.)
        b_0 = rng.normal(0, .2, 2)
        b_1 = rng.normal(0, .09, 2)
        for j in range(visits):
            t_year = 4. * j
            t = t_year / 20.
            age = (baseline_age + t_year - 20.) / 20.
            py = (i % 5) / 10.
            rows.append({
                'id': f'subject_{i:02}', 'intercept': 1.,
                'age_centered_sc': age,
                'age_centered_sc^2': age * age,
                'time_since_baseline_sc': t,
                'baseline_pack_years_sc': py,
                'fev1_pre_z': (2.0 - 0.65 * class_id - 0.6 * age +
                              0.04 * age * age + .08 * py +
                              b_0[0] + b_1[0] * t + rng.normal(0, .07)),
                'fvc_pre_z': (2.4 - 0.45 * class_id - 0.4 * age +
                             0.03 * age * age + .05 * py +
                             b_0[1] + b_1[1] * t + rng.normal(0, .07)),
            })
    return pd.DataFrame(rows)


def make_model(*, with_random_time=True, k=2):
    targets = ['fev1_pre_z', 'fvc_pre_z']
    predictors = [
        'intercept', 'age_centered_sc', 'age_centered_sc^2',
        'time_since_baseline_sc', 'baseline_pack_years_sc']
    m, d = len(predictors), len(targets)
    mask = np.array([True, False, False, with_random_time, False])
    cov = torch.diag(torch.tensor([0.3**2, 0.2**2], dtype=torch.double)) \
        if with_random_time else torch.tensor([[0.3**2]], dtype=torch.double)
    return MultDPRegression(
        np.zeros((m, d)), np.ones((m, d)) * 4.,
        np.ones(d)*4., np.ones(d)*.5, 1.0, 1.0, K=k,
        Sig0={target: cov.clone() for target in targets},
        ranef_indices=mask)


def fit_model(mm, *, explicit_fixed_roles=False, random_only=True, iters=3):
    df = make_data()
    kwargs = {}
    if explicit_fixed_roles:
        fixed_traj = ['intercept','age_centered_sc','age_centered_sc^2']
        fixed_shared = ['baseline_pack_years_sc']
        kwargs['target_traj_predictors'] = {
            t: fixed_traj for t in ['fev1_pre_z', 'fvc_pre_z']}
        kwargs['target_shared_predictors'] = {
            t: fixed_shared for t in ['fev1_pre_z', 'fvc_pre_z']}
    return mm.fit(
        target_names=['fev1_pre_z','fvc_pre_z'],
        predictor_names=['intercept','age_centered_sc','age_centered_sc^2',
                         'time_since_baseline_sc','baseline_pack_years_sc'],
        df=df, groupby='id', iters=iters,
        shared_predictor_names=['baseline_pack_years_sc'],
        random_only_predictors=(['time_since_baseline_sc'] if random_only else None),
        ranef_factorization='structured', ranef_cov_mode='fixed',
        **kwargs)


def test_random_only_slope_is_active_and_fixed_time_is_excluded():
    mm = make_model()
    fit_model(mm)
    mi = mm.predictor_names_.index('time_since_baseline_sc')
    assert not mm.target_traj_predictor_mask_[mi, :].any()
    assert not mm.target_shared_predictor_mask_[mi, :].any()
    assert mm.target_ranef_predictor_mask_[:, mi].all()
    assert mm.random_only_predictor_names_ == ['time_since_baseline_sc']
    assert mm.u_mu_.shape == (12, 2, 2, 5)
    assert torch.all(torch.isfinite(mm.u_mu_))
    assert torch.all(torch.isfinite(mm._get_group_responsibilities()))
    assert mm.inference_history_ and np.isfinite(mm.inference_history_[-1]['elbo'])
    # A very large coefficient on the INACTIVE time variable must not alter
    # the class-specific fixed mean; that column is only a random slope.
    X = mm.X_
    mean0 = mm._get_gaussian_traj_mean(X, 0).clone()
    mm.w_mu_[mi, 0, :] += 1e4
    assert torch.allclose(mm._get_gaussian_traj_mean(X, 0), mean0)
    # But a subject's random-slope term must affect its expected outcome.
    d = 0
    random0 = mm._get_gaussian_ranef_mean(X, d).clone()
    mm.u_mu_[0, d, :, mi] += 2.5
    random1 = mm._get_gaussian_ranef_mean(X, d)
    ix = mm.N_to_G_index_map_ == 0
    assert torch.allclose(random1[ix, :] - random0[ix, :],
                          2.5 * X[ix, mi].unsqueeze(1).expand(-1, mm.K_))


def test_explicit_fixed_mask_with_random_only_matches_implicit_roles():
    a = make_model()
    b = make_model()
    torch.manual_seed(111)
    np.random.seed(111)
    fit_model(a, explicit_fixed_roles=False, iters=2)
    torch.manual_seed(111)
    np.random.seed(111)
    fit_model(b, explicit_fixed_roles=True, iters=2)
    assert np.array_equal(a.target_traj_predictor_mask_, b.target_traj_predictor_mask_)
    assert np.array_equal(a.target_shared_predictor_mask_, b.target_shared_predictor_mask_)
    assert np.isclose(a.inference_history_[-1]['elbo'],
                      b.inference_history_[-1]['elbo'], atol=1e-6)


def test_old_default_keeps_time_fixed_when_flag_absent():
    mm = make_model()
    fit_model(mm, random_only=False, iters=1)
    mi = mm.predictor_names_.index('time_since_baseline_sc')
    assert mm.target_traj_predictor_mask_[mi, :].all()
    assert mm.target_ranef_predictor_mask_[:, mi].all()


def test_missing_random_effect_prior_is_rejected():
    mm = make_model(with_random_time=False)
    with pytest.raises(ValueError, match='not enabled as a random effect'):
        fit_model(mm, iters=0)


def test_conflicting_explicit_fixed_role_is_rejected():
    mm = make_model()
    df = make_data()
    with pytest.raises(ValueError, match='cannot also be fixed effects'):
        mm.fit(
            target_names=['fev1_pre_z','fvc_pre_z'],
            predictor_names=['intercept','age_centered_sc','age_centered_sc^2',
                             'time_since_baseline_sc','baseline_pack_years_sc'],
            df=df, groupby='id', iters=0,
            target_traj_predictors={
                'fev1_pre_z': ['intercept','time_since_baseline_sc']},
            random_only_predictors=['time_since_baseline_sc'],
            ranef_factorization='structured', ranef_cov_mode='fixed')


def test_mean_field_rejected():
    mm = make_model()
    df = make_data()
    with pytest.raises(ValueError, match='require structured'):
        mm.fit(
            target_names=['fev1_pre_z','fvc_pre_z'],
            predictor_names=['intercept','age_centered_sc','age_centered_sc^2',
                             'time_since_baseline_sc','baseline_pack_years_sc'],
            df=df, groupby='id', iters=0,
            random_only_predictors=['time_since_baseline_sc'],
            ranef_factorization='mean_field')


def test_saved_model_copy_preserves_random_only_design():
    mm=make_model()
    fit_model(mm, iters=1)
    cp = MultDPRegression(mm)
    assert cp.random_only_predictor_names_ == ['time_since_baseline_sc']
    assert np.array_equal(cp.target_traj_predictor_mask_, mm.target_traj_predictor_mask_)
    assert np.array_equal(cp.target_ranef_predictor_mask_, mm.target_ranef_predictor_mask_)


def test_random_only_cannot_occupy_global_shared_prior_slot():
    mm = make_model()
    df = make_data()
    with pytest.raises(ValueError, match='not its shared predictors'):
        mm.fit(
            target_names=['fev1_pre_z','fvc_pre_z'],
            predictor_names=['intercept','age_centered_sc','age_centered_sc^2',
                             'time_since_baseline_sc','baseline_pack_years_sc'],
            df=df, groupby='id', iters=0,
            shared_predictor_names=['baseline_pack_years_sc',
                                    'time_since_baseline_sc'],
            random_only_predictors=['time_since_baseline_sc'],
            ranef_factorization='structured', ranef_cov_mode='fixed')


def test_serialization_preserves_role_masks():
    import pickle
    mm = make_model()
    fit_model(mm, iters=1)
    obj = pickle.loads(pickle.dumps(mm))
    assert obj.random_only_predictor_names_ == ['time_since_baseline_sc']
    assert np.array_equal(obj.target_traj_predictor_mask_, mm.target_traj_predictor_mask_)
    assert np.array_equal(obj.target_ranef_predictor_mask_, mm.target_ranef_predictor_mask_)
