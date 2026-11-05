import numpy as np
import pandas as pd
import torch

from bayes_traj.mult_dp_regression import MultDPRegression


def _manual_structured_model(seed=31, g=10, nvis=4, k=2):
    rng = np.random.default_rng(seed)
    n = g * nvis
    ids = np.repeat(np.arange(g), nvis)
    time = np.tile(np.linspace(0.0, 1.5, nvis), g)
    x = np.column_stack([np.ones(n), time])
    cls = np.arange(g) % k
    beta = np.array([[0.3, -0.8], [-0.25, 0.55]])
    dtrue = np.array([[0.25, -0.03], [-0.03, 0.07]])
    b = rng.multivariate_normal(np.zeros(2), dtrue, size=g)
    y = np.empty(n)
    for i in range(g):
        rows = ids == i
        y[rows] = x[rows] @ beta[:, cls[i]] + x[rows] @ b[i] + rng.normal(0.0, 0.18, rows.sum())

    r_group = np.full((g, k), 0.15 / max(1, k - 1))
    r_group[np.arange(g), cls] = 0.85
    r_group /= r_group.sum(axis=1, keepdims=True)
    r = r_group[ids]

    mm = MultDPRegression.__new__(MultDPRegression)
    mm.X_ = torch.tensor(x, dtype=torch.float64)
    mm.Y_ = torch.tensor(y[:, None], dtype=torch.float64)
    mm.N_, mm.M_, mm.D_, mm.K_, mm.G_ = n, 2, 1, k, g
    mm.target_names_ = ['y']
    mm.predictor_names_ = ['intercept', 'time']
    mm.target_type_ = {0: 'gaussian'}
    mm.num_binary_targets_ = 0
    mm.ranef_indices_ = np.array([True, True])
    mm.target_ranef_predictor_mask_ = np.array([[True, True]], dtype=bool)
    mm.target_traj_predictor_mask_ = np.array([[True, True]], dtype=bool)
    mm.target_shared_predictor_mask_ = np.array([[False, False]], dtype=bool)
    mm.shared_indices_ = np.array([], dtype=int)
    mm.traj_indices_ = np.array([0, 1], dtype=int)
    mm.num_shared_preds_ = 0
    mm.num_traj_preds_ = 2
    mm.w_mu_shared_ = torch.empty((0, 1), dtype=torch.float64)
    mm.w_var_shared_ = torch.empty((0, 1), dtype=torch.float64)
    mm.w_mu0_shared_ = torch.empty((0, 1), dtype=torch.float64)
    mm.w_var0_shared_ = torch.empty((0, 1), dtype=torch.float64)

    mm.w_mu_ = torch.tensor(beta[:, None, :], dtype=torch.float64)
    mm.w_var_ = torch.full((2, 1, k), 0.02, dtype=torch.float64)
    mm.w_mu0_ = torch.zeros((2, 1), dtype=torch.float64)
    mm.w_var0_ = torch.full((2, 1), 10.0, dtype=torch.float64)
    mm.w_mu0_override_ = None
    mm.w_var0_override_ = None
    mm.w_mu_fixed_ = None
    mm.fixed_ids_ = None

    mm.lambda_a_ = torch.full((1, k), 80.0, dtype=torch.float64)
    mm.lambda_b_ = torch.full((1, k), 3.0, dtype=torch.float64)
    mm.lambda_a0_mod_ = torch.tensor([2.0], dtype=torch.float64)
    mm.lambda_b0_mod_ = torch.tensor([0.2], dtype=torch.float64)
    mm.lambda_a0_ = torch.tensor([2.0], dtype=torch.float64)
    mm.lambda_b0_ = torch.tensor([0.2], dtype=torch.float64)

    mm.alpha_ = 1.0
    mm.v_a_ = torch.ones(k, dtype=torch.float64)
    mm.v_b_ = torch.ones(k, dtype=torch.float64)
    mm.R_ = torch.tensor(r, dtype=torch.float64)
    mm.sig_trajs_ = torch.ones(k, dtype=torch.bool)
    mm.prob_thresh_ = 1e-12
    mm.N_to_G_index_map_ = np.repeat(np.arange(g), nvis)
    first = np.zeros(n, dtype=bool)
    first[np.arange(0, n, nvis)] = True
    mm.group_first_index_ = first
    mm.df_ = pd.DataFrame({'id': ids, 'intercept': 1.0, 'time': time, 'y': y})
    mm.df_helper_ = mm.df_[['id']].copy()
    for kk in range(k):
        mm.df_helper_[f'like_accum_{kk}'] = np.nan
    mm.gb_ = mm.df_helper_.groupby('id')

    mm.Sig0_ = {'y': torch.tensor(dtrue, dtype=torch.float64)}
    mm.u_mu_ = torch.zeros((g, 1, k, 2), dtype=torch.float64)
    mm.u_Sig_ = torch.full((g, 1, k, 2, 2), 1e-20, dtype=torch.float64)
    mm.ranef_factorization_ = 'structured'
    mm.ranef_cov_mode_ = 'fixed'
    mm.ranef_cov_strategy_ = 'fixed'
    mm.ranef_cov_stage_ = 'fixed'
    mm.ranef_cov_min_eig_ = 1e-8
    mm.structured_r_damping_ = 1.0
    mm.freeze_target_names_ = ['y']
    mm.frozen_target_mask_ = np.array([True], dtype=bool)
    mm._initialize_structured_random_effect_state()
    return mm


def test_frozen_target_keeps_globals_but_updates_local_random_effects():
    mm = _manual_structured_model()
    w0 = mm.w_mu_.clone()
    v0 = mm.w_var_.clone()
    a0 = mm.lambda_a_.clone()
    b0 = mm.lambda_b_.clone()
    u0 = mm.u_mu_.clone()

    mm.update_w_gaussian()
    mm.update_lambda()
    mm.update_u_structured()

    np.testing.assert_allclose(mm.w_mu_.numpy(), w0.numpy())
    np.testing.assert_allclose(mm.w_var_.numpy(), v0.numpy())
    np.testing.assert_allclose(mm.lambda_a_.numpy(), a0.numpy())
    np.testing.assert_allclose(mm.lambda_b_.numpy(), b0.numpy())
    assert not torch.allclose(mm.u_mu_, u0)


def test_frozen_target_random_effect_covariance_is_not_reestimated():
    mm = _manual_structured_model()
    mm.update_u_structured()
    mm.ranef_cov_mode_ = 'estimate'
    d0 = mm._get_structured_ranef_cov('y').clone()
    mm.update_ranef_covariance_structured()
    np.testing.assert_allclose(mm._get_structured_ranef_cov('y').numpy(), d0.numpy())


def test_frozen_target_preserves_imported_coefficients_for_zero_probability_tail_components():
    """Dormant K components must keep source-model coefficients when target is frozen."""
    K = 4
    w_mu0 = np.zeros((2, 2))
    w_var0 = np.ones((2, 2))
    lambda_a0 = np.ones(2)
    lambda_b0 = np.ones(2)
    mm = MultDPRegression(w_mu0, w_var0, lambda_a0, lambda_b0, 1.0, 1.0, K=K)
    mm.N_ = 4
    mm.M_ = 2
    mm.D_ = 2
    mm.K_ = K
    mm.target_names_ = ['frozen', 'free']
    mm.target_type_ = {0: 'gaussian', 1: 'gaussian'}
    mm.num_binary_targets_ = 0
    mm.freeze_target_names_ = ['frozen']
    mm.frozen_target_mask_ = np.array([True, False], dtype=bool)
    mm.sig_trajs_ = torch.ones(K, dtype=torch.bool)
    mm.gb_ = None
    mm.X_ = torch.ones((mm.N_, mm.M_), dtype=torch.float64)
    mm.Y_ = torch.zeros((mm.N_, mm.D_), dtype=torch.float64)
    mm.w_mu_ = torch.arange(2 * 2 * K, dtype=torch.float64).reshape(2, 2, K)
    imported = mm.w_mu_.clone()
    mm.w_var_ = torch.ones((2, 2, K), dtype=torch.float64)
    mm.lambda_a_ = torch.ones((2, K), dtype=torch.float64)
    mm.lambda_b_ = torch.ones((2, K), dtype=torch.float64)
    mm.w_mu0_override_ = None
    mm.w_var0_override_ = None
    mm.has_shared_predictors_ = False
    mm.shared_predictor_names_ = []
    mm.shared_indices_ = np.array([], dtype=int)
    mm.traj_indices_ = np.arange(mm.M_, dtype=int)
    mm.num_shared_preds_ = 0
    mm.num_traj_preds_ = mm.M_

    np.random.seed(123)
    traj_probs = np.array([0.6, 0.4, 0.0, 0.0])
    mm.init_traj_params(traj_probs)

    # Frozen target retains all imported columns, including the zero-probability tail.
    np.testing.assert_allclose(mm.w_mu_[:, 0, :].numpy(), imported[:, 0, :].numpy())
    # Legacy/free target still randomizes the dormant tail components.
    assert not torch.allclose(mm.w_mu_[:, 1, 2:], imported[:, 1, 2:])
