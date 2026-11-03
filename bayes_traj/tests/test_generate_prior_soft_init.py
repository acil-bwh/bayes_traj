import numpy as np
import pandas as pd
import torch
import statsmodels.api as sm

from bayes_traj.generate_prior import PriorGenerator


class _FakeBackbone:
    def __init__(self):
        self.K_ = 2
        self.target_names_ = ['lung']
        self.predictor_names_ = ['intercept', 'time', 'age']
        self.alpha_ = 0.7
        self.sig_trajs_ = torch.ones(2, dtype=torch.bool)
        self.v_a_ = torch.tensor([3.0, 2.0], dtype=torch.float64)
        self.v_b_ = torch.tensor([4.0, 5.0], dtype=torch.float64)
        # trajectory-specific storage includes all predictors; age is inactive
        # there because it is a shared predictor in this synthetic backbone.
        self.w_mu_ = torch.zeros((3, 1, 2), dtype=torch.float64)
        self.w_var_ = torch.ones((3, 1, 2), dtype=torch.float64) * 0.1
        self.w_mu_[0, 0, :] = torch.tensor([-1.0, 1.0])
        self.w_mu_[1, 0, :] = torch.tensor([0.2, -0.3])
        self.w_mu_shared_ = torch.tensor([[0.75]], dtype=torch.float64)
        self.w_var_shared_ = torch.tensor([[0.04]], dtype=torch.float64)
        self.lambda_a_ = torch.tensor([[10.0, 12.0]], dtype=torch.float64)
        self.lambda_b_ = torch.tensor([[2.0, 3.0]], dtype=torch.float64)

    def get_reportable_trajectory_ids(self):
        return np.array([0, 1], dtype=int)

    def get_traj_probs(self):
        return np.array([0.55, 0.45])

    def to_df(self):
        return pd.DataFrame()

    def augment_df_with_traj_info(self, df, gb_col=None):
        out = df.copy()
        # deliberately uncertain responsibilities; group g1 is MAP 0 and g2
        # is MAP 1, so soft WLS differs from hard-MAP OLS.
        weights = {
            'g1': (0.8, 0.2),
            'g2': (0.4, 0.6),
            'g3': (0.65, 0.35),
            'g4': (0.25, 0.75),
        }
        out['traj_0'] = [weights[g][0] for g in out[gb_col]]
        out['traj_1'] = [weights[g][1] for g in out[gb_col]]
        out['traj'] = (out['traj_1'] > out['traj_0']).astype(int)
        return out


def _data():
    return pd.DataFrame({
        'id': ['g1','g1','g2','g2','g3','g3','g4','g4'],
        'intercept': 1.0,
        'time': [0.,1.,0.,1.,0.,1.,0.,1.],
        'age': [50.,50.,55.,55.,60.,60.,65.,65.],
        'lung': [-1.0,-0.8,1.0,0.7,-0.7,-0.4,1.2,0.9],
        'qct': [-1.2,-0.8,0.8,1.1,-0.5,-0.1,1.4,1.8],
    })


def test_soft_new_target_init_matches_responsibility_weighted_wls():
    pg = PriorGenerator(
        targets=['lung','qct'], preds=['intercept','time'],
        shared_predictors=['age'])
    pg.new_target_init_mode_ = 'soft'
    pg.prior_info_['new_target_init_mode'] = 'soft'
    pg.set_model(_FakeBackbone())
    pg.set_data(_data(), 'id')
    pg.compute_prior_info()

    aug = pg.df_traj_data_
    res = sm.WLS(aug['qct'], aug[['intercept','time']],
                 weights=aug['traj_0']).fit()
    got = np.array([
        pg.prior_info_['w_mu']['intercept']['qct'][0],
        pg.prior_info_['w_mu']['time']['qct'][0],
    ])
    np.testing.assert_allclose(got, np.asarray(res.params), rtol=1e-12, atol=1e-12)
    assert pg.prior_info_['new_target_init_diagnostics']['qct'][0]['status'] == 'fit'


def test_vague_new_target_priors_do_not_erase_soft_initialization():
    pg = PriorGenerator(
        targets=['lung','qct'], preds=['intercept','time'],
        shared_predictors=['age'])
    pg.new_target_init_mode_ = 'soft'
    pg.prior_info_['new_target_init_mode'] = 'soft'
    mm = _FakeBackbone()
    pg.set_model(mm)
    pg.set_data(_data(), 'id')
    pg.compute_prior_info()
    qct_init_before = pg.prior_info_['w_mu']['intercept']['qct'].copy()

    pg.apply_vague_new_target_priors(coef_sd=5.0)

    # New qCT hyperpriors are broad/zero-centered.
    assert pg.prior_info_['w_mu0']['qct']['intercept'] == 0.0
    assert pg.prior_info_['w_var0']['qct']['intercept'] == 25.0
    assert pg.prior_info_['w_mu0_shared']['qct']['age'] == 0.0
    assert pg.prior_info_['w_var0_shared']['qct']['age'] == 25.0
    assert pg.prior_info_['lambda_a0']['qct'] == 1.0
    assert pg.prior_info_['lambda_b0']['qct'] == 1.0
    # But responsibility-weighted per-trajectory initialization is preserved.
    np.testing.assert_allclose(
        pg.prior_info_['w_mu']['intercept']['qct'], qct_init_before,
        equal_nan=True)

    # Existing backbone hyperpriors are not replaced by vague qCT priors.
    expected_lung_intercept = 0.55 * (-1.0) + 0.45 * 1.0
    assert np.isclose(
        pg.prior_info_['w_mu0']['lung']['intercept'],
        expected_lung_intercept)
    assert np.isclose(pg.prior_info_['w_mu0_shared']['lung']['age'], 0.75)


def test_existing_target_uses_model_when_shared_predictors_are_present():
    pg = PriorGenerator(
        targets=['lung','qct'], preds=['intercept','time'],
        shared_predictors=['age'])
    mm = _FakeBackbone()
    pg.set_model(mm)
    pg.set_data(_data(), 'id')
    pg.compute_prior_info()

    # Regression on the synthetic data would not exactly reproduce these
    # source-model values; this therefore checks that the union of trajectory
    # and shared predictors is used when deciding whether the backbone can be
    # copied.
    np.testing.assert_allclose(
        pg.prior_info_['w_mu']['intercept']['lung'],
        np.array([-1.0, 1.0]))
    np.testing.assert_allclose(
        pg.prior_info_['w_mu']['time']['lung'],
        np.array([0.2, -0.3]))
    assert np.isclose(pg.prior_info_['w_mu0_shared']['lung']['age'], 0.75)
