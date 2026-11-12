"""Regression test: structured mixed Gaussian/Bernoulli fit maintains two
occupied trajectories and uses binary evidence for subject assignment.

Run in the patched bayes_traj checkout:
    python -m pytest -q tests/test_structured_binary_two_occupied.py

Synthetic design intentionally uses seeded two-class Gaussian geometry, so this
is a regression test of mixed-likelihood inference, not a test of de novo DP
mixture discovery. Binary targets contain no random effects; FEV/FVC each retain
subject-specific intercept and slope random effects. No R01 data are used.
"""
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from bayes_traj.mult_dp_regression import MultDPRegression


def _data():
    rng = np.random.default_rng(164380)
    rows = []
    # 36 unmistakable Gaussian anchors in each trajectory plus 12 subjects
    # per trajectory with ambiguous Gaussian histories and informative events.
    labels = np.array([0] * 36 + [1] * 36 + [0] * 12 + [1] * 12)
    is_ambig = np.array([False] * 72 + [True] * 24)
    for i, (z, ambiguous) in enumerate(zip(labels, is_ambig)):
        # Random intercept/slope variation, shared across this subject's visits.
        u_fev = rng.normal(0, .11)
        u_fvc = rng.normal(0, .11)
        v_fev = rng.normal(0, .02)
        v_fvc = rng.normal(0, .02)
        for visit in range(4):
            t = (visit - 1.5) / 2
            if ambiguous:
                fev = 0.02 * t + rng.normal(0, .06)
                fvc = -0.02 * t + rng.normal(0, .06)
            else:
                fev = (-1.40 if z == 0 else 1.40) + 0.08*t + u_fev + v_fev*t + rng.normal(0, .12)
                fvc = (-1.05 if z == 0 else 1.05) + 0.05*t + u_fvc + v_fvc*t + rng.normal(0, .12)
            # Three-category representation: low, intermediate, high. The
            # binary head for >=2 is observed only when >=1 is true.
            if z == 0:
                ge1 = int(visit == (i % 4))
                ge2 = 0.0 if ge1 else np.nan
            else:
                ge1 = 1
                ge2 = float(visit != (i % 4))
            rows.append(dict(sid=f's{i:03d}', Intercept=1.0, time=t,
                             fev=fev, fvc=fvc, evt_ge1=float(ge1),
                             evt_ge2_cond=ge2))
    df = pd.DataFrame(rows)
    # Every subject has four measurements; the two class labels are set only
    # for assessing recovery, never passed to the model.
    return df, labels, is_ambig


def _fit(df, labels):
    torch.manual_seed(164380)
    np.random.seed(164380)
    m, d, k = 2, 4, 2
    mu0 = np.zeros((m, d))
    var0 = np.full((m, d), 2.5**2)
    # Imported, effectively frozen v311-like Gaussian geometry. The inference
    # engine still updates q(b_i|z_i) for intercept+slope per Gaussian target.
    coef = np.zeros((m, d, k))
    coef[0, 0, :] = [-1.40, 1.40]
    coef[0, 1, :] = [-1.05, 1.05]
    coef[1, 0, :] = [0.08, 0.08]
    coef[1, 1, :] = [0.05, 0.05]
    coef[0, 2, :] = [-1.0, 1.0]
    coef[0, 3, :] = [-1.0, 1.0]
    var = np.full((m, d, k), .25)
    var[:, :2, :] = .004
    # Initialize all 96 groups with nonzero probability on both components.
    # The Gaussian anchor groups identify the class labels and ensure both
    # components remain occupied rather than collapsing to one.
    r_group = np.full((len(labels), k), .5)
    for i in range(72):
        r_group[i, labels[i]] = .99
        r_group[i, 1-labels[i]] = .01
    r_row = np.repeat(r_group, 4, axis=0)
    precision = np.ones((d, k))
    precision[:2] = 50.0
    shape = np.ones((d, k))
    shape[:2] = 500.0
    rate = shape / precision
    mm = MultDPRegression(mu0, var0, np.ones(d), np.ones(d),
                           1.0, 1.0, K=k,
                           Sig0={'fev':torch.tensor([[.12,.0],[.0,.02]]),
                                 'fvc':torch.tensor([[.12,.0],[.0,.02]])},
                           ranef_indices=np.array([True,True]))
    mm.fit(target_names=['fev','fvc','evt_ge1','evt_ge2_cond'],
           predictor_names=['Intercept','time'],df=df, groupby='sid',
           iters=300, verbose=False, R=r_row, traj_probs=np.array([.5,.5]),
           v_a=np.array([48.,48.]), v_b=np.array([48.,1.]),
           w_mu=coef, w_var=var, lambda_a=shape, lambda_b=rate,
           freeze_target_names=['fev','fvc'],
           target_traj_predictors={'evt_ge1':['Intercept'],
                                   'evt_ge2_cond':['Intercept']},
           target_ranef_predictors={'evt_ge1':[], 'evt_ge2_cond':[]},
           ranef_factorization='structured',ranef_cov_mode='fixed',
           structured_tol_elbo_rel=1e-7,structured_min_iters=8)
    return mm, coef, shape, rate


def test_two_occupied_trajectories_binary_changes_memberships():
    df, labels, ambiguous = _data()
    model, gaussian_coef, gaussian_shape, gaussian_rate = _fit(df, labels)
    assert model.ranef_factorization_ == 'structured'
    assert model.get_structured_occupancy_diagnostics()['map_occupied_k'] == 2
    assert all(len(model._ranef_ids_for_target(d)) == 2 for d in (0,1))
    assert all(len(model._ranef_ids_for_target(d)) == 0 for d in (2,3))
    torch.testing.assert_close(model.w_mu_[:, :2, :],
                               torch.as_tensor(gaussian_coef[:, :2, :]),
                               rtol=0,atol=1e-12)
    torch.testing.assert_close(model.lambda_a_[:2,:],
                               torch.as_tensor(gaussian_shape[:2,:]),
                               rtol=0,atol=1e-12)
    torch.testing.assert_close(model.lambda_b_[:2,:],
                               torch.as_tensor(gaussian_rate[:2,:]),
                               rtol=0,atol=1e-12)
    assert torch.max(torch.abs(model.u_mu_[:, 2:, :, :])) < 1e-12
    r_fit = model._get_group_responsibilities().detach().numpy()
    np.testing.assert_allclose(r_fit.sum(axis=1),1,atol=1e-10)
    assert np.isfinite(model.compute_structured_elbo())
    assert np.all(np.isfinite(model.w_mu_[:,2:,:].detach().numpy()))

    # Within this test, training-data and inference-data groups are deliberately
    # the same: this is a mechanistic consistency check, NOT held-out validation.
    # Masking binary outcomes switches off only Bernoulli evidence while keeping
    # learned class-conditional coefficients / Gaussian geometry identical.
    masked = df.copy()
    masked[['evt_ge1','evt_ge2_cond']] = np.nan
    pred_full = model.infer_new_data(df,gb_col='sid',mode='strict')
    pred_no_events = model.infer_new_data(masked,gb_col='sid',mode='strict')
    full = pred_full['R_group'].detach().numpy()
    no_events = pred_no_events['R_group'].detach().numpy()
    np.testing.assert_allclose(full.sum(axis=1),1,atol=1e-10)
    np.testing.assert_allclose(no_events.sum(axis=1),1,atol=1e-10)
    amb_ids = np.flatnonzero(ambiguous)
    p_full_correct = full[amb_ids,labels[amb_ids]]
    p_no_events_correct = no_events[amb_ids,labels[amb_ids]]
    delta = float(np.mean(p_full_correct-p_no_events_correct))
    # This is the actual regression target: Bernoulli information must change
    # group posterior probabilities, not merely produce two occupied classes.
    assert delta > 0.15, f'Binary targets insufficiently changed ambiguous-class posteriors: {delta:.3f}'
    assert float(np.mean(p_full_correct)) > .75
    assert np.any(np.argmax(full,axis=1) != np.argmax(no_events,axis=1)), \
        'Expected some binary-induced MAP assignment switches'
    assert float(np.mean(np.argmax(full,axis=1) == labels)) > .85
    assert model.fit_complete_ and model.objective_converged_
    hist=model.inference_history_
    assert all(np.isfinite(h['elbo']) for h in hist)
    bad=[h['delta_elbo'] for h in hist if np.isfinite(h.get('delta_elbo',np.nan))
         and h['delta_elbo'] < -1e-7 * max(1,abs(h['elbo'] - h['delta_elbo']))]
    assert not bad, f'Material ELBO decreases: {bad[:4]}'
    print(f'\n2-trajectory PASS: occupied=2, MAP switches={np.sum(np.argmax(full,axis=1) != np.argmax(no_events,axis=1))}, '
          f'correct-class ambiguous posterior gain={delta:.3f}, '
          f'overall accuracy={np.mean(np.argmax(full,axis=1) == labels):.3f}')
