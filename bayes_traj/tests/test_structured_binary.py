"""Regression tests for structured variational Bernoulli targets.

Run in the bayes_traj repository with: pytest -q tests/test_structured_binary.py
"""
import math
import numpy as np
import pandas as pd
import pytest
import torch
from bayes_traj.mult_dp_regression import MultDPRegression

DT = torch.float64


def new_model(k=2, targets=('lung', 'event'), predictors=('Intercept', 'time'),
              ranefs=True):
    m = len(predictors)
    d = len(targets)
    sig0 = {'lung': torch.tensor([[0.1]], dtype=DT)} if ranefs else None
    mask = np.array([True] + [False]*(m-1)) if ranefs else None
    return MultDPRegression(np.zeros((m,d)), np.ones((m,d))*3.0,
                             np.ones(d),np.ones(d),1.0,1.0,K=k,
                             Sig0=sig0,ranef_indices=mask)


def sample_data(groups=50, visits=3, seed=42):
    rg = np.random.default_rng(seed)
    grp = np.repeat(np.arange(groups),visits)
    cl = np.arange(groups) % 2
    clrow = np.repeat(cl,visits)
    time = np.tile(np.arange(visits,dtype=float),groups)
    rand = np.repeat(rg.normal(0,.15,groups),visits)
    lung = -0.9 + 1.8*clrow + .07*time + rand + rg.normal(0,.14, len(grp))
    e = rg.binomial(1, np.where(clrow==0,.15,.78)).astype(float)
    e[::11] = np.nan
    e2 = rg.binomial(1, np.where(clrow==0,.01,.45)).astype(float)
    e2[e!=1] = np.nan  # conditional second Bernoulli
    return pd.DataFrame(dict(id=grp,Intercept=np.ones(len(grp)),
                             time=time,lung=lung,event=e,event_ge2=e2))


def test_jj_lower_bound_is_tight_for_point_mass():
    # Bound must equal log Bernoulli probability for zero coefficient variance.
    eta=torch.tensor([-5.,-1.,0.,.7,4.5],dtype=DT)
    xi=torch.maximum(torch.abs(eta),torch.full_like(eta,1e-6))
    lam=MultDPRegression._binary_jj_lambda(xi)
    c=-torch.nn.functional.softplus(-xi)-xi/2+lam*xi**2
    for y in [0.,1.]:
        lower=(y-.5)*eta-lam*eta**2+c
        true=torch.nn.functional.logsigmoid((2*y-1)*eta)
        assert torch.allclose(lower,true,rtol=0,atol=2e-10)


def test_binary_full_gaussian_kl_matches_closed_form():
    mu=torch.tensor([.2,-.4],dtype=DT)
    cov=torch.tensor([[.4,.13],[.13,.7]],dtype=DT)
    mu0=torch.tensor([0.,.1],dtype=DT)
    var0=torch.tensor([2.,3.],dtype=DT)
    actual=MultDPRegression._normal_kl_full(mu,cov,mu0,var0)
    prior=torch.distributions.MultivariateNormal(mu0,torch.diag(var0))
    fitted=torch.distributions.MultivariateNormal(mu,cov)
    ref=torch.distributions.kl_divergence(fitted,prior)
    assert abs(actual-ref)<1e-12


def test_mixed_fit_and_external_binary_information():
    torch.manual_seed(16)
    np.random.seed(16)
    df=sample_data()
    mm=new_model()
    # Initialize Gaussian geometry at distinguishable class means.
    w_mu=np.zeros((2,2,2));w_mu[0,0,:]=[-.9,.9]
    w_var=np.ones((2,2,2))*.01
    # R corresponds to class 0/1 before binary updates
    cl=(np.arange(df.id.nunique())%2)
    r_group=np.column_stack([np.where(cl==0,.98,.02),np.where(cl==1,.98,.02)])
    r=np.repeat(r_group,3,axis=0)
    mm.fit(['lung','event'],['Intercept','time'],df,'id',iters=80,R=r,
           w_mu=w_mu,w_var=w_var,traj_probs=np.array([.5,.5]),
           target_traj_predictors={'lung':['Intercept','time'], 'event':['Intercept']},
           target_ranef_predictors={'lung':['Intercept'],'event':[]},
           freeze_target_names=['lung'],binary_target_names=['event'],
           ranef_factorization='structured',ranef_cov_mode='fixed',
           structured_tol_elbo_rel=1e-8,structured_min_iters=5,verbose=False)
    assert mm.target_type_=={0:'gaussian',1:'binary'}
    assert mm.get_structured_occupancy_diagnostics()['map_occupied_k']==2
    assert torch.all(mm.u_mu_[:,1,:,:]==0)
    assert torch.allclose(mm.w_mu_[0,0,:],torch.tensor([-.9,.9],dtype=DT))
    assert mm.w_mu_[0,1,1]>mm.w_mu_[0,1,0]
    assert all(h['delta_elbo']>-1e-6 for h in mm.inference_history_)
    # Held-out prediction can use binary target with missing Gaussian data.
    ext=df.iloc[:12].copy();ext['lung']=np.nan
    out=mm.infer_new_data(ext,gb_col='id',mode='strict',return_random_effects=False)
    assert out['R_group'].shape == (4,2)
    assert torch.isfinite(out['R_group']).all()
    assert torch.allclose(out['R_group'].sum(1),torch.ones(4,dtype=DT))


def test_conditional_ordinal_targets_and_gaussian_random_effects():
    torch.manual_seed(29);np.random.seed(29)
    df=sample_data(groups=36)
    mm=new_model(targets=('lung','event','event_ge2'))
    c=np.arange(df.id.nunique())%2
    gr=np.column_stack([np.where(c==0,.95,.05),np.where(c==1,.95,.05)])
    mm.fit(['lung','event','event_ge2'],['Intercept','time'],df,'id',
           iters=60,R=np.repeat(gr,3,axis=0),traj_probs=np.array([.5,.5]),
           target_traj_predictors={'lung':['Intercept','time'],
                                   'event':['Intercept'],
                                   'event_ge2':['Intercept']},
           target_ranef_predictors={'lung':['Intercept'],
                                    'event':[],'event_ge2':[]},
           binary_target_names=['event','event_ge2'],
           ranef_factorization='structured',ranef_cov_mode='fixed',
           structured_tol_elbo_rel=1e-7,structured_min_iters=7)
    assert mm.target_type_=={0:'gaussian',1:'binary',2:'binary'}
    assert torch.all(mm.u_mu_[:,1:,:,:]==0)
    assert len(mm.inference_history_)>0
    assert np.isfinite(mm.compute_structured_elbo())
    assert all(h['delta_elbo']>-1e-6 for h in mm.inference_history_)


def test_binary_random_effects_are_rejected():
    df=sample_data(groups=5)
    mm=new_model()
    with pytest.raises(NotImplementedError,match='cannot have random effects'):
        mm.fit(['lung','event'],['Intercept','time'],df,'id',iters=2,
               target_ranef_predictors={'lung':['Intercept'],'event':['Intercept']},
               binary_target_names=['event'],ranef_factorization='structured')


def test_forced_binary_rejects_invalid_observations():
    df=sample_data(groups=5)
    df.loc[0,'event']=2.0
    mm=new_model()
    with pytest.raises(ValueError, match='outside 0/1'):
        mm.fit(['lung','event'],['Intercept','time'],df,'id',iters=2,
               binary_target_names=['event'],
               target_ranef_predictors={'lung':['Intercept'],'event':[]},
               ranef_factorization='structured')


def test_binary_only_structured_without_random_effects():
    torch.manual_seed(31);np.random.seed(31)
    df=sample_data(groups=20)
    mm=new_model(k=2,targets=('event',),ranefs=False)
    mm.fit(['event'],['Intercept','time'],df,'id',iters=40,
           target_traj_predictors={'event':['Intercept']},
           binary_target_names=['event'],ranef_factorization='structured',
           ranef_cov_mode='fixed',structured_tol_elbo_rel=1e-7)
    assert mm.target_type_=={0:'binary'}
    assert np.isfinite(mm.compute_structured_elbo())
    assert all(x['delta_elbo']>-1e-6 for x in mm.inference_history_), [(x['iteration'],x['delta_elbo']) for x in mm.inference_history_ if x['delta_elbo']<=-1e-6][:10]
    ext=df[['id','Intercept','time','event']].iloc[:6].copy()
    r=mm.infer_new_data(ext,gb_col='id',mode='strict')
    assert r['R_group'].shape==(2,2)
    assert r['u_mu_marginal'].abs().sum() == 0


def test_binary_target_with_shared_covariate():
    torch.manual_seed(11);np.random.seed(11)
    rg=np.random.default_rng(19)
    n=70
    time=rg.normal(size=n)
    evt=rg.binomial(1,1/(1+np.exp(-(-.5+1.1*time)))).astype(float)
    df=pd.DataFrame({'id':np.arange(n),'Intercept':np.ones(n),
                     'time':time,'event':evt})
    mm=new_model(k=2,targets=('event',),ranefs=False)
    mm.fit(['event'],['Intercept','time'],df,'id',iters=100,
           target_traj_predictors={'event':['Intercept']},
           target_shared_predictors={'event':['time']},
           binary_target_names=['event'],ranef_factorization='structured',
           ranef_cov_mode='fixed',structured_tol_elbo_rel=1e-7)
    jj=np.where(np.asarray(mm.shared_indices_)==1)[0][0]
    assert mm.w_mu_shared_[jj,0]>0.2
    assert all(x['delta_elbo']>-1e-6 for x in mm.inference_history_), [(x['iteration'],x['delta_elbo']) for x in mm.inference_history_ if x['delta_elbo']<=-1e-6][:10]
