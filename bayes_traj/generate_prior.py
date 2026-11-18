#!/usr/bin/env python

from argparse import ArgumentParser
import torch
import pickle
import pandas as pd
import statsmodels.api as sm
import numpy as np
import copy, pdb
from bayes_traj.get_alpha_estimate import get_alpha_estimate
from provenance_tools.write_provenance_data import write_provenance_data

def check_covariance_matrix(covmat):
    # Check if the matrix is square
    if covmat.shape[0] != covmat.shape[1]:
        return False, "Matrix is not square"
    
    # Check if the matrix is symmetric
    if not torch.allclose(covmat, covmat.T):
        return False, "Matrix is not symmetric"
    
    # Check if the matrix is positive semi-definite
    eigenvalues = torch.linalg.eigvalsh(covmat)
    if not torch.all(eigenvalues >= 0):
        return False, "Matrix is not positive semi-definite"
    
    # Check if the diagonal elements are non-negative
    if not torch.all(torch.diag(covmat) >= 0):
        return False, "Matrix has negative diagonal elements"
    
    return True, "Matrix is a valid Gaussian covariance matrix"


class PriorGenerator:
    """
    """
    def __init__(self, targets, preds, ranefs=None, num_trajs=2,
                 min_num_trajs=None, max_num_trajs=None, alpha=None,
                 shared_predictors=None, binary_targets=None):
        """
        """
        assert np.issubdtype(type(num_trajs), np.integer) and \
            num_trajs > 0, "num_trajs not specified correctly"
        if min_num_trajs is not None:
            assert np.issubdtype(type(min_num_trajs), np.integer) and \
                min_num_trajs > 0, "min_num_trajs not specified correctly"
        if max_num_trajs is not None:
            assert np.issubdtype(type(max_num_trajs), np.integer) and \
                max_num_trajs > 0, "max_num_trajs not specified correctly"
        if min_num_trajs is not None and max_num_trajs is not None:
            assert min_num_trajs < max_num_trajs, \
                "Min num of trajs not less than mas num trajs"

        if min_num_trajs is not None and max_num_trajs is not None:
            self.min_num_trajs_ = min_num_trajs
            self.max_num_trajs_ = max_num_trajs
        else:
            self.min_num_trajs_ = num_trajs - 1
            self.max_num_trajs_ = num_trajs + 1
        
        self.targets_ = targets
        self.preds_ = preds
        self.binary_targets_ = set(binary_targets or [])
        if self.binary_targets_ - set(targets):
            raise ValueError('binary_targets contains targets not in targets')
        
        self.groupby_col_ = None # Refers to input data, not input model
        self.gb_ = None
        
        self.mm_ = None

        self.df_traj_model_ = None # Corresponds to model data
        self.df_traj_data_ = None # Input data with traj assignmentes computed
                                  # internally here
        self.df_data_ = None # Input data (no traj assignments assumed)
        
        self.D_ = len(targets)
        self.M_ = len(preds)
        self.K_ = None
        self.N_ = None

        self.estimate_ranef_covmat_ = False
        
        self.prior_info_ = {}
        self.prior_info_['w_mu0'] = {}
        self.prior_info_['w_var0'] = {}
        self.prior_info_['lambda_a0'] = {}
        self.prior_info_['lambda_b0'] = {}
        self.prior_info_['w_mu'] = None
        self.prior_info_['w_var'] = None
        self.prior_info_['lambda_a'] = None
        self.prior_info_['lambda_b'] = None
        self.prior_info_['v_a'] = None
        self.prior_info_['v_b'] = None
        self.prior_info_['traj_probs'] = None
        self.prior_info_['Sig0'] = None
        self.prior_info_['ranefs'] = None
        self.prior_info_['ranef_indices'] = None        
        self.prior_info_['w_mu0_shared'] = {}
        self.prior_info_['w_var0_shared'] = {}
        # Optional subject/group-level responsibility initialization copied
        # from an input model. This is deliberately stored separately from the
        # historical row-level ``R`` key so a prior remains portable to new
        # datasets unless the fitting command explicitly opts into using it.
        self.prior_info_['R_group'] = None
        self.prior_info_['R_group_ids'] = None
        self.prior_info_['R_groupby'] = None
        self.prior_info_['R_model_trajs'] = None
        self.prior_info_['R_storage_version'] = None
        self.prior_info_['binary_targets'] = sorted(self.binary_targets_)
        # Metadata for new-target initialization.  The default preserves the
        # historical hard-MAP initialization behavior; callers may opt into
        # responsibility-weighted initialization for targets absent from the
        # source model.
        self.new_target_init_mode_ = 'hard'
        self.prior_info_['new_target_init_mode'] = 'hard'
        self.prior_info_['new_target_init_diagnostics'] = {}
        self.prior_info_['vague_new_target_priors'] = False
        self.prior_info_['vague_new_target_coef_sd'] = None
        self.prior_info_['vague_new_target_lambda_a0'] = None
        self.prior_info_['vague_new_target_lambda_b0'] = None

        if shared_predictors is None:
            shared_predictors = []
        self.shared_predictors_ = list(shared_predictors)

        assert len(set(self.shared_predictors_)) == \
            len(self.shared_predictors_), \
            "Duplicate shared predictors specified"

        assert len(set(self.shared_predictors_).\
                   intersection(set(self.preds_))) == 0, \
            "Predictors cannot be both trajectory-specific and shared"
        
        self.prior_info_['shared_predictors'] = list(shared_predictors)
        
        # The following maps a predictor name to the covariance matrix index
        # location
        self.prior_info_['pred_to_ranef_index'] = {}

        if ranefs is not None:
            self.prior_info_['ranefs'] = []
            self.prior_info_['ranef_indices'] = np.zeros(len(preds), dtype=bool)
            inc = 0
            for ii, pp in enumerate(preds):
                if pp in ranefs:
                    self.prior_info_['ranefs'].append(pp)
                    self.prior_info_['ranef_indices'][ii] = True
                    self.prior_info_['pred_to_ranef_index'][pp] = inc
                    inc += 1
            Sig0 = {}
            for dd in self.targets_:
                Sig0[dd] = torch.eye(len(ranefs))
            self.prior_info_['Sig0'] = Sig0

        # The prior over the residual precision can get overwhelmed by the
        # data -- so much so that residual precision posteriors can wind up
        # in regimes that have near-zero mass in the prior. Given this, we
        # scale the prior params (essentially lowering the variance of the
        # prior) by an amount proportional to the number of subjects in the
        # data set. The following value is a heuristic and has worked in
        # practice.
        self.prec_prior_weight_ = 0.009

        if alpha is not None:
            self.prior_info_['alpha'] = alpha
        else:
            self.prior_info_['alpha'] = None
        
        for tt in targets:
            self.prior_info_['lambda_a0'][tt] = 1
            self.prior_info_['lambda_b0'][tt] = 1
            #self.prior_info_['lambda_a'][tt] = None
            #self.prior_info_['lambda_b'][tt] = None            
            
            self.prior_info_['w_mu0'][tt] = {}
            self.prior_info_['w_var0'][tt] = {}
            #self.prior_info_['w_mu'][tt] = {}
            #self.prior_info_['w_var'][tt] = {}
            self.prior_info_['w_mu0_shared'][tt] = {}
            self.prior_info_['w_var0_shared'][tt] = {}

            for pp in self.preds_:
                self.prior_info_['w_mu0'][tt][pp] = 0
                self.prior_info_['w_var0'][tt][pp] = 5

            for pp in self.shared_predictors_:
                self.prior_info_['w_mu0_shared'][tt][pp] = 0
                self.prior_info_['w_var0_shared'][tt][pp] = 1
                
                #self.prior_info_['w_mu'][tt][pp] = None
                #self.prior_info_['w_var'][tt][pp] = None

    def _get_model_target_index(self, target):
        return np.where(np.array(self.mm_.target_names_) == target)[0][0]

    def _get_model_pred_index(self, pred):
        return np.where(np.array(self.mm_.predictor_names_) == pred)[0][0]
    
    def _all_fixed_preds(self):
        return list(self.preds_) + list(self.shared_predictors_)                
                
    def _is_shared_pred(self, pred):
        return pred in self.shared_predictors_
                
    def set_model(self, mm, model_trajs=None):
        """Sets input model. Once set, a data frame corresponding to the model
        will be computed and set as well.

        Parameters
        ----------
        mm : MultDPRegression instance
            Input model

        model_trajs : array, optional
            Array of integers indicating which trajectories to use for creating
            the prior. If None, posterior-reportable trajectories are used for
            structured DP models; historical active trajectories are used
            otherwise.
        """
        self.mm_ = mm

        # The following are independent of the targets and predictors.
        self.K_ = mm.K_

        # In structured-DP models sig_trajs_ intentionally contains the entire
        # truncation and is not an occupancy estimate. If components are not
        # supplied explicitly, use posterior reportable/occupied components.
        if model_trajs is None:
            if hasattr(mm, 'get_reportable_trajectory_ids'):
                model_trajs = mm.get_reportable_trajectory_ids()
            else:
                sig = mm.sig_trajs_.detach().cpu().numpy() \
                    if torch.is_tensor(mm.sig_trajs_) else np.asarray(mm.sig_trajs_)
                model_trajs = np.where(sig)[0]
        self.model_trajs_ = np.asarray(model_trajs, dtype=int)
        if self.model_trajs_.size == 0:
            raise ValueError('No model trajectories selected for prior generation')

        raw_probs = np.asarray(self.mm_.get_traj_probs(), dtype=float)
        denom = np.sum(raw_probs[self.model_trajs_])
        if denom <= 0:
            raise ValueError('Selected model trajectories have zero posterior mass')
        self.prior_info_['traj_probs'] = np.zeros(self.K_)
        self.prior_info_['traj_probs'][self.model_trajs_] = \
            raw_probs[self.model_trajs_] / denom
            
        self.prior_info_['v_a'] = self.mm_.v_a_
        self.prior_info_['v_b'] = self.mm_.v_b_
    
        self.df_traj_model_ = mm.to_df()
        self.update_df_traj_data()

        df_traj_data_computed = self.update_df_traj_data()
        self.init_per_traj_params()
        
    def store_model_group_responsibilities(self):
        """Store ID-aligned group responsibilities from the input model.

        Responsibilities are stored once per model group in the same internal
        group order used by the fitted model, together with the corresponding
        group identifiers. Only ``model_trajs_`` are retained and each row is
        renormalized over those selected components. The stored matrix is an
        *initialization artifact*, not a portable population prior; callers must
        explicitly request its use when fitting the same subjects again.
        """
        if self.mm_ is None:
            raise ValueError('Cannot store model responsibilities without a model')

        mm = self.mm_
        if hasattr(mm, '_get_group_responsibilities'):
            rg = mm._get_group_responsibilities()
        else:
            # Historical fallback. Newer structured models should always use
            # _get_group_responsibilities(), which is robust to group-order
            # differences.
            first = np.asarray(mm.group_first_index_).astype(bool)
            rg = mm.R_[first, :]

        if torch.is_tensor(rg):
            rg = rg.detach().cpu().numpy()
        rg = np.asarray(rg, dtype=float)
        if rg.ndim != 2 or rg.shape[1] != int(mm.K_):
            raise ValueError('Model group-responsibility matrix has invalid shape')

        gb = getattr(mm, 'gb_', None)
        if gb is None:
            group_ids = np.arange(rg.shape[0], dtype=object)
            groupby_name = None
        else:
            try:
                group_ids = np.asarray(list(gb.groups.keys()), dtype=object)
            except Exception as exc:
                raise ValueError(
                    'Unable to recover fitted-model group identifiers') from exc
            groupby_name = getattr(gb, 'keys', None)
            if callable(groupby_name):
                try:
                    groupby_name = groupby_name()
                except Exception:
                    groupby_name = None
            if isinstance(groupby_name, (list, tuple)) and len(groupby_name) == 1:
                groupby_name = groupby_name[0]
            if not isinstance(groupby_name, str):
                groupby_name = None

        if len(group_ids) != rg.shape[0]:
            raise ValueError(
                'Model group identifiers are not aligned with group responsibilities')
        if pd.Index(group_ids).has_duplicates:
            raise ValueError('Model group identifiers are not unique')

        keep = np.zeros(int(mm.K_), dtype=bool)
        keep[np.asarray(self.model_trajs_, dtype=int)] = True
        rg_selected = np.zeros_like(rg, dtype=float)
        rg_selected[:, keep] = rg[:, keep]
        denom = rg_selected.sum(axis=1, keepdims=True)
        if np.any(~np.isfinite(denom)) or np.any(denom <= 0):
            raise ValueError(
                'At least one model group has zero/nonfinite responsibility '
                'over selected prior trajectories')
        rg_selected /= denom

        self.prior_info_['R_group'] = rg_selected
        self.prior_info_['R_group_ids'] = group_ids
        self.prior_info_['R_groupby'] = groupby_name
        self.prior_info_['R_model_trajs'] = \
            np.asarray(self.model_trajs_, dtype=int).copy()
        self.prior_info_['R_storage_version'] = 'group_aligned_v1'

    def set_data(self, df, groupby):
        """
        Parameters
        ----------
        df : pandas DataFrame
            Input data

        groupby : string
            Name of subject identifier column in dataframe
        """
        self.df_data_ = df
        self.N_ = df.shape[0]
        self.groupby_col_ = groupby
        if self.groupby_col_ is None:
            df_tmp = pd.DataFrame(index=range(self.N_))
            self.gb_ = df_tmp.groupby(df_tmp.index)
        else:
            self.gb_ = self.df_data_[[groupby]].groupby(groupby)
            
        df_traj_data_computed = self.update_df_traj_data()
        if df_traj_data_computed:
            self.init_per_traj_params()

    def init_per_traj_params(self):
        """Initializes per-trajectory param containers. 
        """
        self.prior_info_['lambda_a'] = {}
        self.prior_info_['lambda_b'] = {}
        self.prior_info_['w_mu'] = {}
        self.prior_info_['w_var'] = {}
        
        for m in self.preds_:            
            self.prior_info_['w_mu'][m] = {}
            self.prior_info_['w_var'][m] = {}

        for d in self.targets_:
            self.prior_info_['lambda_a'][d] = np.nan*np.ones(self.K_)
            self.prior_info_['lambda_b'][d] = np.nan*np.ones(self.K_)

            for m in self.preds_:
                self.prior_info_['w_mu'][m][d] = np.nan*np.ones(self.K_)
                self.prior_info_['w_var'][m][d] = np.nan*np.ones(self.K_) 
            
    def update_df_traj_data(self):
        """If possible, this function will update df_traj_data, which 
        corresponds to the input data (if specified) with trajectory assignments
        computed with an input model (if specified). 

        Returns
        -------
        compute_df_traj_data : bool
            True if df_traj_data has been computed. False otherwise.
        """
        compute_df_traj_data = False        
        if self.mm_ is not None and self.df_data_ is not None:
            if set(self.mm_.predictor_names_) <= set(self.df_data_.columns):
                for tt in self.mm_.target_names_:
                    if tt not in self.df_data_.columns:
                        self.df_data_[tt] = np.nan*np.ones(self.df_data_.shape)
                    else:
                        compute_df_traj_data = True
    
            if compute_df_traj_data:
                self.df_traj_data_ = \
                    self.mm_.augment_df_with_traj_info(self.df_data_,
                        self.groupby_col_)

        return compute_df_traj_data

    def _is_new_model_target(self, target):
        """Return True when ``target`` is absent from the source model."""
        return self.mm_ is not None and target not in self.mm_.target_names_

    def _selected_model_traj(self, traj):
        selected = getattr(self, 'model_trajs_', None)
        if selected is None:
            return True
        return int(traj) in set(np.asarray(selected, dtype=int).tolist())

    @staticmethod
    def _effective_sample_size(weights):
        weights = np.asarray(weights, dtype=float)
        weights = weights[np.isfinite(weights) & (weights > 0)]
        if weights.size == 0:
            return 0.0
        denom = np.sum(weights**2)
        if denom <= 0:
            return 0.0
        return float(np.sum(weights)**2 / denom)

    def _init_binary_target_from_df(self, target, traj, soft=False):
        """Robust logistic-intercept initialization for a new binary target.

        This initializes q(w), not its prior: the hyperprior is kept broad.
        Jeffreys smoothing prevents infinite logits for rare/separated events.
        Later variational logistic iterations learn all active predictors.
        """
        if not self._selected_model_traj(traj):
            return
        if self.df_traj_data_ is None:
            return
        vals = pd.to_numeric(self.df_traj_data_[target], errors='coerce').to_numpy()
        if soft:
            weights = pd.to_numeric(self.df_traj_data_[f'traj_{traj}'],
                                    errors='coerce').to_numpy(dtype=float)
        else:
            weights = (self.df_traj_data_['traj'].to_numpy() == traj).astype(float)
        valid = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
        if np.any(~np.isin(vals[valid], [0.0, 1.0])):
            raise ValueError(f'Binary target {target} has invalid values')
        w = weights[valid]
        n_eff = float(np.sum(w))
        n1 = float(np.sum(w * vals[valid]))
        self.prior_info_['new_target_init_diagnostics'].setdefault(target, {})[
            int(traj)] = {'status': 'binary_smoothed_intercept',
                          'n_obs': int(valid.sum()), 'weight_sum': n_eff,
                          'weighted_successes': n1,
                          'mode': 'soft' if soft else 'hard'}
        if n_eff == 0:
            return
        prob = (n1 + 0.5) / (n_eff + 1.0)
        logit = np.log(prob / (1.0 - prob))
        var = min(6.25, max(0.01, 1.0 / (
            (n_eff + 1.0) * prob * (1.0 - prob))))
        for pred in self.preds_:
            self.prior_info_['w_mu'][pred][target][traj] = 0.0
            self.prior_info_['w_var'][pred][target][traj] = 6.25
        intercept = next((p for p in self.preds_
                          if p.lower() == 'intercept'), None)
        if intercept is not None:
            self.prior_info_['w_mu'][intercept][target][traj] = logit
            self.prior_info_['w_var'][intercept][target][traj] = var
        self.prior_info_['lambda_a'][target][traj] = 1.0
        self.prior_info_['lambda_b'][target][traj] = 1.0

    def traj_prior_info_from_df_soft(self, target, traj):
        """Initialize a new target from soft source-model responsibilities.

        This routine sets *initial variational parameters* (``w_mu``, ``w_var``,
        ``lambda_a``, ``lambda_b``) for a target that is not present in the
        source model.  It does not set the corresponding prior hyperparameters
        ``w_mu0``/``w_var0`` or ``lambda_a0``/``lambda_b0``.

        The source responsibility for component ``traj`` is used as an
        observation weight.  Because group responsibilities are repeated over
        each group's rows, a subject contributes once per observed target visit,
        which is the appropriate observation-level weighting for a longitudinal
        target likelihood.
        """
        assert self.df_traj_data_ is not None, "df_traj_data_ is None"
        if target in self.binary_targets_:
            return self._init_binary_target_from_df(target, traj, soft=True)

        # Components that have zero prior population mass are deliberately left
        # uninitialized.  MultDPRegression.init_traj_params() will draw their
        # new-target parameters from the broad hyperprior, preserving their
        # ability to revive under structured DP inference without anchoring them
        # to numerically tiny source responsibilities.
        if not self._selected_model_traj(traj):
            return

        weight_col = f'traj_{int(traj)}'
        if weight_col not in self.df_traj_data_.columns:
            raise ValueError(
                f'Soft new-target initialization requested, but {weight_col} '
                'is absent from the model-augmented data')

        cols = [target] + list(self.preds_) + [weight_col]
        data = self.df_traj_data_[cols].copy()
        valid = np.isfinite(pd.to_numeric(data[target], errors='coerce').values)
        for pred in self.preds_:
            valid &= np.isfinite(pd.to_numeric(data[pred], errors='coerce').values)
        weights = pd.to_numeric(data[weight_col], errors='coerce').values.astype(float)
        valid &= np.isfinite(weights) & (weights > 0)

        n_obs = int(np.sum(valid))
        weight_sum = float(np.sum(weights[valid])) if n_obs else 0.0
        eff_n = self._effective_sample_size(weights[valid]) if n_obs else 0.0
        diag = {
            'n_obs': n_obs,
            'weight_sum': weight_sum,
            'effective_n': eff_n,
            'weight_column': weight_col,
            'status': 'not_fit',
        }
        self.prior_info_['new_target_init_diagnostics'].\
            setdefault(target, {})[int(traj)] = diag

        if n_obs == 0 or weight_sum <= 0:
            diag['status'] = 'no_weighted_observations'
            return

        y = data.loc[valid, target].astype(float)
        x = data.loc[valid, self.preds_].astype(float)
        w = weights[valid]

        # WLS uses the soft trajectory responsibility as the likelihood weight.
        # statsmodels uses a pseudo-inverse for rank-deficient designs, which is
        # useful for targets such as P1-only RV sphericity where time terms may
        # contain no information.  We record rank explicitly for QC.
        res_tmp = sm.WLS(y, x, weights=w, missing='drop').fit()
        try:
            robust = res_tmp.get_robustcov_results(cov_type='HC0')
            bse = np.asarray(robust.bse, dtype=float)
        except Exception:
            bse = np.asarray(res_tmp.bse, dtype=float)

        params = np.asarray(res_tmp.params, dtype=float)
        rank = int(np.linalg.matrix_rank(np.asarray(x, dtype=float)))
        diag['design_rank'] = rank
        diag['num_predictors'] = int(len(self.preds_))

        for i, m in enumerate(self.preds_):
            if i < params.size and np.isfinite(params[i]):
                self.prior_info_['w_mu'][m][target][traj] = params[i]
            if i < bse.size and np.isfinite(bse[i]):
                # This variance is only an initialization of q(w), not the
                # coefficient prior variance.  Keep a tiny positive floor so a
                # rank-deficient zero-information column does not start at an
                # exactly degenerate variance.
                self.prior_info_['w_var'][m][target][traj] = \
                    max(float(bse[i]**2), 1e-8)

        resid = np.asarray(res_tmp.resid, dtype=float)
        finite_resid = np.isfinite(resid) & np.isfinite(w) & (w > 0)
        if np.any(finite_resid):
            ww = w[finite_resid]
            rr = resid[finite_resid]
            resid_var = float(np.sum(ww * rr**2) / np.sum(ww))
            resid_var = max(resid_var, 1e-8)
            gamma_mean = 1.0 / resid_var
            gamma_var = 0.005  # historical initialization heuristic
            self.prior_info_['lambda_b'][target][traj] = gamma_mean/gamma_var
            self.prior_info_['lambda_a'][target][traj] = gamma_mean**2/gamma_var
            diag['weighted_residual_variance'] = resid_var

        diag['status'] = 'fit'

    def apply_vague_new_target_priors(self, coef_sd=5.0,
                                      lambda_a0=1.0, lambda_b0=1.0):
        """Reset hyperpriors for source-model-absent continuous targets.

        Intended for standardized new targets.  Initialization parameters may
        still be informed by soft trajectory responsibilities; these hyperpriors
        remain deliberately broad and centered at zero.
        """
        if self.mm_ is None:
            raise ValueError('Vague new-target priors require a source model')
        if coef_sd <= 0 or lambda_a0 <= 0 or lambda_b0 <= 0:
            raise ValueError('Vague-prior scale/precision parameters must be positive')

        new_targets = [t for t in self.targets_ if t not in self.mm_.target_names_]
        for target in new_targets:
            if target in self.binary_targets_:
                # New binary targets already have broad logistic coefficient
                # priors and no residual Gamma precision to regularize.
                continue
            self.prior_info_['lambda_a0'][target] = float(lambda_a0)
            self.prior_info_['lambda_b0'][target] = float(lambda_b0)
            for pred in self.preds_:
                self.prior_info_['w_mu0'][target][pred] = 0.0
                self.prior_info_['w_var0'][target][pred] = float(coef_sd)**2
            for pred in self.shared_predictors_:
                self.prior_info_['w_mu0_shared'][target][pred] = 0.0
                self.prior_info_['w_var0_shared'][target][pred] = float(coef_sd)**2

        self.prior_info_['vague_new_target_priors'] = True
        self.prior_info_['vague_new_target_coef_sd'] = float(coef_sd)
        self.prior_info_['vague_new_target_lambda_a0'] = float(lambda_a0)
        self.prior_info_['vague_new_target_lambda_b0'] = float(lambda_b0)

    def traj_prior_info_from_df(self, target, traj):
        """This function will compute prior information (w_mu, w_var, 
        lambda_a, lambda_b) for a specific trajectory based on data in the 
        df_traj_data_ class member variable. The procedure is to perform linear
        regression on the data and to use the estimated predictor coefficients,
        standard errors, and residual information to set the desired quantities.

        Paramters
        ---------
        target : string
            Name of target variable for which to compute prior information.

        traj : int
            Prior information will be computed for those data instances 
            belonging to this trajectory.
      
        """
        assert self.df_traj_data_ is not None, "df_traj_data_ is None"

        if self.new_target_init_mode_ == 'soft' and \
           self._is_new_model_target(target):
            return self.traj_prior_info_from_df_soft(target, traj)

        if target in self.binary_targets_ and self._is_new_model_target(target):
            return self._init_binary_target_from_df(target, traj, soft=False)

        indices = self.df_traj_data_['traj'].values == traj

        # What is the minimum number of points needed for regression?
        if np.sum(indices) == 0:
            return
        
        target_index = np.where(np.array(self.targets_) == target)[0][0]
        
        res_tmp = sm.OLS(self.df_traj_data_[indices][target],
                         self.df_traj_data_[indices][self.preds_],
                         missing='drop').fit()

        for (i, m) in enumerate(self.preds_):
            self.prior_info_['w_mu'][m][target][traj] = \
                res_tmp.params.values[i]
            self.prior_info_['w_var'][m][target][traj] = \
                res_tmp.HC0_se.values[i]**2

        gamma_mean = 1/np.var(res_tmp.resid.values)
        gamma_var = 0.005 # Heuristic

        self.prior_info_['lambda_b'][target][traj] = gamma_mean/gamma_var
        self.prior_info_['lambda_a'][target][traj] = gamma_mean**2/gamma_var
        
    def traj_prior_info_from_model(self, target, traj):
        """This function will retrieve prior information (w_mu, w_var, 
        lambda_a, lambda_b) for a specific trajectory based on a previously fit
        model. Assumes that the model predictors and the predictors for which 
        to compute priors are the same. Also assumes that 'target' is in the
        model.

        Paramters
        ---------
        target : string
            Name of target variable for which to get prior information.

        traj : int
            Prior information will be retrieved for those data instances 
            belonging to this trajectory.    
        """
        assert self.mm_ is not None, \
            "Trying to set prior info from model, but no model specified"

        expected_preds = set(self.preds_).union(set(self.shared_predictors_))
        assert expected_preds == set(self.mm_.predictor_names_), \
            "Predictor name mismatch"
        
        target_index = \
            np.where(np.array(self.mm_.target_names_) == target)[0][0]

        self.prior_info_['lambda_a'][target][traj] = \
            self.mm_.lambda_a_[target_index][traj]
        self.prior_info_['lambda_b'][target][traj] = \
            self.mm_.lambda_b_[target_index][traj]
        
        for m in self.preds_:
            pred_index = \
                np.where(np.array(self.mm_.predictor_names_) == m)[0][0]

            self.prior_info_['w_mu'][m][target][traj] = \
                self.mm_.w_mu_[pred_index, target_index, traj]
            self.prior_info_['w_var'][m][target][traj] = \
                self.mm_.w_var_[pred_index, target_index, traj]
            
        if self.prior_info_['ranefs'] is not None and \
           self.estimate_ranef_covmat_:
            # Preserve any default/new-target covariance entries while
            # replacing source-model targets with the fitted structured D.
            # This is important when augmenting an existing model with sparse
            # new targets whose random effects are disabled downstream.
            model_sig0 = self.ranef_covmat_from_model(
                self.mm_, self.prior_info_['ranefs'])
            if self.prior_info_.get('Sig0') is None:
                self.prior_info_['Sig0'] = {}
            self.prior_info_['Sig0'].update(model_sig0)
        
    def prior_info_from_df_gaussians(self, target):
        """Computes w_mu0, w_var0, lambda_a0, lambda_b0

        Parameters
        ----------
        target : string
            Name of target variable for which to compute prior information
        """
        # If w_mu, w_var, lambda_a, and lambda_b have been set, then we can
        # derive overall prior info from these. Otherwise, we will get prior
        # info from the data alone.
        # TODO
        
        # Per-traj prior info has not been set:
        all_preds = self._all_fixed_preds()
        res_tmp = sm.OLS(self.df_data_[target],
                         self.df_data_[all_preds], missing='drop').fit()

        num_trajs = np.array([self.min_num_trajs_, self.max_num_trajs_])

        # 'precs' will be a 2D vector expressing high and low estimates for the
        # mean precision (assuming a range of possible trajectory subgroups). From
        # this, we will estimate a variance for the gamma distribution wide enough
        # to cover these high and low estimates.
        precs = num_trajs/np.var(res_tmp.resid.values)
        gamma_mean = np.mean(precs)
        gamma_var = ((np.max(precs) - np.min(precs))/4)**2

        # The prior over the residual precision can get overwhelmed by the
        # data -- so much so that residual precision posteriors can wind up
        # in regimes that have near-zero mass in the prior. Given this, we
        # scale the prior params (essentially lowering the variance of the
        # prior) by an amount proportional to the number of subjects in the
        # data set. The following value is a heuristic and has worked in
        # practice.
        self.prior_info_['lambda_b0'][target] = (gamma_mean/gamma_var)*\
            self.prec_prior_weight_*(self.gb_.ngroups \
                                     if self.gb_ is not None else self.N_)
        self.prior_info_['lambda_a0'][target] = (gamma_mean**2/gamma_var)*\
            self.prec_prior_weight_*(self.gb_.ngroups \
                                     if self.gb_ is not None else self.N_)

        # Use a fudge factor to arrive at a reasonable value for w_var0 values. This
        # value has been empirically established and appears to give reasonable
        # results in practice. w_var0 will be estimated based on the sample size,
        # SEs from the regression, and the fudge factor.
        fudge_factor = 0.005 
        vars = fudge_factor*self.df_data_.shape[0]*res_tmp.HC0_se.values**2 

        for (i, m) in enumerate(all_preds):
            if self._is_shared_pred(m):
                self.prior_info_['w_mu0_shared'][target][m] = \
                    res_tmp.params.values[i]
                self.prior_info_['w_var0_shared'][target][m] = vars[i]
            else:
                self.prior_info_['w_mu0'][target][m] = res_tmp.params.values[i]
                self.prior_info_['w_var0'][target][m] = vars[i]

        if self.prior_info_['ranefs'] is not None and \
           self.estimate_ranef_covmat_:
            # When augmenting a fitted model with a new target, do not let
            # sparse new-target data overwrite the fitted random-effect
            # covariance D copied from the source model. New targets retain
            # their default Sig0 entry (and may disable random effects via the
            # target-specific mask in bayes_traj_main). Data-only prior
            # generation retains the historical covariance-estimation path.
            is_new_model_target = (
                self.mm_ is not None and target not in self.mm_.target_names_)
            if not is_new_model_target:
                data_sig0 = self.ranef_covmat_from_df(
                    self.df_data_, self.prior_info_['ranefs'])
                if self.prior_info_.get('Sig0') is None:
                    self.prior_info_['Sig0'] = {}
                self.prior_info_['Sig0'].update(data_sig0)
    
    def prior_info_from_model(self, target):
        """
        """
        assert target in self.mm_.target_names_, \
            "Specified target is not among model targets"

        model_preds = set(self.mm_.predictor_names_)
        expected_preds = set(self.preds_).union(set(self.shared_predictors_))

        assert expected_preds == model_preds, \
            "Specified preds + shared preds differ from model preds"
        
        target_index = np.where(np.array(self.mm_.target_names_) == \
                                target)[0][0]

        if torch.is_tensor(self.mm_.w_mu_):
            w_mu = self.mm_.w_mu_.numpy()
            w_var = self.mm_.w_var_.numpy()            
        else:
            w_mu = self.mm_.w_mu_
            w_var = self.mm_.w_var_            

        selected = getattr(self, 'model_trajs_', None)
        if selected is None:
            selected = self.mm_.get_reportable_trajectory_ids() \
                if hasattr(self.mm_, 'get_reportable_trajectory_ids') \
                else np.where(np.asarray(self.mm_.sig_trajs_))[0]
        sig_trajs = np.zeros(self.K_, dtype=bool)
        sig_trajs[np.asarray(selected, dtype=int)] = True

        probs = self.prior_info_['traj_probs']
        for m in self.preds_:
            pred_index = \
                np.where(np.array(self.mm_.predictor_names_) == m)[0][0]

            # w_mu0 is a weighted combination of the trajectory means
            self.prior_info_['w_mu0'][target][m] = \
                np.dot(probs, w_mu[pred_index, target_index, :])

            if np.sum(sig_trajs) > 1:
                # Normally, the variance of a r.v. that is the sum of other
                # normally distributed r.v.s has a variance equal to a weighted
                # sum of the constituent r.v.s (where the weight is squared).
                # Howver, it is known that variational inference underestimates
                # variances. Therefore, if we set w_var0 to the weighted sum of
                # the variances, it too would be underestimated. Instead, we
                # heuristically compute w_var0 by considering the max distance
                # between the w_mu0 and each trajectory mean. We assume that the
                # mean +/- 2.5*sig will cover each of the observed trajectory
                # values.
                self.prior_info_['w_var0'][target][m] = \
                    (np.max(np.abs(w_mu[pred_index, target_index, sig_trajs] - \
                                self.prior_info_['w_mu0'][target][m]))/2.5)**2
            else:
                # If we're here, there is only 1 trajectory 
                self.prior_info_['w_var0'][target][m] = \
                    w_var[pred_index, target_index, sig_trajs][0]

        if len(self.shared_predictors_) > 0:
            if torch.is_tensor(self.mm_.w_mu_shared_):
                w_mu_shared = self.mm_.w_mu_shared_.numpy()
                w_var_shared = self.mm_.w_var_shared_.numpy()
            else:
                w_mu_shared = self.mm_.w_mu_shared_
                w_var_shared = self.mm_.w_var_shared_

            for pred in self.shared_predictors_:
                pred_index = \
                    np.where(np.array(self.shared_predictors_) == pred)[0][0]

                self.prior_info_['w_mu0_shared'][target][pred] = \
                    w_mu_shared[pred_index, target_index]

                self.prior_info_['w_var0_shared'][target][pred] = \
                    w_var_shared[pred_index, target_index]
                
        if torch.is_tensor(self.mm_.lambda_a_):
            lambda_a = self.mm_.lambda_a_.numpy()
            lambda_b = self.mm_.lambda_b_.numpy()
        else:
            lambda_a = self.mm_.lambda_a_
            lambda_b = self.mm_.lambda_b_
            
        if np.sum(sig_trajs) > 1:
            gamma_mean = 0
            gamma_var = 0

            gamma_means = lambda_a[target_index]/lambda_b[target_index]
            gamma_mean = np.dot(probs, gamma_means)
            # See argument above about estimating variances
            gamma_var = \
                (np.max(np.abs(gamma_means[np.where(sig_trajs)[0]] - \
                               gamma_mean))/2.5)**2
            if gamma_var > 0:
                self.prior_info_['lambda_b0'][target] = gamma_mean/gamma_var
                self.prior_info_['lambda_a0'][target] = gamma_mean**2/gamma_var
            else:
                # If we're here, all trajectories have the exact same residual
                # variance, so gamma_var = 0. In this case, we can just set the
                # prior to be equal to the residual variance of any one
                # trajectory (as they are all the same)
                self.prior_info_['lambda_b0'][target] = \
                    lambda_b[target_index][0]
                self.prior_info_['lambda_a0'][target] = \
                    lambda_a[target_index][0]
        else:
            # If we're here, there is only one trajectory
            self.prior_info_['lambda_a0'][target] = \
                lambda_a[target_index][sig_trajs][0]
            self.prior_info_['lambda_b0'][target] = \
                lambda_b[target_index][sig_trajs][0]

    def ranef_covmat_from_model(self, mm, ranefs):
        """Return/estimate a random-effect covariance prior from a fitted model.

        Corrected structured models carry a fitted population covariance ``D``;
        use it directly. Historical models retain the residual/OLS heuristic.
        """
        if getattr(mm, 'ranef_factorization_', 'mean_field') == 'structured' and \
           hasattr(mm, '_get_structured_ranef_cov'):
            return {
                tt: mm._get_structured_ranef_cov(tt).clone().detach()
                for tt in mm.target_names_
            }

        Sig0 = {}
        for dd, tt in enumerate(mm.target_names_):
            resids_tmp = torch.zeros(mm.N_)
            traj_ids = mm.get_reportable_trajectory_ids() \
                if hasattr(mm, 'get_reportable_trajectory_ids') \
                else np.where(mm.sig_trajs_)[0]
            for kk in traj_ids:        
                resids_tmp += mm.R_[:, kk]*\
                    np.dot(mm.X_, mm.w_mu_[:, dd, kk])

            params_tmp = []
            for (ii, jj) in mm.gb_.groups.items():
                if jj.shape[0] > len(ranefs):
                    params_tmp.append(sm.OLS(\
                        resids_tmp[jj].numpy(), \
                        mm.X_[jj, :][:, self.prior_info_['ranef_indices']].\
                                             numpy()).fit().params)

            if len(params_tmp) == 0:
                raise ValueError("Insufficient data to esimate cov matrix")

            params_tmp_tensor = torch.from_numpy(np.array(params_tmp)).T

            # Ensure the tensor is at least 2D
            if params_tmp_tensor.dim() == 1:
                params_tmp_tensor = params_tmp_tensor.unsqueeze(0)
                
            if np.array(params_tmp).T.shape[1] > len(ranefs):
                if params_tmp_tensor.dim() == 1 or \
                   params_tmp_tensor.shape[0] == 1:
                    cov_matrix = torch.var(params_tmp_tensor, unbiased=True).\
                        unsqueeze(0).unsqueeze(1)
                else:
                    cov_matrix = torch.cov(params_tmp_tensor)                
                Sig0[tt] = cov_matrix
            else:
                Sig0[tt] = torch.eye(len(ranefs))

            is_valid, msg = check_covariance_matrix(Sig0[tt])
            assert is_valid, msg
                
        return Sig0

    def ranef_covmat_from_df(self, df, ranefs):
        """Computes estimate of random effects covariance matrix given input
        model. The procedure is to compute residuals using all predictors and
        then to perform OLS regression on the residuals using only the ranef
        predictors. The regression is done for each individual, and the 
        regression parameters are tallied. The covariance matrix is computed 
        from these tallied parameters
        """
        gb = df.groupby('sid')
            
        Sig0 = {}
        for dd, tt in enumerate(self.targets_):
            resids_tmp = \
                sm.OLS(df[tt], df[self.preds_].values).fit().resid.values
    
            params_tmp = []
            for (ii, jj) in gb.groups.items():
                if jj.shape[0] > len(ranefs):
                    params_tmp.append(sm.OLS(resids_tmp[jj], \
                        df[self.preds_].values[jj, :][:,
                        self.prior_info_['ranef_indices']]).fit().params)
    
            if len(params_tmp) == 0:
                raise ValueError("Insufficient data to esimate cov matrix")
    
            if np.array(params_tmp).T.shape[1] > len(ranefs):
                Sig0[tt] = torch.cov(torch.from_numpy(np.array(params_tmp)).T)
            else:
                Sig0[tt] = torch.eye(len(self.prior_info_['ranefs']))

            is_valid, msg = check_covariance_matrix(Sig0[tt])
            assert is_valid, msg
                
        return Sig0
    
    def compute_prior_info(self):
        """
        """
        #prior_info_from_model
        #prior_info_from_df
        #traj_prior_info_from_model
        #traj_prior_info_from_df
        assert self.mm_ is not None or self.df_data_ is not None, \
            "Cannot compute prior info without data or a model"
        
        for tt in self.targets_:
            if self.mm_ is not None:
                model_pred_set = set(self.preds_).union(set(self.shared_predictors_))
                if model_pred_set == set(self.mm_.predictor_names_):
                    if tt in self.mm_.target_names_:
                        self.prior_info_from_model(tt)
                        for kk in range(self.K_):
                            self.traj_prior_info_from_model(tt, kk)
                    elif self.df_data_ is not None:
                        self.prior_info_from_df(tt)
                        if self.df_traj_data_ is not None:
                            for kk in range(self.K_):
                                self.traj_prior_info_from_df(tt, kk)
                    else:
                        raise RuntimeError('{} is not in model'.format(tt))    
                else:
                    # Model is defined, but predictors differ. In this case,
                    # everything is retrieved from data
                    if self.df_data_ is not None:
                        self.prior_info_from_df(tt)
                        if self.df_traj_data_ is not None:
                            for kk in range(self.K_):
                                self.traj_prior_info_from_df(tt, kk)
            else:
                # No model, but we have data. Because we have no model, we also
                # won't have df_traj_data_, so we won't be able to get per-traj
                # information
                self.prior_info_from_df(tt)

        # Get an estimate for alpha:
        if self.df_data_ is not None:
            if self.groupby_col_ is not None:
                num_individuals = \
                    self.df_data_.groupby(self.groupby_col_).ngroups
            else:
                num_individuals = self.df_data_.shape[0]

            num_expected_trajs = (self.min_num_trajs_ + \
                                  self.max_num_trajs_)/2
            
            self.prior_info_['alpha'] = get_alpha_estimate(num_individuals,
                                                           num_expected_trajs)
        elif self.mm_ is not None:    
            self.prior_info_['alpha'] = self.mm_.alpha_
            
    def prior_info_from_df_binary(self, target):
        """
        """
        self.prior_info_['lambda_b0'][target] = None
        self.prior_info_['lambda_a0'][target] = None
     
        res_tmp = sm.Logit(self.df_data_[target], self.df_data_[self.preds_],
                           missing='drop').fit()
    
        samples = np.random.multivariate_normal(res_tmp.params.values,
            res_tmp.cov_params().values, 10000)

        for (i, m) in enumerate(self.preds_):
            self.prior_info_['w_mu0'][target][m] = np.mean(samples, 0)[i]
            self.prior_info_['w_var0'][target][m] = np.var(samples, 0)[i]

    def prior_info_from_df(self, target):
        """Select new-target hyperpriors by likelihood family."""
        if target in self.binary_targets_:
            vals = pd.to_numeric(self.df_data_[target], errors='coerce').dropna().values
            if vals.size and not set(np.unique(vals)).issubset({0.0, 1.0}):
                raise ValueError(f'Binary target {target} must contain only 0/1/NaN')
            # Default prior for a new target, not a plug-in logistic regression
            # fit to the same outcomes: use vague Normal(0, 2.5**2).
            self.prior_info_['lambda_a0'][target] = 1.0
            self.prior_info_['lambda_b0'][target] = 1.0
            for pred in self.preds_:
                self.prior_info_['w_mu0'][target][pred] = 0.0
                self.prior_info_['w_var0'][target][pred] = 6.25
            for pred in self.shared_predictors_:
                self.prior_info_['w_mu0_shared'][target][pred] = 0.0
                self.prior_info_['w_var0_shared'][target][pred] = 6.25
            return
        nonnan_ids = ~np.isnan(self.df_data_[target].values)
        if set(self.df_data_[target].values[nonnan_ids]).issubset({1.0, 0.0}):
            self.prior_info_from_df_binary(target)
        else:
            self.prior_info_from_df_gaussians(target)
            
#-------------------------               
# END OF CLASS DEFINITION
#-------------------------        

def main():        
    desc = """Generates a pickled file containing Bayesian trajectory prior 
    information"""
    
    parser = ArgumentParser(description=desc)
    parser.add_argument('--preds', help='Comma-separated list of predictor names',
        dest='preds', type=str, default=None)
    parser.add_argument('--shared_preds',
        help='Comma-separated list of predictors to model as shared fixed \
        effects across trajectories for continuous targets', type=str,
        default=None)
    parser.add_argument('--targets', help='Comma-separated list of target names',
        dest='targets', type=str, default=None)
    parser.add_argument('--binary_targets', default=None,
        help='Comma-separated 0/1/NaN target names. New binary targets get '
             'broad Normal coefficient priors and smoothed intercept initialization.')
    parser.add_argument('--out_file', help='Output (pickle) file that will \
        contain the prior', dest='out_file', type=str, default=None)
    parser.add_argument('--tar_resid', help='Use this flag to specify the residual \
        precision mean and variance for the corresponding target value. Specify as \
        a comma-separated tuple: target_name,mean,var. Note that precision is the \
        inverse of the variance. Only applies to continuous targets', type=str,
        default=None, action='append', nargs='+')
    parser.add_argument('--coef', help='Coefficient prior for a specified \
        target and predictor. Specify as a comma-separated tuple: \
        target_name,predictor_name,mean,std', type=str,
        default=None, action='append', nargs='+')
    parser.add_argument('--coef_std', help='Coefficient prior standard deviation \
        for a specified target and predictor. Specify as a comma-separated tuple: \
        target_name,predictor_name,std', type=str, default=None,
        action='append', nargs='+')
    parser.add_argument('--in_data', help='If a data file is specified, it will be \
        read in and used to set reasonable prior values using regression. It \
        is assumed that the file contains data columns with names corresponding \
        to the predictor and target names specified on the command line.',
        type=str, default=None)
    parser.add_argument('--ranefs', help='Comma-separated list of predictors \
        for which to consider random effects (must be a subset of preds)',
        type=str, default=None)
    parser.add_argument('--ranef', help='Variance or covariance prior for \
        specified random effect. Specify as a comma-separated tuple: \
        target_name,predictor_name,variance or target,predictor_name1,\
        predictor_name2,covariance. By default, variances will be 1 and \
        covariances will be 0.',
        type=str, default=None, action='append', nargs='+')
    parser.add_argument('--est_ranefs', help='This flag will estimate the \
        random effect covariance matrix from the input data or model. Note that \
        this procedure may take several minutes. If random effects are not \
        specified (using the --ranefs flag) this flag will have no effect. \
        Note that by default, random effect covariance matrices will be set to \
        the identify matrix.',
        action="store_true")
    parser.add_argument('--num_trajs', help='Estimate of the number of \
        trajectories expected in the data set. Can be specified as a single \
        value or as a dash-separated range, such as 4-6. If a single value is \
        specified, a range will be assumed to be 1 to (2*num_trajs-1)',
        type=str, default='3')
    parser.add_argument('--model', help='Pickled bayes_traj model that \
        has been fit to data and from which information will be extracted to \
        produce an updated prior file', type=str, default=None)
    parser.add_argument('--model_trajs', help='Comma-separated list of integers \
        indicating which trajectories to use from the specified model. If a model \
        is not specified, the values specified with this flag will be ignored. If \
        a model is specified, and specific trajectories are not specified with \
        this flag, posterior-reportable trajectories will be used for structured \
        DP models (historical active trajectories otherwise).', default=None)
    parser.add_argument('--store_model_R', action='store_true',
        help='When --model is supplied, store one posterior responsibility '
             'vector per fitted-model group together with its group ID. The '
             'stored initialization is ignored by bayes_traj_main unless '
             '--use_prior_R is explicitly supplied, so the same prior can be '
             'reused on a new dataset.')
    parser.add_argument('--new_target_init', choices=['hard', 'soft'],
        default='hard',
        help='Initialization for targets absent from --model when --in_data is '
             'also supplied. hard preserves historical MAP-class OLS; soft '
             'uses source-model trajectory responsibilities as WLS weights. '
             'This changes initialization only, not the coefficient priors.')
    parser.add_argument('--vague_new_target_priors', action='store_true',
        help='For continuous targets absent from --model, reset coefficient '
             'hyperpriors to zero mean with a broad common SD and residual '
             'precision to Gamma(1,1). Intended for standardized new targets. '
             'Soft/data-informed trajectory initialization is retained.')
    parser.add_argument('--vague_new_target_coef_sd', type=float, default=5.0,
        help='Coefficient prior SD used with --vague_new_target_priors '
             '(default 5.0; variance 25).')
    parser.add_argument('--groupby', help='Column name in input data file \
        indicating those data instances that must be in the same trajectory. This \
        is typically a subject identifier (e.g. in the case of a longitudinal data \
        set).', dest='groupby', metavar='<string>', default=None)
    parser.add_argument('--alpha', help='Dirichlet process scaling parameter. \
        Higher values indicate belief that more trajectoreis are present. \
        Must be a positive real value if specified.', dest='alpha', \
        type=float, metavar=float, default=None)
    
    op = parser.parse_args()
    
    preds = op.preds.split(',')
    targets = op.targets.split(',')
    binary_targets = [] if op.binary_targets is None else [
        x.strip() for x in op.binary_targets.split(',') if x.strip()]
    if len(binary_targets) != len(set(binary_targets)):
        raise ValueError('Duplicate binary target names')

    shared_predictors = []
    if op.shared_preds is not None:
        shared_predictors = op.shared_preds.split(',')
    
    ranefs = None
    if op.ranefs is not None:
        ranefs = op.ranefs.split(',')
        for rr in ranefs:
            assert rr in preds, "Specified random effect not among predictors"
        
    if op.alpha is not None:
        assert op.alpha > 0, \
            "alpha  must be a positive real value"
        
    pg = PriorGenerator(targets, preds, ranefs, alpha=op.alpha,
                         shared_predictors=shared_predictors,
                         binary_targets=binary_targets)
    pg.new_target_init_mode_ = op.new_target_init
    pg.prior_info_['new_target_init_mode'] = op.new_target_init
    
    #---------------------------------------------------------------------------
    # Set the number of trajs
    #---------------------------------------------------------------------------
    num_trajs = np.zeros(2, dtype='float')
    tmp = op.num_trajs.split('-')

    if len(tmp) > 1:
        pg.min_num_trajs_ = float(op.num_trajs.split('-')[0])
        pg.max_num_trajs_ = float(op.num_trajs.split('-')[1])        
    else:
        pg.min_num_trajs_ = 1
        pg.max_num_trajs_ = 2*int(tmp[0]) - 1

    # Indicate whether or not to estimate random effect covariance matrix from
    # input data or input model. Has no effect if random effects have not been
    # specified.
    pg.estimate_ranef_covmat_ = op.est_ranefs
        
    #---------------------------------------------------------------------------
    # Read in and process data and models as availabe
    #---------------------------------------------------------------------------
    if op.model is not None:
        with open(op.model, 'rb') as f:
            print("Reading model...")
            mm = pd.read_pickle(op.model)['MultDPRegression']
            if 'ranef_indices_' not in dir(mm):
                mm.ranef_indices_ = None
            if op.model_trajs is not None:
                pg.set_model(mm, \
                    np.array(op.model_trajs.split(','), dtype='int'))
            else:
                pg.set_model(mm)
            if op.store_model_R:
                pg.store_model_group_responsibilities()

    if op.store_model_R and op.model is None:
        raise ValueError('--store_model_R requires --model')

    if op.in_data is not None:
        print("Reading data...")
        pg.set_data(pd.read_csv(op.in_data), op.groupby)

    pg.compute_prior_info()
    # Explicit --alpha must take precedence over data-derived alpha.
    # This is important when extending a previously fitted trajectory model.
    if op.alpha is not None:
        pg.prior_info_['alpha'] = float(op.alpha)
    if op.vague_new_target_priors:
        pg.apply_vague_new_target_priors(
            coef_sd=op.vague_new_target_coef_sd,
            lambda_a0=1.0, lambda_b0=1.0)
    prior_info = copy.deepcopy(pg.prior_info_)
    
    #---------------------------------------------------------------------------
    # Override prior settings with user-specified preferences
    #---------------------------------------------------------------------------
    if op.tar_resid is not None:
        for i in range(len(op.tar_resid)):
            tt = op.tar_resid[i][0].split(',')[0]
            mean_tmp = float(op.tar_resid[i][0].split(',')[1])
            var_tmp = float(op.tar_resid[i][0].split(',')[2])        
            assert tt in targets, "{} not among specified targets".format(tt)
                    
            prior_info['lambda_b0'][tt] = mean_tmp/var_tmp
            prior_info['lambda_a0'][tt] = (mean_tmp**2)/var_tmp
    
    if op.coef is not None:
        for i in range(len(op.coef)):
            tt = op.coef[i][0].split(',')[0]
            pp = op.coef[i][0].split(',')[1]
            m = float(op.coef[i][0].split(',')[2])
            s = float(op.coef[i][0].split(',')[3])

            valid_preds = set(preds).union(set(shared_predictors))
            assert pp in valid_preds, \
                "{} not among specified predictors".format(pp)            
            assert tt in targets, \
                "{} not among specified targets".format(tt)

            if pp in shared_predictors:
                prior_info['w_mu0_shared'][tt][pp] = m
                prior_info['w_var0_shared'][tt][pp] = s**2
            else:
                prior_info['w_mu0'][tt][pp] = m
                prior_info['w_var0'][tt][pp] = s**2
              
    if op.coef_std is not None:
        for i in range(len(op.coef_std)):
            tt = op.coef_std[i][0].split(',')[0]
            pp = op.coef_std[i][0].split(',')[1]
            s = float(op.coef_std[i][0].split(',')[2])

            valid_preds = set(preds).union(set(shared_predictors))
            assert pp in valid_preds, \
                "{} not among specified predictors".format(pp)            
            assert tt in targets, \
                "{} not among specified targets".format(tt)

            if pp in shared_predictors:
                prior_info['w_var0_shared'][tt][pp] = s**2
            else:
                prior_info['w_var0'][tt][pp] = s**2

    if op.ranef is not None:
        if op.ranefs is None:
            raise ValueError("ranef is specified, but ranefs have not been")
        for ii in range(len(op.ranef)):
            num_in_tuple = len(op.ranef[ii][0].split(','))
            target = op.ranef[ii][0].split(',')[0]
            if num_in_tuple == 3: # Variance
                pred = op.ranef[ii][0].split(',')[1]
                variance = float(op.ranef[ii][0].split(',')[2])
                index = prior_info['pred_to_ranef_index'][pred]
                prior_info['Sig0'][target][index, index] = variance
            elif num_in_tuple == 4: # Covariance
                pred1 = op.ranef[ii][0].split(',')[1]
                pred2 = op.ranef[ii][0].split(',')[2]
                index1 = prior_info['pred_to_ranef_index'][pred1]
                index2 = prior_info['pred_to_ranef_index'][pred2]
                covariance = float(op.ranef[ii][0].split(',')[3])
                prior_info['Sig0'][target][index1, index2] = covariance
                prior_info['Sig0'][target][index2, index1] = covariance                

            # Check that Sig0 is pos
            Sig0_is_valid, message = \
                check_covariance_matrix(prior_info['Sig0'][target])

            assert Sig0_is_valid, message
            
    #---------------------------------------------------------------------------
    # Summarize prior info and save to file
    #---------------------------------------------------------------------------        
    print('---------- Prior Info ----------')
    print('alpha: {:.2e}'.format(prior_info['alpha']))        
    for tt in targets:
        print(" ")
        if prior_info['lambda_a0'][tt] is not None:
            prec_mean = prior_info['lambda_a0'][tt]/\
                prior_info['lambda_b0'][tt]
            prec_var = prior_info['lambda_a0'][tt]/\
                (prior_info['lambda_b0'][tt]**2)
            print("{} residual (precision mean, precision variance): \
            ({:.2e}, {:.2e})".format(tt, prec_mean, prec_var))
        for pp in preds:
            tmp_mean = prior_info['w_mu0'][tt][pp]
            tmp_std = np.sqrt(prior_info['w_var0'][tt][pp])
            print("{} {} (mean, std): ({:.2e}, {:.2e})".\
                  format(tt, pp, tmp_mean, tmp_std))
        for pp in shared_predictors:
            tmp_mean = prior_info['w_mu0_shared'][tt][pp]
            tmp_std = np.sqrt(prior_info['w_var0_shared'][tt][pp])
            print("{} [shared] {} (mean, std): ({:.2e}, {:.2e})".format(
                tt, pp, tmp_mean, tmp_std))
            
        if op.ranefs is not None:
            print(f'{tt} ranefs:')
            df_tmp = pd.DataFrame(prior_info['Sig0'][tt],
                                  index=prior_info['ranefs'],
                                  columns=prior_info['ranefs'])
            print(df_tmp.to_string(float_format="{:.5f}".format))

            
    if op.out_file is not None:                    
        pickle.dump(prior_info, open(op.out_file, 'wb'))
        desc = """ """
        write_provenance_data(op.out_file, generator_args=op, desc=desc)
        
if __name__ == "__main__":
    main()
    
