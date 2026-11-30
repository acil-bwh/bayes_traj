import torch
from torch.linalg import eigvalsh
from torch.distributions import Normal, Gamma, Beta, constraints
from torch.distributions import MultivariateNormal, Bernoulli
import pyro
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import pyro.distributions as dist

from argparse import ArgumentParser
import matplotlib.pyplot as plt
import numpy as np
from numpy import abs, dot, mean, log, sum, exp, tile, max, sum, isnan, diag, \
     sqrt, pi, newaxis, outer, genfromtxt, where
from numpy.random import multivariate_normal, randn, gamma, binomial
from bayes_traj.utils import *
from scipy.optimize import minimize_scalar
from scipy.special import psi, gammaln, logsumexp
from scipy.stats import norm
import pandas as pd
import pdb, sys, pickle, time, warnings
import copy
import builtins



class MultDPRegression:
    """Uses Dirichlet process mixture modeling to identify mixtures of
    regressors. In the below, 'D' signifies the dimension of the target
    variable, and we assume that each target is associated with a vector of
    predictors with dimension 'M'. 'N' signifies the number of data
    samples, and 'K' is an integer indicating the number of elements in the
    truncated Dirichlet process. We use 'DP' for 'Dirichlet Process'.

    Parameters
    ----------
    w_mu0 : array, shape ( M, D )
        The coefficient for each predictor is drawn from a normal distribution.
        This is the matrix of hyperparameters is the mean values of those
        normal distributions.

    w_var0 : array, shape ( M, D )
        The coefficient for each predictor is drawn from a normal distribution.
        This is the matrix of hyperparameters of the precision values of those
        normal distributions.

    lambda_a0 : array, shape ( D )
        For each target dimension 'd' (of 'D'), this is the first parameter of
        the Gamma prior over the precision for that target dimension.

    lambda_b0 : array, shape ( D )
        For each target dimension 'd' (of 'D'), this is the second parameter of
        the Gamma prior over the precision for that target dimension.

    prec_prior_weight : float
        Value > 0 by which to scale the Gamma priors of the residual 
        precisions. The higher the value, the more weight that is given to the
        prior.

    alpha : float
        Hyper parameter of the Beta destribution involved in the stick-breaking
        construction of the Dirichlet Process. Increasing 'alpha' tends to
        produce more clusters and vice-versa.

    K : int
        An integer indicating the number of elements in the truncated Dirichlet
        Process.
 
    Sig0 : dict of arrays, optional
        Dictionary of random effect covariances matrices (one matrix for each
        target variable). If specified, ranef_indices must also be specified.

    ranef_indices : array, shape ( M ), optional
        Boolean array indicating which predictors are involved in random 
        effects. If specified, Sig0 must also be specified.

    prob_thresh : float, optional
        Once the probability of belonging to a component drops below this
        threshold, the corresponding latent variables will cease to be
        updated (saving computation time). Higher values indicate that
        components will more readily be discarded as possible components.
        While this will speed computation, setting values too high runs
        the risk of discarding actual components.

    Attributes
    ----------
    v_a_ : torch.Tensor, shape ( K )
        For each of the 'K' elements in the truncated DP, this is the first
        parameter of posterior Beta distribution describing the latent vector,
        'v', which is involved in the stick-breaking construction of the DP.

    v_b_ : torch.Tensor, shape ( K )
        For each of the 'K' elements in the truncated DP, this is the second
        parameter of posterior Beta distribution describing the latent vector,
        'v', which is involved in the stick-breaking construction of the DP.

    R_ : torch.Tensor, shape ( N, K )
        Each element of this matrix represents the posterior probability that
        instance 'n' belongs to cluster 'k'.

    w_mu_ : torch.Tensor, shape ( M, D, K )
        The posterior means of the Normal distributions describing each of the
        predictor coefficients, for each dimension of the proportion vector,
        for each of the 'K' components.

    w_var_ : torch.Tensor, shape ( M, D, K )
        The posterior variances of the Normal distributions describing each of
        the predictor coefficients, for each dimension of the proportion vector,
        for each of the 'K' components.

    lambda_a : torch.Tensor, shape ( D, K ), optional
        For component 'K' and target dimension 'D', this is the first parameter
        of the posterior Gamma distribution describing the precision of the
        target variable. Only relevant for continuous (Gaussian) target 
        variables.

    lambda_b : torch.Tensor, shape ( D, K ), optional
        For component 'K' and target dimension 'D', this is the second parameter
        of the posterior Gamma distribution describing the precision of the
        target variable. Only relevant for continuous (Gaussian) target 
        variables.
    """
    def __init__(self, *args, **kwargs):
        if len(args) == 1 and len(kwargs.keys()) == 0:
            self.copy(args[0])
        else:
            if isinstance(args[0], np.ndarray):
                self.w_mu0_ = torch.from_numpy(args[0])
            else:
                self.w_mu0_ = torch.clone(args[0])
            if isinstance(args[1], np.ndarray):
                self.w_var0_ = torch.from_numpy(args[1])
            else:
                self.w_var0_ = torch.clone(args[1])
            if isinstance(args[2], np.ndarray):
                self.lambda_a0_ = torch.from_numpy(args[2])
            else:
                self.lambda_a0_ = torch.clone(args[2])
            if isinstance(args[3], np.ndarray):                
                self.lambda_b0_ = torch.from_numpy(args[3])
            else:
                self.lambda_b0_ = torch.clone(args[3])
                
            self.prec_prior_weight_ = args[4]
            self.alpha_ = args[5]

            self.lambda_a0_mod_ = None
            self.lambda_b0_mod_ = None
            
            self.w_mu_ = None
            self.w_var_ = None
            self.w_mu_fixed_ = None
            self.w_var_fixed_ = None
            self.w_mu0_override_ = None
            self.w_var0_override_ = None            
            self.lambda_a_ = None
            self.lambda_b_ = None
            self.v_a_ = None
            self.v_b_ = None
            self.R_ = None
            self.gb_ = None
            self.N_ = None
            
            self.K_ = 10
            self.prob_thresh_ = 0.001
            if len(args) > 6:
                self.K_ = args[6]
            if len(args) > 7:
                self.prob_thresh_ = 0.001

            self.Sig0_ = None
            self.ranef_indices_ = None
            if 'K' in kwargs.keys():
                self.K_ = kwargs['K']
            if 'Sig0' in kwargs.keys():
                self.Sig0_ = kwargs['Sig0']
            if 'ranef_indices' in kwargs.keys():
                if kwargs['ranef_indices'] is not None:
                    self.ranef_indices_ = kwargs['ranef_indices'].astype(bool)
            if 'prob_thresh' in kwargs.keys():
                self.prob_thresh_ = kwargs['prob_thresh']                
                
            self.M_ = self.w_mu0_.shape[0]
            self.D_ = self.w_mu0_.shape[1]

            self.target_type_ = {}

            self.lower_bounds_ = []

            self.X_ = None
            self.Y_ = None
            self.target_names_ = None
            self.predictor_names_ = None

            self.group_first_index_ = None
        
            self.sig_trajs_ = torch.ones(self.K_, dtype=bool)

        assert self.w_mu0_.shape[0] == self.w_var0_.shape[0] and \
          self.w_mu0_.shape[1] == self.w_var0_.shape[1], \
          "Shape mismatch for w_mu0_ and w_var0_"

        assert self.lambda_a0_.shape[0] == self.lambda_b0_.shape[0], \
          "Shape mismatch for lambda_a0_ and lambda_b0_"

        assert self.w_mu0_.shape[1] == self.lambda_a0_.shape[0], \
          "Target dimension mismatch"


    def copy(self, mm):
        """Performs a deep copy of the member variables of the input model

        Parameters
        ----------
        mm : MultDPRegression instance
        The model instance that will be copied.

        """
        # Copy legacy and structured random-effect state when present.
        
        # There are currently 31 member variables. Check that this holds.
        members = [attr for attr in dir(mm) \
               if not callable(getattr(mm, attr)) \
               and not attr.startswith("__")]

        #assert len(members) == 33, "Member variables unaccounted for"

        self.D_ = mm.D_
        self.K_ = mm.K_
        self.M_ = mm.M_
        self.N_ = mm.N_
        self.R_ = mm.R_.clone()
        self.X_ = mm.X_.clone()
        self.Y_ = mm.Y_.clone()

        try:
            self.alpha_ = mm.alpha_
        except AttributeError as error:
            print("WARNING: alpha_ is not an attribue of input model.")
            print("Setting copy version to None")
            self.alpha_ = None
    
        try:
            self.lambda_a0_mod_ = mm.lambda_a0_mod_.clone()
            self.lambda_b0_mod_ = mm.lambda_b0_mod_.clone()           
        except AttributeError as error:
            print("WARNING: lambda_a0_mod_, lambda_b0_mod_ \
            not attribues of input model.")
            print("Setting copy versions to None")
            self.lambda_a0_mod_ = None
            self.lambda_b0_mod_ = None         
    
        # Note: for non-tensor attributes, we still use copy.deepcopy()
        self.df_ = copy.deepcopy(mm.df_)
    
        try:
            self.gb_ = copy.deepcopy(mm.gb_)
        except AttributeError as error:
            print("WARNING: gb_ is not an attribue of input model.")
            print("Setting copy version to None")
            self.gb_ = None
    
        self.lambda_a0_ = mm.lambda_a0_.clone()
        self.lambda_a_ = mm.lambda_a_.clone()
        self.lambda_b0_ = mm.lambda_b0_.clone()
        self.lambda_b_ = mm.lambda_b_.clone()
        self.lower_bounds_ = copy.deepcopy(mm.lower_bounds_)
        self.predictor_names_ = copy.deepcopy(mm.predictor_names_)
        self.prob_thresh_ = mm.prob_thresh_
        self.sig_trajs_ = mm.sig_trajs_.clone()
        self.target_names_ = copy.deepcopy(mm.target_names_)
        self.v_a_ = mm.v_a_.clone()
        self.v_b_ = mm.v_b_.clone()
        self.w_covmat_ = mm.w_covmat_.clone()
        self.w_mu0_ = mm.w_mu0_.clone()
        self.w_mu_ = mm.w_mu_.clone()
        self.w_var0_ = mm.w_var0_.clone()
        self.w_var_ = mm.w_var_.clone()
    
        try:
            self.num_binary_targets_ = mm.num_binary_targets_
        except AttributeError as error:
            print("WARNING: num_binary_targets_ not an attribue of input model.")
            print("Setting copy version value to 0")
            self.num_binary_targets_ = 0
    
        try: 
            self.target_type_ = copy.deepcopy(mm.target_type_)
        except:
            self.target_type_ = {}
            for d in range(self.D_):
                if set(self.Y_[:, d]).tolist() == [1.0, 0.0]:
                    self.target_type_[d] = 'binary'
                    self.num_binary_targets_ += 1
                else:
                    self.target_type_[d] = 'gaussian'
    
        try:
            self.prec_prior_weight_ = mm.prec_prior_weight_
        except AttributeError as error:
            print("WARNING: prec_prior_weight_ not an attribue of input model.")
            print("Setting copy version value to 0.25")
            self.prec_prior_weight_ = 0.25
    
        try:
            self.group_first_index_ = np.array(mm.group_first_index_).astype(bool)
        except:
            self.group_first_index_ = self._get_group_first_index(
                self.df_, self.gb_)
        try:
            self.group_first_row_by_group_ = np.array(
                mm.group_first_row_by_group_).astype(int)
        except:
            self.group_first_row_by_group_ = \
                self._get_group_first_row_by_group(self.df_, self.gb_)
    
        try:
            self.xi_ = mm.xi_.clone()
        except AttributeError as error:
            print("WARNING: xi_ is not an attribue of input model.")
            print("Setting copy version to None")
            self.xi_ = None

        # Random-effect and structured-inference state. Older model pickles do
        # not contain these attributes, so every field has a backward default.
        self.Sig0_ = copy.deepcopy(getattr(mm, 'Sig0_', None))
        self.ranef_indices_ = copy.deepcopy(getattr(mm, 'ranef_indices_', None))
        self.ranef_factorization_ = getattr(mm, 'ranef_factorization_', 'mean_field')
        self.ranef_cov_mode_ = getattr(mm, 'ranef_cov_mode_', 'fixed')
        self.ranef_cov_strategy_ = getattr(
            mm, 'ranef_cov_strategy_', self.ranef_cov_mode_)
        self.ranef_cov_stage_ = getattr(
            mm, 'ranef_cov_stage_', self.ranef_cov_mode_)
        self.ranef_cov_release_iteration_ = getattr(
            mm, 'ranef_cov_release_iteration_', None)
        self.ranef_cov_initial_ = copy.deepcopy(
            getattr(mm, 'ranef_cov_initial_', None))
        self.staged_covariance_diagnostics_ = copy.deepcopy(
            getattr(mm, 'staged_covariance_diagnostics_', None))
        self.fit_complete_ = getattr(mm, 'fit_complete_', False)
        self.ranef_cov_min_eig_ = getattr(mm, 'ranef_cov_min_eig_', 1e-8)
        self.ranef_cov_ = copy.deepcopy(getattr(mm, 'ranef_cov_', {}))
        self.inv_ranef_cov_ = copy.deepcopy(getattr(mm, 'inv_ranef_cov_', {}))
        self.u_mu_ = copy.deepcopy(getattr(mm, 'u_mu_', None))
        self.u_Sig_ = copy.deepcopy(getattr(mm, 'u_Sig_', None))
        self.N_to_G_index_map_ = copy.deepcopy(
            getattr(mm, 'N_to_G_index_map_', np.arange(self.N_)))
        self.inference_history_ = copy.deepcopy(
            getattr(mm, 'inference_history_', []))
        self.objective_converged_ = getattr(
            mm, 'objective_converged_', None)
        self.parameter_converged_ = getattr(
            mm, 'parameter_converged_', False)
        self.converged_ = getattr(mm, 'converged_', False)
        self.n_iter_ = getattr(mm, 'n_iter_', 0)
        self.fit_segment_ = getattr(mm, 'fit_segment_', 0)
        self.G_ = getattr(mm, 'G_', self.N_)
        self.df_helper_ = copy.deepcopy(getattr(mm, 'df_helper_', None))
        self.shared_predictor_names_ = copy.deepcopy(
            getattr(mm, 'shared_predictor_names_', []))
        self.target_traj_predictor_mask_ = copy.deepcopy(
            getattr(mm, 'target_traj_predictor_mask_', None))
        self.target_shared_predictor_mask_ = copy.deepcopy(
            getattr(mm, 'target_shared_predictor_mask_', None))
        self.target_ranef_predictor_mask_ = copy.deepcopy(
            getattr(mm, 'target_ranef_predictor_mask_', None))
        self.random_only_predictor_names_ = copy.deepcopy(
            getattr(mm, 'random_only_predictor_names_', []))
        self.freeze_target_names_ = copy.deepcopy(
            getattr(mm, 'freeze_target_names_', []))
        self.frozen_target_mask_ = copy.deepcopy(
            getattr(mm, 'frozen_target_mask_', None))
        # Selectively preserve other global parameters during soft thaw.
        self.frozen_shared_target_mask_ = copy.deepcopy(
            getattr(mm, 'frozen_shared_target_mask_', None))
        self.frozen_precision_target_mask_ = copy.deepcopy(
            getattr(mm, 'frozen_precision_target_mask_', None))
        self.soft_thaw_config_ = copy.deepcopy(
            getattr(mm, 'soft_thaw_config_', None))
        self.shared_indices_ = copy.deepcopy(
            getattr(mm, 'shared_indices_', np.array([], dtype=int)))
        self.traj_indices_ = copy.deepcopy(
            getattr(mm, 'traj_indices_', np.arange(self.M_)))
        self.num_shared_preds_ = getattr(mm, 'num_shared_preds_',
                                         len(self.shared_indices_))
        self.num_traj_preds_ = getattr(mm, 'num_traj_preds_',
                                       len(self.traj_indices_))
        self._shared_pos_by_predictor_ = {
            int(m): j for j, m in enumerate(self.shared_indices_)}
        self.w_mu0_shared_ = copy.deepcopy(getattr(mm, 'w_mu0_shared_', None))
        self.w_var0_shared_ = copy.deepcopy(getattr(mm, 'w_var0_shared_', None))
        self.w_mu_shared_ = copy.deepcopy(getattr(mm, 'w_mu_shared_', None))
        self.w_var_shared_ = copy.deepcopy(getattr(mm, 'w_var_shared_', None))
        self.w_mu_fixed_ = copy.deepcopy(getattr(mm, 'w_mu_fixed_', None))
        self.w_var_fixed_ = copy.deepcopy(getattr(mm, 'w_var_fixed_', None))
        self.fixed_ids_ = copy.deepcopy(getattr(mm, 'fixed_ids_', None))
        self.w_mu0_override_ = copy.deepcopy(getattr(mm, 'w_mu0_override_', None))
        self.w_var0_override_ = copy.deepcopy(getattr(mm, 'w_var0_override_', None))
        self.G_r_r_ = copy.deepcopy(getattr(mm, 'G_r_r_', None))
        self.invSig0_ = copy.deepcopy(getattr(mm, 'invSig0_', None))
        self.G_r_r_by_target_ = copy.deepcopy(
            getattr(mm, 'G_r_r_by_target_', None))
        self.group_nobs_by_target_ = copy.deepcopy(
            getattr(mm, 'group_nobs_by_target_', None))
        self.structured_tol_elbo_rel_ = getattr(
            mm, 'structured_tol_elbo_rel_', None)
        self.structured_tol_r_ = getattr(mm, 'structured_tol_r_', 1e-5)
        self.structured_tol_w_ = getattr(mm, 'structured_tol_w_', 1e-5)
        self.structured_tol_lambda_ = getattr(
            mm, 'structured_tol_lambda_', 1e-5)
        self.structured_tol_ranef_cov_ = getattr(
            mm, 'structured_tol_ranef_cov_', 1e-5)
        self.structured_min_iters_ = getattr(mm, 'structured_min_iters_', 5)
        self.structured_r_damping_ = getattr(mm, 'structured_r_damping_', 1.0)
        self.ranef_cov_warmup_iters_ = getattr(
            mm, 'ranef_cov_warmup_iters_', 10)
        self.structured_occupancy_diagnostics_ = copy.deepcopy(
            getattr(mm, 'structured_occupancy_diagnostics_', None))
        self.final_convergence_diagnostics_ = copy.deepcopy(
            getattr(mm, 'final_convergence_diagnostics_', None))


    def _set_group_first_index(self, df, gb):
        """
        Store both historical boolean first-row mask and an ordered vector of
        representative row indices aligned to the internal group index.

        ``group_first_index_`` is retained for backward compatibility. Boolean
        indexing with it returns groups in dataframe-row order, which is not
        guaranteed to match pandas GroupBy iteration order. Any quantity aligned
        to G-dimensional state must instead use ``group_first_row_by_group_``.
        """
        self.group_first_index_ = self._get_group_first_index(df, gb)
        self.group_first_row_by_group_ = \
            self._get_group_first_row_by_group(df, gb)

    def _get_group_first_row_by_group(self, df, gb=None):
        """Representative dataframe row for each group in internal G order."""
        if gb is None:
            return np.arange(df.shape[0], dtype=int)
        return np.asarray(
            [np.asarray(vv)[0] for _, vv in gb.groups.items()],
            dtype=int)

    def _ensure_group_first_row_by_group(self):
        """Lazily construct ordered representative rows for older pickles.

        Some historical pickles contain pandas ``GroupBy`` objects created by
        older pandas versions whose cached ``groups``/``indices`` properties no
        longer deserialize cleanly.  When possible, reconstruct the grouping
        from ``df_`` and the stored groupby key before falling back to the
        historical first-row mask.
        """
        rows = getattr(self, 'group_first_row_by_group_', None)
        gb = getattr(self, 'gb_', None)
        expected_g = getattr(self, 'G_', None)
        if expected_g is None and gb is not None:
            try:
                expected_g = int(gb.ngroups)
            except Exception:
                expected_g = None
        if expected_g is None:
            first = getattr(self, 'group_first_index_', None)
            if first is not None:
                expected_g = int(np.sum(np.asarray(first).astype(bool)))
        if rows is not None and (expected_g is None or len(rows) == expected_g):
            return np.asarray(rows, dtype=int)

        df = getattr(self, 'df_', None)
        try:
            rows = self._get_group_first_row_by_group(df, gb)
        except (AttributeError, TypeError, ValueError):
            rows = None

        if rows is None and df is not None and gb is not None:
            key = getattr(gb, 'keys', None)
            if callable(key):
                try:
                    key = key()
                except Exception:
                    key = None
            if isinstance(key, str) and key in df.columns:
                rebuilt = df[[key]].groupby(key)
                rows = self._get_group_first_row_by_group(df, rebuilt)
                self.gb_ = rebuilt

        if rows is None:
            first = getattr(self, 'group_first_index_', None)
            if first is None:
                raise AttributeError(
                    'Cannot reconstruct group representative rows for model')
            first = np.asarray(first).astype(bool)
            rows = np.where(first)[0]
            if expected_g is not None and len(rows) != expected_g:
                raise ValueError(
                    'Historical group_first_index_ does not match group count')

        self.group_first_row_by_group_ = np.asarray(rows, dtype=int)
        return self.group_first_row_by_group_

    def _get_group_responsibilities(self, R=None):
        """Return G x K responsibilities in the model's internal group order."""
        if R is None:
            R = self.R_
        rows = self._ensure_group_first_row_by_group()
        return R[rows, :]

    def _get_group_first_index(self, df, gb=None):
        """This function returns a boolean vector corresponding to the rows in 
        df. Vector elements are false except at those locations corresponding to
        the first entry for a group. This vector is intended to faciliate update
        of the R matrix.

        Parameters
        ----------
        df : pandas DataFrame
            Data structure from which group-based information will be extracted

        gb : pandas DataFrameGroupBy, optional
            Grouped object corresponding to df. These groups will be used to 
            set the index values. If not gb object is specified, a boolean
            vector of all true will be returned.

        Returns
        -------
        group_first_index : array, shape ( N )
            Boolean vector. For a given group of indices, the first is set to
            true; the other indices in the group are set to false.
        """
        group_first_index = np.zeros(df.shape[0], dtype=bool)
        if gb is not None: 
            for kk in gb.groups.keys():
                group_first_index[gb.get_group(kk).index[0]] = True
        else:
            group_first_index = np.ones(N, dtype=bool) 

        return group_first_index
            
  
    def _set_predictor_partition(self, predictor_names,
        shared_predictor_names=None, target_names=None,
        target_traj_predictors=None, target_shared_predictors=None,
        random_only_predictors=None):
        """Configure target-specific fixed-effect roles.

        Backward-compatible default
        ---------------------------
        With no target-specific role dictionaries, predictors listed in
        ``shared_predictor_names`` are shared across trajectories for every
        target and all remaining predictors are trajectory-specific.

        Target-specific mode
        --------------------
        ``target_traj_predictors`` and ``target_shared_predictors`` are
        dictionaries mapping target name -> iterable of predictor names. If a
        target appears in either dictionary, the union of the two lists is an
        *exact* specification for that target: predictors not listed are
        inactive for that target. A predictor may therefore be shared for one
        target and trajectory-specific for another. The intercept may not be
        shared.

        random_only_predictors, if supplied, is a set of columns present in X
        and the configured random-effect covariance, but excluded from BOTH
        shared and trajectory-specific fixed-effect designs for every target.
        This allows e.g. an enrollment-time random slope with an attained-age
        fixed trajectory. It requires structured random-effect inference.
        """
        self.predictor_names_ = list(predictor_names)
        if target_names is None:
            target_names = getattr(self, 'target_names_', None)
        if target_names is None:
            raise ValueError('target_names are required to configure predictor roles')
        target_names = list(target_names)

        if shared_predictor_names is None:
            shared_predictor_names = []
        shared_predictor_names = list(shared_predictor_names)
        if len(shared_predictor_names) != len(set(shared_predictor_names)):
            raise ValueError('shared_predictor_names contains duplicates')

        pred_set = set(self.predictor_names_)
        random_only_predictors = list(random_only_predictors or [])
        if len(random_only_predictors) != len(set(random_only_predictors)):
            raise ValueError('random_only_predictors contains duplicates')
        unknown_random_only = sorted(set(random_only_predictors) - pred_set)
        if unknown_random_only:
            raise ValueError('Unknown random-only predictors: ' +
                             str(unknown_random_only))
        if any(p.lower() == 'intercept' for p in random_only_predictors):
            raise ValueError('Intercept must remain a fixed trajectory predictor')
        self.random_only_predictor_names_ = list(random_only_predictors)
        random_only_set = set(random_only_predictors)
        # The current prior format stores random-effect coordinates among its
        # trajectory predictor slots. Treating a globally shared prior slot
        # as random-only would silently misalign shared hyperpriors.
        if random_only_set.intersection(shared_predictor_names):
            raise ValueError(
                'Random-only predictors must be listed among the prior '
                'trajectory predictors, not its shared predictors: ' +
                str(sorted(random_only_set.intersection(shared_predictor_names))))
        missing = [x for x in shared_predictor_names if x not in pred_set]
        if missing:
            raise ValueError('Shared predictors not in predictor_names: ' + str(missing))

        forbidden = {'Intercept', 'intercept'}
        if forbidden.intersection(shared_predictor_names):
            raise ValueError('Intercept must remain trajectory-specific')

        target_traj_predictors = {} if target_traj_predictors is None else {
            str(k): list(v) for k, v in target_traj_predictors.items()}
        target_shared_predictors = {} if target_shared_predictors is None else {
            str(k): list(v) for k, v in target_shared_predictors.items()}

        unknown_targets = (set(target_traj_predictors) |
                           set(target_shared_predictors)) - set(target_names)
        if unknown_targets:
            raise ValueError('Predictor roles specified for unknown targets: ' +
                             str(sorted(unknown_targets)))

        M = len(self.predictor_names_)
        D = len(target_names)
        traj_mask = np.zeros((M, D), dtype=bool)
        shared_mask = np.zeros((M, D), dtype=bool)
        name_to_idx = {x: i for i, x in enumerate(self.predictor_names_)}
        legacy_shared = set(shared_predictor_names)

        for d, target in enumerate(target_names):
            explicit = (target in target_traj_predictors or
                        target in target_shared_predictors)
            if explicit:
                traj_names = list(target_traj_predictors.get(target, []))
                shared_names = list(target_shared_predictors.get(target, []))
                conflict = random_only_set.intersection(traj_names + shared_names)
                if conflict:
                    raise ValueError(
                        f'Random-only predictors cannot also be fixed effects '
                        f'for target {target}: {sorted(conflict)}')
            else:
                shared_names = [x for x in shared_predictor_names
                                if x not in random_only_set]
                traj_names = [x for x in self.predictor_names_
                              if x not in legacy_shared and x not in random_only_set]

            if len(traj_names) != len(set(traj_names)):
                raise ValueError(f'Duplicate trajectory predictors for target {target}')
            if len(shared_names) != len(set(shared_names)):
                raise ValueError(f'Duplicate shared predictors for target {target}')
            overlap = set(traj_names).intersection(shared_names)
            if overlap:
                raise ValueError(
                    f'Predictors cannot be both shared and trajectory-specific '
                    f'within target {target}: {sorted(overlap)}')
            if forbidden.intersection(shared_names):
                raise ValueError(
                    f'Intercept must remain trajectory-specific for target {target}')
            missing = [x for x in traj_names + shared_names if x not in pred_set]
            if missing:
                raise ValueError(
                    f'Unknown predictors for target {target}: {sorted(set(missing))}')

            for name in traj_names:
                traj_mask[name_to_idx[name], d] = True
            for name in shared_names:
                shared_mask[name_to_idx[name], d] = True

        self.target_traj_predictor_mask_ = traj_mask
        self.target_shared_predictor_mask_ = shared_mask

        # Global blocks are unions over targets and may overlap. The overlap is
        # intentional: e.g., time can be trajectory-specific for FEV1/FVC and
        # shared for a qCT target.
        self.traj_indices_ = np.where(np.any(traj_mask, axis=1))[0].astype(int)
        self.shared_indices_ = np.where(np.any(shared_mask, axis=1))[0].astype(int)
        self.shared_predictor_names_ = [self.predictor_names_[i]
                                        for i in self.shared_indices_]
        self.num_shared_preds_ = len(self.shared_indices_)
        self.num_traj_preds_ = len(self.traj_indices_)
        self.has_shared_predictors_ = self.num_shared_preds_ > 0
        self._shared_pos_by_predictor_ = {
            int(m): j for j, m in enumerate(self.shared_indices_)}

    def _traj_ids_for_target(self, d):
        mask = getattr(self, 'target_traj_predictor_mask_', None)
        if mask is None:
            return np.asarray(getattr(self, 'traj_indices_', np.arange(self.M_)),
                              dtype=int)
        return np.where(mask[:, d])[0].astype(int)

    def _shared_predictor_ids_for_target(self, d):
        mask = getattr(self, 'target_shared_predictor_mask_', None)
        if mask is None:
            return np.asarray(getattr(self, 'shared_indices_', []), dtype=int)
        return np.where(mask[:, d])[0].astype(int)

    def _shared_positions_for_target(self, d):
        pred_ids = self._shared_predictor_ids_for_target(d)
        lookup = getattr(self, '_shared_pos_by_predictor_', None)
        if lookup is None:
            lookup = {int(m): j for j, m in enumerate(self.shared_indices_)}
        return np.asarray([lookup[int(m)] for m in pred_ids], dtype=int)

    def _configure_target_random_effects(self, target_ranef_predictors=None):
        """Create a D x M random-effect activation mask.

        If no target-specific mapping is supplied, every target receives the
        legacy/global ``ranef_indices_`` mask. A target present in the mapping
        uses exactly the listed predictor names; an empty list means no random
        effects for that target. Target-specific random effects are currently
        supported by the structured factorization.
        """
        M, D = self.M_, self.D_
        base = np.zeros(M, dtype=bool)
        if getattr(self, 'ranef_indices_', None) is not None:
            base = np.asarray(self.ranef_indices_).astype(bool)
        mask = np.tile(base[None, :], (D, 1))

        if target_ranef_predictors is not None:
            mapping = {str(k): list(v) for k, v in target_ranef_predictors.items()}
            unknown_targets = set(mapping) - set(self.target_names_)
            if unknown_targets:
                raise ValueError('Random effects specified for unknown targets: ' +
                                 str(sorted(unknown_targets)))
            name_to_idx = {x: i for i, x in enumerate(self.predictor_names_)}
            for target, names in mapping.items():
                d = self.target_names_.index(target)
                if len(names) != len(set(names)):
                    raise ValueError(f'Duplicate random-effect predictors for {target}')
                missing = [x for x in names if x not in name_to_idx]
                if missing:
                    raise ValueError(
                        f'Unknown random-effect predictors for target {target}: {missing}')
                requested = np.zeros(M, dtype=bool)
                for name in names:
                    requested[name_to_idx[name]] = True
                # For now the constructor-level mask defines the covariance
                # coordinates available in Sig0. Target masks may turn those
                # coordinates off, but not introduce new ones silently.
                if np.any(requested & ~base):
                    bad = [self.predictor_names_[i]
                           for i in np.where(requested & ~base)[0]]
                    raise ValueError(
                        'Target-specific random effects must be a subset of the '
                        f'configured prior random effects; unavailable: {bad}')
                mask[d, :] = requested

        self.target_ranef_predictor_mask_ = mask
        # Keep ranef_indices_ as the union for backward-facing APIs/storage.
        union = np.any(mask, axis=0)
        self.ranef_indices_ = union if np.any(union) else None

    def _ranef_ids_for_target(self, d):
        mask = getattr(self, 'target_ranef_predictor_mask_', None)
        if mask is not None:
            return np.where(mask[d, :])[0].astype(int)
        if getattr(self, 'ranef_indices_', None) is None:
            return np.array([], dtype=int)
        return np.where(np.asarray(self.ranef_indices_).astype(bool))[0].astype(int)

    def _init_shared_continuous_params(self):
        """Initialize priors and posteriors for shared continuous coefficients."""
        M_shared = self.num_shared_preds_
        D = self.D_

        expected_shape = (M_shared, D)

        # Preserve externally supplied shared priors if already present
        if (not hasattr(self, 'w_mu0_shared_')) or \
           (self.w_mu0_shared_ is None) or \
           (tuple(self.w_mu0_shared_.shape) != expected_shape):
            self.w_mu0_shared_ = torch.zeros(expected_shape, dtype=torch.float64)

        if (not hasattr(self, 'w_var0_shared_')) or \
           (self.w_var0_shared_ is None) or \
           (tuple(self.w_var0_shared_.shape) != expected_shape):
            self.w_var0_shared_ = torch.ones(expected_shape, dtype=torch.float64)

        # Posterior initialization should start from the prior
        self.w_mu_shared_ = self.w_mu0_shared_.clone()
        self.w_var_shared_ = self.w_var0_shared_.clone()
        
    def _init_shared_continuous_params_orig(self):
        """Initialize priors and posteriors for shared continuous 
        coefficients.
        """
        M_shared = self.num_shared_preds_
        D = self.D_
    
        self.w_mu0_shared_ = torch.zeros((M_shared, D), dtype=torch.float64)
        self.w_var0_shared_ = torch.ones((M_shared, D), dtype=torch.float64)
    
        self.w_mu_shared_ = self.w_mu0_shared_.clone()
        self.w_var_shared_ = self.w_var0_shared_.clone()

    def _get_X_shared(self, X=None):
        """
        """
        if X is None:
            X = self.X_
        if self.num_shared_preds_ == 0:
            return torch.zeros((X.shape[0], 0), dtype=X.dtype)
        
        return X[:, self.shared_indices_]

    def _get_X_traj(self, X=None):
        """
        """
        if X is None:
            X = self.X_
            
        return X[:, self.traj_indices_]

    def _get_gaussian_shared_mean(self, X, d):
        """Return active shared fixed-effect contribution for Gaussian target d."""
        if self.target_type_[d] != 'gaussian':
            return torch.zeros(X.shape[0], dtype=torch.float64)
        pred_ids = self._shared_predictor_ids_for_target(d)
        if len(pred_ids) == 0:
            return torch.zeros(X.shape[0], dtype=torch.float64)
        pos = self._shared_positions_for_target(d)
        return torch.matmul(X[:, pred_ids], self.w_mu_shared_[pos, d])

    def _get_gaussian_traj_mean(self, X, d, traj_ids=None):
        """Return active trajectory-specific fixed-effect contribution."""
        if traj_ids is None:
            traj_ids = np.arange(self.K_)
        traj_ids = np.array(traj_ids)
        if self.target_type_[d] != 'gaussian':
            return torch.matmul(X, self.w_mu_[:, d, traj_ids])
        ids = self._traj_ids_for_target(d)
        if len(ids) == 0:
            return torch.zeros((X.shape[0], len(traj_ids)), dtype=torch.float64)
        return torch.matmul(X[:, ids], self.w_mu_[ids, d, :][:, traj_ids])

    def _get_gaussian_ranef_mean(self, X, d, traj_ids=None, row_ids=None,
                             test_data=False):
        """Return target-specific random-effect contribution for Gaussian target d."""
        if traj_ids is None:
            traj_ids = np.arange(self.K_)
        traj_ids = np.array(traj_ids)
        if row_ids is None:
            row_ids = torch.ones(X.shape[0], dtype=torch.bool)
        n_rows = int(torch.sum(row_ids))
        # Historical models predate target-specific random-effect masks.
        # Their likelihood/prediction path treated every stored coordinate of
        # ``u_mu_`` as part of the random-effect contribution (coordinates not
        # used as random effects were normally zero).  Preserve that behavior
        # for old/manual objects.  Newly fitted models always carry the
        # D x M target mask and therefore use only explicitly active random
        # effects.
        if getattr(self, 'target_ranef_predictor_mask_', None) is None:
            ranef_ids = np.arange(self.M_, dtype=int)
        else:
            ranef_ids = self._ranef_ids_for_target(d)
        if (test_data or self.target_type_[d] != 'gaussian' or
            ('u_mu_' not in dir(self)) or self.u_mu_ is None or
            len(ranef_ids) == 0):
            return torch.zeros(n_rows, len(traj_ids), dtype=torch.float64)
        vals = self.u_mu_[self.N_to_G_index_map_, d, :, :][row_ids, :, :]
        return torch.sum(
            vals[:, :, ranef_ids] * X[row_ids, :][:, ranef_ids].unsqueeze(1),
            dim=-1)[:, traj_ids]

    def _get_gaussian_mean(self, X, d, traj_ids=None, row_ids=None,
                           test_data=False):
        """Return total Gaussian mean for target d.
    
        Returns
        -------
        out : torch.Tensor, shape (N_sel, K_sel)
        """
        if traj_ids is None:
            traj_ids = np.arange(self.K_)
        traj_ids = np.array(traj_ids)
    
        if row_ids is None:
            row_ids = torch.ones(X.shape[0], dtype=torch.bool)
    
        shared = self._get_gaussian_shared_mean(X[row_ids, :], d).unsqueeze(1)
        traj = self._get_gaussian_traj_mean(X[row_ids, :], d, traj_ids=traj_ids)
        ranef = self._get_gaussian_ranef_mean(X, d, traj_ids=traj_ids,
                                              row_ids=row_ids,
                                              test_data=test_data)
        return shared + traj + ranef

    def recenter_random_effects(self):
        group_weights = self._get_group_responsibilities()
        for dd in range(self.D_):
            if self.target_type_[dd] != 'gaussian':
                continue
            ranef_ids = self._ranef_ids_for_target(dd)
            if len(ranef_ids) == 0:
                continue
            plot_ids = self.get_reportable_trajectory_ids()
            for kk in plot_ids:
                wk = group_weights[:, kk]
                wk_sum = torch.sum(wk)
                if wk_sum <= 0:
                    continue
                fixed_ids = set(self._traj_ids_for_target(dd).tolist())
                for ri in ranef_ids:
                    # Recentring a random-only predictor with no matching
                    # class-specific fixed coefficient would change the model
                    # mean. Structured inference never calls this method, but
                    # preserve the invariant in the legacy helper as well.
                    if ri not in fixed_ids:
                        continue
                    delta = torch.sum(wk * self.u_mu_[:, dd, kk, ri]) / wk_sum
                    self.u_mu_[:, dd, kk, ri] -= delta
                    self.w_mu_[ri, dd, kk] += delta

    def fit(self, target_names, predictor_names, df, groupby=None, iters=100,
            R=None, traj_probs=None, traj_probs_weight=None, v_a=None,
            v_b=None, w_mu=None, w_var=None, lambda_a=None, lambda_b=None,
            verbose=False, weights_only=False, num_init_trajs=None,
            w_mu0_override=None, w_var0_override=None, w_mu_fixed=None,
            shared_predictor_names=None, target_traj_predictors=None,
            target_shared_predictors=None, target_ranef_predictors=None,
            random_only_predictors=None, freeze_target_names=None,
            ranef_factorization='mean_field',
            ranef_cov_mode='fixed', ranef_cov_min_eig=1e-8,
            structured_tol_elbo_rel=None, structured_tol_r=1e-5,
            structured_tol_w=1e-5, structured_tol_lambda=1e-5,
            structured_tol_ranef_cov=1e-5, structured_min_iters=5,
            structured_r_damping=1.0, ranef_cov_warmup_iters=10,
            binary_target_names=None):
        """Performs variational inference (coordinate ascent or SVI) given data
        and provided parameters.

        Parameters
        ----------
        target_names : list of strings
            Data frame column names of the target variables.

        predictor_names : list of strings
            Data frame column names of the predictors

        df : pandas dataframe
            Data frame containing predictor, target, and group information.

        groupby : str, optional
            Data frame column name used to group data instances. All data 
            instances within a group will be forced into the same trajectory.
            This is generally desired when multiple data instances correspond
            to the same individual. 

        iters : int, optional
            Number of variational inference iterations to run. 

        R : array, shape ( N, K ), optional
            Each element of this matrix represents the posterior probability
            that instance 'n' belongs to cluster 'k'. If specified, the
            algorithm will be initialized with this matrix, otherwise a default
            matrix (randomly generated) will be used. If a traj_probs_weightd 
            value is also specified, this matrix will be combined with a 
            randomly generated matrix in a weighted fashion.

        traj_probs : array, shape ( K ), optional
            A priori probabilitiey of each of the K trajectories. Each element 
            must be >=0 and <= 1, and all elements must sum to one.

        traj_probs_weight : float, optional
            Value between 0 and 1 inclusive that controls how R is combined with
            a randomly generated matrix: traj_probs_weightd*R + 
            (1-traj_probs_weightd)*R_random. If traj_probs_weightd is not 
            specified, it will be assumed equal to 1. If R is not specified, 
            traj_probs_weightd has no effect.

        v_a : array, shape ( K, 1 ), optional
            For each of the 'K' elements in the truncated DP, this is the first
            parameter of posterior Beta distribution describing the latent
            vector, 'v', which is involved in the stick-breaking construction
            of the DP. If specified, the algorithm will be initialized with this
            vector.

        v_b : array, shape ( K, 1 ), optional
            For each of the 'K' elements in the truncated DP, this is the second
            parameter of posterior Beta distribution describing the latent
            vector, 'v', which is involved in the stick-breaking construction
            of the DP. If specified, the algorithm will be initialized with this
            vector.

        w_mu : array, shape ( M, D, K ), optional
            The posterior means of the Normal distributions describing each of
            the predictor coefficients, for each dimension of the proportion
            vector, for each of the 'K' components. If specified, the algorithm
            will be initialized with this matrix.

        w_var : array, shape ( M, D, K ), optional
            The posterior variances of the Normal distributions describing each
            of the predictor coefficients, for each dimension of the proportion
            vector, for each of the 'K' components. If specified, the algorithm
            will be initialized with this matrix.

        lambda_a : array, shape ( D, K ), optional
            For component 'K' and target dimension 'D', this is the first
            parameter of the posterior Gamma distribution describing the
            precision of the target variable. If specified, the algorithm will
            be initialized with this matrix. Only relevant for continuous 
           (Gaussian) target variables.

        lambda_b : array, shape ( D, K ), optional
            For component 'K' and target dimension 'D', this is the second
            parameter of the posterior Gamma distribution describing the
            precision of the target variable. If specified, the algorithm will
            be initialized with this matrix. Only relevant for continuous 
           (Gaussian) target variables.

        verbose : bool, optional
            If true, a printout of the sum along rows of the R_ matrix will
            be provided during optimization. This sum indicates how many data
            instances are being assigned to each of the K possible
            trajectories.

        weights_only : bool, optional
            If true, the fitting routine will be fored to only optimize the 
            trajectory weights. The assumption is that the specified prior file 
            contains previously modeled trajectory information, and that those 
            trajectories should be used for the current fit. This option can be 
            useful if a model learned from one cohort is applied to another 
            cohort, where it is possible that the relative proportions of 
            different trajectory subgroups differs. By using this flag, the 
            proportions of previously determined trajectory subgroups will be 
            determined for the current data set.

        num_init_trajs : int, optional
            If specified, the initialization procedure will attempt to ensure 
            that the number of initial trajectories in the fitting routine
            equals the specified number.       

        w_mu0_override : array, shape ( M, D, K ), optional
            If specified, this array contains predictor coefficient values that
            will override the prior for specific predictors, targets, and 
            trajectories.

        w_var0_override : array, shape ( M, D, K ), optional
            If specified, this array contains variance values that will override 
            the prior for specific predictors, targets, and trajectories.

        w_mu_fixed : array, shape ( M, D, K ), optional
            If specified, this array contains predictor coefficient values that
            will be fixed to specified values during inference. Corresponding 
            varianced (w_var_) will be kept to the smallest positive floating 
            point value (float64).

        shared_predictor_names : list of strings
            Predictor names to treat as common across trajectories.

        binary_target_names : list of strings, optional
            Explicitly designate targets as Bernoulli (0/1/NaN). Useful when
            a target is entirely unobserved in a particular training subset.
            Other targets retain the historical 0/1 auto-detection.

        ranef_factorization : {'mean_field', 'structured'}, optional
            Random-effect variational factorization. The default
            'mean_field' preserves historical bayes_traj behavior.
            'structured' uses q(z_i) q(b_i | z_i), so the class-conditional
            random-effect posterior is not attenuated by the current class
            responsibility. Binary targets without random effects are also
            supported through a variational logistic likelihood.

        ranef_cov_mode : {'fixed', 'estimate', 'staged'}, optional
            In structured mode, either keep the supplied random-effect
            covariance fixed, estimate a common covariance per Gaussian
            outcome from E[b b^T], or use 'staged': first optimize with D
            fixed until the ELBO objective converges, then release D and
            continue until the post-release objective converges. 'estimate'
            and 'staged' are unavailable with the historical mean-field
            factorization.

        ranef_cov_min_eig : float, optional
            Minimum eigenvalue imposed on an estimated random-effect
            covariance matrix.

        structured_tol_elbo_rel : float or None, optional
            If specified in structured mode, permit early stopping when the
            relative ELBO change and parameter-change tolerances are met.
            None preserves fixed-iteration behavior.

        structured_tol_r, structured_tol_w, structured_tol_lambda : float
            Structured-mode convergence tolerances for responsibilities,
            coefficient posterior means, and expected residual precisions.

        structured_tol_ranef_cov : float
            Convergence tolerance for the maximum absolute change in the
            estimated random-effect covariance (used only with
            ranef_cov_mode='estimate').

        structured_min_iters : int
            Minimum number of structured iterations before convergence can be
            declared.

        structured_r_damping : float
            Damping in (0,1] for structured responsibility updates.

        ranef_cov_warmup_iters : int
            In structured mode with estimated random-effect covariance, hold
            the supplied covariance fixed for this many initial iterations
            before covariance updates begin. This prevents early global-model
            residuals from being immediately absorbed as random-effect
            variance.
        """
        if traj_probs_weight is not None:
            assert traj_probs_weight >= 0 and traj_probs_weight <=1, \
                "Invalid traj_probs_weightd value"

        if ranef_factorization not in ('mean_field', 'structured'):
            raise ValueError("ranef_factorization must be 'mean_field' or 'structured'")
        if ranef_cov_mode not in ('fixed', 'estimate', 'staged'):
            raise ValueError(
                "ranef_cov_mode must be 'fixed', 'estimate', or 'staged'")
        if ranef_cov_mode in ('estimate', 'staged') and            ranef_factorization != 'structured':
            raise ValueError(
                "ranef_cov_mode='estimate'/'staged' requires "
                "ranef_factorization='structured'")
        if ranef_cov_mode == 'staged' and structured_tol_elbo_rel is None:
            raise ValueError(
                "ranef_cov_mode='staged' requires structured_tol_elbo_rel")
        if ranef_cov_min_eig <= 0:
            raise ValueError("ranef_cov_min_eig must be > 0")
        if structured_min_iters < 1:
            raise ValueError("structured_min_iters must be >= 1")
        if structured_r_damping <= 0 or structured_r_damping > 1:
            raise ValueError("structured_r_damping must be in (0,1]")
        if ranef_cov_warmup_iters < 0:
            raise ValueError("ranef_cov_warmup_iters must be >= 0")

        if ranef_factorization == 'mean_field' and target_ranef_predictors is not None:
            raise NotImplementedError(
                'target-specific random-effect masks require structured factorization')
        if random_only_predictors and ranef_factorization != 'structured':
            raise ValueError(
                'random-only predictors require structured random-effect inference')

        self.ranef_factorization_ = ranef_factorization
        self.ranef_cov_strategy_ = ranef_cov_mode
        self.ranef_cov_stage_ = 'fixed' if ranef_cov_mode == 'staged' else ranef_cov_mode
        self.ranef_cov_mode_ = self.ranef_cov_stage_
        self.ranef_cov_release_iteration_ = None
        self.ranef_cov_initial_ = None
        self.staged_covariance_diagnostics_ = None
        self.fit_complete_ = False
        self.ranef_cov_min_eig_ = float(ranef_cov_min_eig)
        self.structured_tol_elbo_rel_ = structured_tol_elbo_rel
        self.structured_tol_r_ = float(structured_tol_r)
        self.structured_tol_w_ = float(structured_tol_w)
        self.structured_tol_lambda_ = float(structured_tol_lambda)
        self.structured_tol_ranef_cov_ = float(structured_tol_ranef_cov)
        self.structured_min_iters_ = int(structured_min_iters)
        self.structured_r_damping_ = float(structured_r_damping)
        self.ranef_cov_warmup_iters_ = int(ranef_cov_warmup_iters)
        self.inference_history_ = []
        self.structured_occupancy_diagnostics_ = None
        self.objective_converged_ = None
        self.parameter_converged_ = False
        self.converged_ = False
        self.fit_complete_ = False
        self.n_iter_ = 0
        self.fit_segment_ = 0

        self.X_ = torch.tensor(df[predictor_names].values, dtype=torch.float64)
        self.Y_ = torch.tensor(df[target_names].values, dtype=torch.float64)

        assert len(set(target_names)) == len(target_names), \
            "Duplicate target name found"
        self.target_names_ = target_names


        assert len(set(predictor_names)) == len(predictor_names), \
            "Duplicate predictor name found"

        self._set_predictor_partition(
            predictor_names=predictor_names,
            shared_predictor_names=shared_predictor_names,
            target_names=target_names,
            target_traj_predictors=target_traj_predictors,
            target_shared_predictors=target_shared_predictors,
            random_only_predictors=random_only_predictors)

        assert self.w_mu0_.shape[0] == self.X_.shape[1], \
          "Dimension mismatch between mu_ and X_"
        assert self.X_.shape[0] == self.Y_.shape[0], \
          "X_ and Y_ do not have the same number of samples"        
        
        self.N_ = self.X_.shape[0]
        self.M_ = self.X_.shape[1]
        self.D_ = self.Y_.shape[1]
        self._configure_target_random_effects(target_ranef_predictors)

        # A random-only column must genuinely be backed by a subject-level
        # random effect in at least one target. Never silently turn it into
        # a discarded column when the prior's ranef mask is absent.
        for name in self.random_only_predictor_names_:
            idx = self.predictor_names_.index(name)
            if not np.any(self.target_ranef_predictor_mask_[:, idx]):
                raise ValueError(
                    f'Random-only predictor {name!r} is not enabled as a random '
                    'effect for any target; check prior --ranefs and '
                    '--target_ranefs')

        self.num_binary_targets_ = 0
        explicitly_binary = set(binary_target_names or [])
        unknown_binary = explicitly_binary - set(self.target_names_)
        if unknown_binary:
            raise ValueError(f'Unknown binary targets: {sorted(unknown_binary)}')
        for d, tt in enumerate(self.target_names_):
            observed = self.Y_[~torch.isnan(self.Y_[:, d]), d]
            is_binary = bool(observed.numel() and
                             torch.all((observed == 0) | (observed == 1)))
            if tt in explicitly_binary:
                if observed.numel() and not is_binary:
                    raise ValueError(f'Explicit binary target {tt} contains values outside 0/1')
                is_binary = True
            if is_binary:
                self.target_type_[d] = 'binary'
                self.num_binary_targets_ += 1
            else:
                self.target_type_[d] = 'gaussian'

        if ranef_factorization == 'structured':
            for dd, tt in enumerate(self.target_names_):
                if self.target_type_[dd] == 'binary' and len(self._ranef_ids_for_target(dd)):
                    raise NotImplementedError(
                        f'Structured binary target {tt} cannot have random effects; '
                        'use --target_ranefs TARGET: to disable them')

        # Optional constrained-refinement mode: freeze global parameters for
        # selected targets while still updating local random effects, mixture
        # weights, and trajectory responsibilities.  This is intentionally
        # target-level rather than coefficient-level so an imported backbone
        # can be held fixed cleanly.
        if freeze_target_names is None:
            freeze_target_names = []
        freeze_target_names = list(freeze_target_names)
        unknown_frozen = sorted(set(freeze_target_names) - set(self.target_names_))
        if unknown_frozen:
            raise ValueError(
                f'Unknown freeze_target_names: {unknown_frozen}')
        self.freeze_target_names_ = freeze_target_names
        self.frozen_target_mask_ = np.array(
            [tt in set(freeze_target_names) for tt in self.target_names_],
            dtype=bool)
        if lambda_a is not None:
            self.lambda_a_ = torch.from_numpy(lambda_a).double()
        else:
            self.lambda_a_ is None
            
        if lambda_b is not None:
            self.lambda_b_ = torch.from_numpy(lambda_b).double()
        else:
            self.lambda_b_ is None
            
        if w_mu is not None:
            self.w_mu_ = torch.from_numpy(w_mu).double()
        else:
            self.w_mu_ = None

        if w_mu_fixed is not None:
            self.fixed_ids_ = ~torch.isnan(w_mu_fixed)
            self.w_mu_fixed_ = w_mu_fixed
            self.w_var_fixed_ = \
                torch.finfo(torch.float64).tiny*\
                torch.ones([self.M_, self.D_, self.K_])

        if w_mu0_override is not None:
            self.w_mu0_override_ = w_mu0_override
        if w_var0_override is not None:
            self.w_var0_override_ = w_var0_override            
            
        if w_var is not None:
            self.w_var_ = torch.from_numpy(w_var).double()
        else:
            self.w_var_ is None
        
        if v_a is not None:
            if torch.is_tensor(v_a):                
                self.v_a_ = v_a.clone().detach()
            else:
                self.v_a_ = torch.from_numpy(v_a).double()                
        else:
            self.v_a_ = None
            
        if v_b is not None:
            if torch.is_tensor(v_b):
                self.v_b_ = v_b.clone().detach()
            else:
                self.v_b_ = torch.from_numpy(v_b).double()
        else:
            self.v_b_ = None
            
        if R is not None:
            self.R_ = torch.from_numpy(R).double()
        else:
            R = None

        self.df_ = df

        # df_helper_ is introduced as a data structure that will facilitate
        # tallying the likelihood terms during the update of Z parameters.
        # It has a column that mirrors the subject ID of the input df and will
        # enable grouped tallying of likelihood terms. It is initialized here,
        # and it is updated with each call to 'update_z'.
        self.df_helper_ = pd.DataFrame(df[[groupby]])
        for k in range(self.K_):
            self.df_helper_['like_accum_' + str(k)] = np.nan*np.zeros(self.N_)

        self.G_ = self.N_
        self.gb_ = None        
        if groupby is not None:
            self.gb_ = self.df_helper_.groupby(groupby)
            self.G_ = self.gb_.ngroups

        self._set_N_to_G_index_map()
        self._set_group_first_index(self.df_, self.gb_)
        
        #-----------------------------------------------------------------------
        # If ranefs specified, precompute necessary quantities for speed
        #-----------------------------------------------------------------------
        if self.ranef_indices_ is not None:
            num_ranefs = int(np.sum(self.ranef_indices_))
            
            # Precompute the outer product of the predictors, which will be reused
            if self.G_ == self.N_:
                raise RuntimeError("Specified random effects, but no groups")

            X_outer = torch.einsum('ij,ik->ijk', self.X_[:, self.ranef_indices_],
                                   self.X_[:, self.ranef_indices_])
            self.G_r_r_ = torch.zeros([self.G_, num_ranefs, num_ranefs])
            inc = 0
            for ii, vv in enumerate(self.gb_.groups.values()):
                self.G_r_r_[ii, :, :] = torch.sum(X_outer[vv, :, :], axis=0)

            self.invSig0_ = {}
            for dd, tt in enumerate(self.target_names_):
                if len(self._ranef_ids_for_target(dd)) == 0:
                    continue
                cov = torch.as_tensor(self.Sig0_[tt], dtype=torch.float64)
                self.invSig0_[tt] = torch.inverse(cov)
                
        # This is the random effects tensor. It will be used no matter what --
        # if random effects have been specified, it will be updated during
        # inference. If not, it will remain zero.
        self.u_mu_ = torch.zeros((self.G_, self.D_, self.K_, self.M_),
                                 dtype=torch.float64)
        self.u_Sig_ = \
            1e-20*torch.ones((self.G_, self.D_, self.K_, self.M_, self.M_), \
                             dtype=torch.float64)
        
        # w_covmat_ is used for binary target variables. The EM algorithm
        # that is used to estimate w_mu_ and w_var_ for binary targets
        # actually gives us a full covariance matrix which we take advantage
        # of when performing sampling based estimates elsewhere. Although
        # we only need/have w_covmat_ for binary targets, we allocate space
        # over all dimensions, D, to make implementation clearer (i.e. when
        # we iterate over D)
        self.w_covmat_ = torch.full([self.M_, self.M_, self.D_, self.K_],
                                    torch.tensor(float('nan'))).double()


        if self.ranef_factorization_ == 'structured':
            # A binary target may contribute to responsibilities without a
            # subject-specific random effect. Gaussian q(b_i | z_i) remains
            # class-conditional for targets where random effects are enabled.
            for dd, tt in enumerate(self.target_names_):
                if self.target_type_[dd] == 'binary':
                    if len(self._ranef_ids_for_target(dd)):
                        raise NotImplementedError(
                            f'Structured binary target {tt} cannot have random effects; '
                            'use --target_ranefs TARGET: to disable them')
                    if getattr(self, 'fixed_ids_', None) is not None and \
                            torch.any(self.fixed_ids_[:, dd, :]):
                        raise NotImplementedError(
                            f'Binary --fix coefficients are not supported for {tt}')
            self._initialize_structured_random_effect_state()
            if self.ranef_cov_strategy_ == 'staged':
                self.ranef_cov_initial_ = {
                    tt: self._get_structured_ranef_cov(tt).clone().detach()
                    for dd, tt in enumerate(self.target_names_)
                    if len(self._ranef_ids_for_target(dd)) > 0}
                self.staged_covariance_diagnostics_ = {
                    'strategy': 'staged',
                    'initial_covariance': {
                        tt: self.ranef_cov_initial_[tt].detach().cpu().numpy().tolist()
                        for tt in self.ranef_cov_initial_},
                    'release_iteration': None,
                    'fixed_phase_final_elbo': None,
                    'final_stage': 'fixed',
                    'final_elbo': None,
                    'fit_complete': False,
                }

        print("Initializing parameters...")
        self.init_traj_params(traj_probs)

        # The prior over the residual precision can get overwhelmed by the
        # data -- so much so that residual precision posteriors can wind up
        # in regimes that have near-zero mass in the prior. Given this, we
        # scale the prior params (essentially lowering the variance of the
        # prior) by an amount proportional to the number of subjects in the
        # data set. Note that this step needs to be done AFTER
        # init_traj_params, which uses the original prior to randomly
        # initialize trajectory precisions.
        self.lambda_a0_mod_ = self.lambda_a0_*self.prec_prior_weight_
        self.lambda_b0_mod_ = self.lambda_b0_*self.prec_prior_weight_

        if self.v_a_ is None:
            self.v_a_ = torch.ones(self.K_)
    
        if self.v_b_ is None:
            self.v_b_ = self.alpha_*torch.ones(self.K_)
    
        if self.R_ is None:
            if num_init_trajs is None:
                self.init_R_mat(traj_probs, traj_probs_weight)
            else:
                for ii in range(100):
                    if traj_probs is None:
                        traj_probs = np.zeros(self.K_)
                        traj_probs[0:num_init_trajs] = 1./num_init_trajs
                    if traj_probs_weight is None:
                        traj_probs_weight = 1.
                    self.init_R_mat(traj_probs, traj_probs_weight)
                    if torch.sum(self.sig_trajs_).item() == num_init_trajs:
                        break

        if self.ranef_factorization_ == 'structured':
            # A legacy random initializer can supply unnormalized truncated
            # group weights. q(z) must be a probability distribution BEFORE
            # the initial ELBO is evaluated, not just after the first update.
            rg = self._get_group_responsibilities()
            rg_total = torch.sum(rg, dim=1, keepdim=True)
            if torch.any(~torch.isfinite(rg_total)) or torch.any(rg_total <= 0):
                raise ValueError('Invalid starting group responsibilities')
            rg = rg / rg_total
            g_idx = torch.as_tensor(self.N_to_G_index_map_, dtype=torch.long)
            self.R_ = rg[g_idx, :]
            # In structured DP mode K is a truncation ceiling, not an enforced
            # number of occupied trajectories. ``num_init_trajs`` influences
            # initialization only. Keep every truncated component available
            # throughout VI so a low-mass component can later revive.
            self.sig_trajs_ = torch.ones(self.K_, dtype=torch.bool)
            self.fit_coordinate_ascent_structured(
                iters, verbose, weights_only, iteration_offset=0)
        else:
            self.fit_coordinate_ascent(iters, verbose, weights_only)


    def continue_structured_fit(self, iters=100, verbose=False,
                                weights_only=False,
                                ranef_cov_mode=None,
                                ranef_cov_min_eig=None,
                                structured_tol_elbo_rel=None,
                                structured_tol_r=None,
                                structured_tol_w=None,
                                structured_tol_lambda=None,
                                structured_tol_ranef_cov=None,
                                structured_min_iters=None,
                                structured_r_damping=None,
                                ranef_cov_warmup_iters=None,
                                reset_history=False):
        """Continue VI from the current saved structured-model state.

        Unlike :meth:`fit`, this method does not reinitialize responsibilities,
        regression coefficients, residual precisions, stick parameters, or
        random-effect covariance. It is intended for staged fitting, e.g. first
        stabilizing a fixed-covariance structured DP fit and subsequently
        enabling ``ranef_cov_mode='estimate'``.

        ``iters`` is the number of *additional* iterations. History is appended
        by default and iteration numbers continue from ``n_iter_``.
        """
        if getattr(self, 'ranef_factorization_', 'mean_field') != 'structured':
            raise ValueError(
                'continue_structured_fit requires a structured model')
        if iters < 1:
            raise ValueError('iters must be >= 1')

        if ranef_cov_mode is not None:
            if ranef_cov_mode not in ('fixed', 'estimate', 'staged'):
                raise ValueError(
                    "ranef_cov_mode must be 'fixed', 'estimate', or 'staged'")
            if ranef_cov_mode == 'staged' and                self.structured_tol_elbo_rel_ is None and                structured_tol_elbo_rel is None:
                raise ValueError(
                    "ranef_cov_mode='staged' requires structured_tol_elbo_rel")
            self.ranef_cov_strategy_ = ranef_cov_mode
            if ranef_cov_mode == 'staged':
                self.ranef_cov_mode_ = 'fixed'
                self.ranef_cov_stage_ = 'fixed'
                self.ranef_cov_release_iteration_ = None
                self.ranef_cov_initial_ = {
                    tt: self._get_structured_ranef_cov(tt).clone().detach()
                    for dd, tt in enumerate(self.target_names_)
                    if len(self._ranef_ids_for_target(dd)) > 0}
                self.staged_covariance_diagnostics_ = {
                    'strategy': 'staged',
                    'initial_covariance': {
                        tt: self.ranef_cov_initial_[tt].detach().cpu().numpy().tolist()
                        for tt in self.ranef_cov_initial_},
                    'release_iteration': None,
                    'fixed_phase_final_elbo': None,
                    'final_stage': 'fixed',
                    'final_elbo': None,
                    'fit_complete': False,
                }
            else:
                self.ranef_cov_mode_ = ranef_cov_mode
                self.ranef_cov_stage_ = ranef_cov_mode
                self.ranef_cov_release_iteration_ = None
        if ranef_cov_min_eig is not None:
            if ranef_cov_min_eig <= 0:
                raise ValueError('ranef_cov_min_eig must be > 0')
            self.ranef_cov_min_eig_ = float(ranef_cov_min_eig)
        if structured_tol_elbo_rel is not None:
            self.structured_tol_elbo_rel_ = float(structured_tol_elbo_rel)
        if structured_tol_r is not None:
            self.structured_tol_r_ = float(structured_tol_r)
        if structured_tol_w is not None:
            self.structured_tol_w_ = float(structured_tol_w)
        if structured_tol_lambda is not None:
            self.structured_tol_lambda_ = float(structured_tol_lambda)
        if structured_tol_ranef_cov is not None:
            self.structured_tol_ranef_cov_ = float(
                structured_tol_ranef_cov)
        if structured_min_iters is not None:
            if structured_min_iters < 1:
                raise ValueError('structured_min_iters must be >= 1')
            self.structured_min_iters_ = int(structured_min_iters)
        if structured_r_damping is not None:
            if structured_r_damping <= 0 or structured_r_damping > 1:
                raise ValueError('structured_r_damping must be in (0,1]')
            self.structured_r_damping_ = float(structured_r_damping)
        if ranef_cov_warmup_iters is not None:
            if ranef_cov_warmup_iters < 0:
                raise ValueError('ranef_cov_warmup_iters must be >= 0')
            self.ranef_cov_warmup_iters_ = int(ranef_cov_warmup_iters)

        # Older pickles can be continued after reconstructing the ordered group
        # representative rows introduced in v5.
        self._ensure_group_first_row_by_group()

        if reset_history:
            self.inference_history_ = []
            iteration_offset = 0
            self.n_iter_ = 0
            self.fit_segment_ = 0
        else:
            iteration_offset = int(getattr(self, 'n_iter_', 0))
            self.fit_segment_ = int(getattr(self, 'fit_segment_', 0)) + 1

        # Convergence flags describe the current continuation segment/final
        # state, not an earlier segment from the loaded pickle.
        self.objective_converged_ = None
        self.parameter_converged_ = False
        self.converged_ = False
        self.fit_complete_ = False
        self.sig_trajs_ = torch.ones(self.K_, dtype=torch.bool)
        self.fit_coordinate_ascent_structured(
            int(iters), verbose, weights_only,
            iteration_offset=iteration_offset)
        return self


    def _set_N_to_G_index_map(self):
        """The N_to_G_index_map is an N-dimensional vector where each entry is
        an index value for 0 to (G-1). It is an index mapping that indicates
        how to repeat entries of G-dimensional objects for operation
        compatibility with N-dimensional objects.
        """
        self.N_to_G_index_map_ = np.arange(self.N_)
        if self.gb_ is not None:
            for ii, (kk, vv) in enumerate(self.gb_.groups.items()):
                self.N_to_G_index_map_[vv] = ii
        
    def fit_coordinate_ascent(self, iters, verbose, weights_only=False):
        """This function contains the iteratrion loop for mean-field 
        variational inference using coordinate ascent
    
        Parameters
        ----------
        iters : int, optional
            Number of variational inference iterations to run.
    
        verbose : bool, optional
            If true, a printout of the sum along rows of the R_ matrix will
            be provided during optimization. This sum indicates how many data
            instances are being assigned to each of the K possible
            trajectories.
    
        weights_only : bool, optional
            If true, the fitting routine will be fored to only optimize the 
            trajectory weights. The assumption is that the specified prior file 
            contains previously modeled trajectory information, and that those 
            trajectories should be used for the current fit. This option can be 
            useful if a model learned from one cohort is applied to another 
            cohort, where it is possible that the relative proportions of 
            different trajectory subgroups differs. By using this flag, the 
            proportions of previously determined trajectory subgroups will be 
            determined for the current data set.
        """
        inc = 0
        while inc < iters:
            inc += 1
            self.n_iter_ = inc
            
            self.update_v()
            if (self.ranef_indices_ is not None):
                if np.sum(self.ranef_indices_) > 0:
                    self.update_u()
                    self.recenter_random_effects()
            if self.num_binary_targets_ > 0:
                self.update_w_logistic(em_iters=1)
            if (self.D_ - self.num_binary_targets_ > 0) and \
               (not weights_only):
                self.update_w_gaussian()
                self.recenter_random_effects()
                self.update_lambda()
            self.R_ = self.update_z(self.X_, self.Y_)

            self.sig_trajs_ = torch.max(self.R_, dim=0).values > self.prob_thresh_

            if verbose:
                torch.set_printoptions(precision=2)
                print(f"iter {inc}, {torch.sum(self.R_, dim=0).numpy()}")
                
    # ------------------------------------------------------------------
    # Structured Gaussian random-effect variational inference
    # ------------------------------------------------------------------
    def _initialize_structured_random_effect_state(self):
        """Initialize target-specific structured random-effect state."""
        self.ranef_cov_ = {}
        self.inv_ranef_cov_ = {}
        self.G_r_r_by_target_ = {}
        self.group_nobs_by_target_ = torch.zeros(
            (self.D_, self.G_), dtype=torch.float64)
        group_index = torch.as_tensor(self.N_to_G_index_map_, dtype=torch.long)
        union_ids = np.where(self.ranef_indices_)[0] if self.ranef_indices_ is not None else np.array([], dtype=int)

        for dd, tt in enumerate(self.target_names_):
            ranef_ids = self._ranef_ids_for_target(dd)
            q = len(ranef_ids)
            mask = ~torch.isnan(self.Y_[:, dd])
            g = group_index[mask]
            ones = torch.ones(int(torch.sum(mask)), dtype=torch.float64)
            if len(g) > 0:
                self.group_nobs_by_target_[dd].index_add_(0, g, ones)

            if q == 0:
                empty_holder = torch.zeros(
                    (self.G_, 0, 0), dtype=torch.float64)
                self.G_r_r_by_target_[tt] = empty_holder
                # Historical structured tests/code indexed this cache by
                # integer target id.  Keep both aliases pointing to the same
                # tensor while target-name lookup remains the canonical path.
                self.G_r_r_by_target_[dd] = empty_holder
                continue

            if self.Sig0_ is None or tt not in self.Sig0_:
                raise ValueError(f'Missing random-effect covariance Sig0 for target {tt}')
            cov = self.Sig0_[tt]
            cov = torch.as_tensor(cov, dtype=torch.float64).clone().detach()
            if cov.shape == (len(union_ids), len(union_ids)) and q != len(union_ids):
                pos = [int(np.where(union_ids == rid)[0][0]) for rid in ranef_ids]
                cov = cov[np.ix_(pos, pos)]
            if tuple(cov.shape) != (q, q):
                raise ValueError(
                    f'Sig0[{tt}] has shape {tuple(cov.shape)} but target requires {(q, q)}')
            torch.linalg.cholesky(cov)
            self.ranef_cov_[tt] = cov
            self.inv_ranef_cov_[tt] = torch.inverse(cov)

            z = self.X_[mask, :][:, ranef_ids]
            outer = torch.einsum('ni,nj->nij', z, z)
            holder = torch.zeros((self.G_, q, q), dtype=torch.float64)
            if len(g) > 0:
                holder.index_add_(0, g, outer)
            self.G_r_r_by_target_[tt] = holder
            # Backward-compatible integer target-id alias.
            self.G_r_r_by_target_[dd] = holder

    def _get_structured_ranef_cov(self, target_name):
        if hasattr(self, 'ranef_cov_') and target_name in self.ranef_cov_:
            return self.ranef_cov_[target_name]
        cov = self.Sig0_[target_name]
        return cov.double() if torch.is_tensor(cov) else \
            torch.tensor(cov, dtype=torch.float64)

    def _expected_log_stick_weights(self):
        v_a = self.v_a_.double()
        v_b = self.v_b_.double()
        elogv = torch.digamma(v_a) - torch.digamma(v_a + v_b)
        elog1m = torch.digamma(v_b) - torch.digamma(v_a + v_b)
        out = elogv.clone()
        for kk in range(1, self.K_):
            out[kk] += torch.sum(elog1m[:kk])
        return out

    def get_structured_occupancy_diagnostics(self, tail_components=3):
        """Posterior DP occupancy and truncation diagnostics.

        No threshold from this method feeds back into optimization. The
        expected occupied-component count uses the variational posterior
        probability that at least one subject occupies each component:

            P(n_k > 0) = 1 - prod_i (1 - r_ik).

        ``map_occupied_k`` and the number of components with expected
        membership >= 1 are descriptive integer summaries only.
        """
        if getattr(self, 'ranef_factorization_', 'mean_field') != 'structured':
            raise RuntimeError(
                'Structured occupancy diagnostics require structured mode')
        rg = self._get_group_responsibilities().double()
        n_eff = torch.sum(rg, dim=0)
        # Numerically stable probability that a component is empty under the
        # factorized q(z). Clamp only for log1p stability; this is diagnostic.
        rr = torch.clamp(rg, min=0.0, max=1.0 - 1e-15)
        log_p_empty = torch.sum(torch.log1p(-rr), dim=0)
        p_occupied = 1.0 - torch.exp(log_p_empty)

        map_ids = torch.argmax(rg, dim=1)
        map_counts = torch.bincount(map_ids, minlength=self.K_).double()

        va = self.v_a_.double()
        vb = self.v_b_.double()
        ev = va / (va + vb)
        e1m = vb / (va + vb)
        expected_weights = torch.zeros(self.K_, dtype=torch.float64)
        remaining = torch.tensor(1.0, dtype=torch.float64)
        for kk in range(self.K_):
            expected_weights[kk] = remaining * ev[kk]
            remaining = remaining * e1m[kk]

        tail_n = int(min(builtins.max(1, tail_components), self.K_))
        out = {
            'truncation_k': int(self.K_),
            'expected_occupied_k': float(torch.sum(p_occupied)),
            'map_occupied_k': int(torch.sum(map_counts > 0)),
            'n_eff_ge_1_k': int(torch.sum(n_eff >= 1.0)),
            'effective_membership': n_eff.detach().cpu().numpy().tolist(),
            'probability_occupied': p_occupied.detach().cpu().numpy().tolist(),
            'map_counts': map_counts.detach().cpu().numpy().astype(int).tolist(),
            'expected_stick_weights': expected_weights.detach().cpu().numpy().tolist(),
            'residual_stick_mass_beyond_truncation': float(remaining),
            'tail_components_reported': tail_n,
            'tail_expected_membership': float(torch.sum(n_eff[-tail_n:])),
            'tail_expected_stick_weight': float(torch.sum(expected_weights[-tail_n:])),
        }
        return out

    def get_reportable_trajectory_ids(self, min_effective_membership=1.0):
        """Return trajectory IDs appropriate for summaries and visualization.

        In historical mean-field models ``sig_trajs_`` represented the set of
        components retained by hard pruning. Structured DP inference deliberately
        keeps every component in the truncation alive, so ``sig_trajs_`` is not
        an occupancy estimate there. For structured fits this method instead
        returns components whose posterior effective membership
        ``sum_i q(z_i=k)`` is at least ``min_effective_membership``.

        The threshold is descriptive only and never feeds back into inference.
        """
        if getattr(self, 'ranef_factorization_', 'mean_field') == 'structured':
            occ = self.get_structured_occupancy_diagnostics()
            n_eff = np.asarray(occ['effective_membership'], dtype=float)
            ids = np.where(n_eff >= float(min_effective_membership))[0]
            # A pathological tiny-data fit can have every n_eff < 1. Preserve
            # at least the MAP-occupied components for reporting in that case.
            if ids.size == 0:
                ids = np.where(np.asarray(occ['map_counts']) > 0)[0]
            return ids.astype(int)
        sig = self.sig_trajs_.detach().cpu().numpy()             if torch.is_tensor(self.sig_trajs_) else np.asarray(self.sig_trajs_)
        return np.where(sig)[0].astype(int)

    def get_reportable_trajectory_mask(self, min_effective_membership=1.0):
        """Boolean K-vector corresponding to ``get_reportable_trajectory_ids``."""
        mask = np.zeros(self.K_, dtype=bool)
        mask[self.get_reportable_trajectory_ids(min_effective_membership)] = True
        return mask

    @staticmethod
    def _expected_log_stick_weights_from_params(v_a, v_b):
        v_a = v_a.double()
        v_b = v_b.double()
        elogv = torch.digamma(v_a) - torch.digamma(v_a + v_b)
        elog1m = torch.digamma(v_b) - torch.digamma(v_a + v_b)
        out = elogv.clone()
        for kk in range(1, v_a.shape[0]):
            out[kk] += torch.sum(elog1m[:kk])
        return out

    def _structured_new_data_local_state(self, df, gb_col=None):
        """Compute class-conditional local states for new data with target masks."""
        if getattr(self, 'ranef_factorization_', 'mean_field') != 'structured':
            raise RuntimeError('New-data local random-effect inference requires structured mode')
        # Binary targets contribute their expected Bernoulli log-likelihood
        # bound; the Gaussian local q(b|z) is unchanged for other targets.
        missing_predictors = [c for c in self.predictor_names_ if c not in df.columns]
        if missing_predictors:
            raise ValueError('New data are missing required predictor columns: ' + ', '.join(missing_predictors))
        x = torch.tensor(df[self.predictor_names_].values, dtype=torch.float64)
        y_np = np.full((df.shape[0], self.D_), np.nan, dtype=float)
        for dd, target in enumerate(self.target_names_):
            if target in df.columns:
                y_np[:, dd] = pd.to_numeric(df[target], errors='coerce').to_numpy(dtype=float)
        y = torch.tensor(y_np, dtype=torch.float64)
        n = x.shape[0]
        if gb_col is None:
            group_index = torch.arange(n, dtype=torch.long)
            group_labels = np.asarray(df.index)
            g_count = n
        else:
            codes, uniques = pd.factorize(df[gb_col], sort=False)
            if np.any(codes < 0):
                raise ValueError('Missing values in group column are not supported')
            group_index = torch.tensor(codes, dtype=torch.long)
            group_labels = np.asarray(uniques)
            g_count = len(uniques)

        scores = torch.zeros((g_count, self.K_), dtype=torch.float64)
        local_u_mu = torch.zeros((g_count, self.D_, self.K_, self.M_), dtype=torch.float64)
        local_u_Sig = torch.zeros((g_count, self.D_, self.K_, self.M_, self.M_), dtype=torch.float64)

        for dd, tt in enumerate(self.target_names_):
            mask = ~torch.isnan(y[:, dd])
            xm, ym, gm = x[mask], y[mask, dd], group_index[mask]
            if self.target_type_[dd] == 'binary':
                if ym.numel() and not torch.all((ym == 0) | (ym == 1)):
                    raise ValueError(f'Binary target {tt} has non-binary new-data values')
                ll = self._structured_binary_bound(xm, ym, dd)
                scores.index_add_(0, gm, ll)
                continue
            shared_mean = self._get_gaussian_shared_mean(xm, dd)
            traj_mean = self._get_gaussian_traj_mean(xm, dd)

            shared_var = torch.zeros(xm.shape[0], dtype=torch.float64)
            sp = self._shared_positions_for_target(dd)
            si = self._shared_predictor_ids_for_target(dd)
            if len(si) > 0:
                shared_var = torch.sum(
                    xm[:, si] ** 2 * self.w_var_shared_[sp, dd].unsqueeze(0), dim=1)
            ti = self._traj_ids_for_target(dd)
            if len(ti) > 0:
                traj_var = torch.sum(
                    xm[:, None, ti] ** 2 * self.w_var_[ti, dd, :].T[None, :, :], dim=2)
            else:
                traj_var = torch.zeros((xm.shape[0], self.K_), dtype=torch.float64)

            ranef_ids = self._ranef_ids_for_target(dd)
            q = len(ranef_ids)
            if q > 0:
                zm = xm[:, ranef_ids]
                ztz = torch.zeros((g_count, q, q), dtype=torch.float64)
                if zm.shape[0] > 0:
                    ztz.index_add_(0, gm, torch.einsum('ni,nj->nij', zm, zm))
                prior_cov = self._get_structured_ranef_cov(tt)
                prior_inv = torch.inverse(prior_cov)
            else:
                zm = None
                prior_cov = None
                prior_inv = None

            for kk in range(self.K_):
                prec = self.lambda_a_[dd, kk] / self.lambda_b_[dd, kk]
                if q > 0:
                    residual = ym - shared_mean - traj_mean[:, kk]
                    ztr = torch.zeros((g_count, q), dtype=torch.float64)
                    if zm.shape[0] > 0:
                        ztr.index_add_(0, gm, zm * residual[:, None])
                    post_cov = torch.linalg.inv(prior_inv[None, :, :] + prec * ztz)
                    post_mean = torch.einsum('gab,gb->ga', post_cov, prec * ztr)
                    local_u_mu[:, dd, kk, ranef_ids] = post_mean
                    for aa, ia in enumerate(ranef_ids):
                        for bb, ib in enumerate(ranef_ids):
                            local_u_Sig[:, dd, kk, ia, ib] = post_cov[:, aa, bb]
                    bmean = torch.einsum('ni,ni->n', zm, post_mean[gm]) if xm.shape[0] else torch.zeros(0)
                    bvar = torch.einsum('ni,nij,nj->n', zm, post_cov[gm], zm) if xm.shape[0] else torch.zeros(0)
                    kl = self._gaussian_kl_zero_mean_prior(post_mean, post_cov, prior_cov)
                else:
                    bmean = torch.zeros(xm.shape[0], dtype=torch.float64)
                    bvar = torch.zeros(xm.shape[0], dtype=torch.float64)
                    kl = torch.zeros(g_count, dtype=torch.float64)

                if xm.shape[0] > 0:
                    resid2 = ym - shared_mean - traj_mean[:, kk] - bmean
                    esq = resid2 ** 2 + shared_var + traj_var[:, kk] + bvar
                    eloglam = torch.digamma(self.lambda_a_[dd, kk]) - torch.log(self.lambda_b_[dd, kk])
                    row_ll = 0.5 * (eloglam - np.log(2 * np.pi)) - 0.5 * prec * esq
                    grouped = torch.zeros(g_count, dtype=torch.float64)
                    grouped.index_add_(0, gm, row_ll)
                else:
                    grouped = torch.zeros(g_count, dtype=torch.float64)
                scores[:, kk] += grouped - kl

        return {'group_scores': scores, 'group_index': group_index,
                'group_labels': group_labels, 'u_mu': local_u_mu,
                'u_Sig': local_u_Sig, 'X': x, 'Y': y}

    def infer_new_data(self, df, gb_col=None, mode='strict', max_iters=100,
                       tol=1e-8, return_random_effects=True):
        """Infer trajectory membership for subjects not used to fit the model.

        Parameters
        ----------
        df : pandas.DataFrame
            New longitudinal data containing the model predictors and targets.

        gb_col : str, optional
            Subject/group identifier. If omitted, each row is treated as a
            separate subject.

        mode : {'strict', 'adapt_prevalence'}
            ``strict`` freezes all trained global quantities, including the
            fitted stick posterior, and estimates only local assignments and
            class-conditional random effects. ``adapt_prevalence`` also
            re-estimates the new cohort's stick posterior under the same alpha,
            while keeping fixed effects, residual precisions, and D fixed.

        max_iters : int
            Maximum q(z)/q(v) alternations for prevalence adaptation.

        tol : float
            Maximum absolute change in group responsibilities used to stop
            prevalence adaptation.

        return_random_effects : bool
            Include class-conditional local random-effect means/covariances.

        Returns
        -------
        result : dict
            Contains row-level and group-level responsibilities, group labels,
            and (optionally) class-conditional local random effects. For
            ``adapt_prevalence`` it also contains the test-cohort Beta stick
            parameters and local convergence diagnostics. The fitted model
            itself is not modified.
        """
        if mode not in ('strict', 'adapt_prevalence'):
            raise ValueError("mode must be 'strict' or 'adapt_prevalence'")
        local = self._structured_new_data_local_state(df, gb_col=gb_col)
        scores = local['group_scores']
        group_index = local['group_index']

        if mode == 'strict':
            elogw = self._expected_log_stick_weights()
            r_row = self._responsibilities_from_group_scores(
                scores, group_index, expected_log_weights=elogw)
            r_group = torch.softmax(scores + elogw[None, :], dim=1)
            v_a = self.v_a_.clone().detach()
            v_b = self.v_b_.clone().detach()
            n_iter = 1
            converged = True
            max_r_change = 0.0
        else:
            if int(max_iters) < 1:
                raise ValueError('max_iters must be >= 1')
            v_a = torch.ones(self.K_, dtype=torch.float64)
            v_b = torch.full(
                (self.K_,), float(self.alpha_), dtype=torch.float64)
            r_group = torch.softmax(
                scores + self._expected_log_stick_weights_from_params(
                    v_a, v_b)[None, :], dim=1)
            n_iter = 0
            converged = False
            max_r_change = np.inf
            for ii in range(int(max_iters)):
                n_iter = ii + 1
                old = r_group.clone()
                counts = torch.sum(r_group, dim=0)
                v_a = 1.0 + counts
                for kk in range(self.K_):
                    v_b[kk] = self.alpha_ + torch.sum(counts[kk + 1:])
                elogw = self._expected_log_stick_weights_from_params(v_a, v_b)
                r_group = torch.softmax(scores + elogw[None, :], dim=1)
                max_r_change = torch.max(torch.abs(r_group - old)).item()
                if max_r_change <= float(tol):
                    converged = True
                    break
            r_row = r_group[group_index, :]

        result = {
            'mode': mode,
            'R': r_row,
            'R_group': r_group,
            'group_labels': local['group_labels'],
            'group_index': group_index,
            'v_a': v_a,
            'v_b': v_b,
            'iterations': n_iter,
            'converged': converged,
            'max_responsibility_change': float(max_r_change),
        }
        if return_random_effects:
            result['u_mu'] = local['u_mu']
            result['u_Sig'] = local['u_Sig']

            # Also expose posterior-marginal random effects after averaging
            # over trajectory uncertainty.  For each group/target,
            #   E[b] = sum_k r_k m_k
            #   Var[b] = sum_k r_k (S_k + m_k m_k') - E[b]E[b]'.
            # The full M-dimensional matrices intentionally retain zeros in
            # non-random-effect predictor coordinates for API consistency.
            u_mu = local['u_mu']
            u_sig = local['u_Sig']
            marginal_mu = torch.einsum('gk,gdkm->gdm', r_group, u_mu)
            second = torch.einsum(
                'gk,gdkmn->gdmn', r_group, u_sig) + torch.einsum(
                'gk,gdkm,gdkn->gdmn', r_group, u_mu, u_mu)
            marginal_sig = second - torch.einsum(
                'gdm,gdn->gdmn', marginal_mu, marginal_mu)
            # Numerical symmetrization; mixture-moment arithmetic can leave
            # machine-precision asymmetry.
            marginal_sig = 0.5 * (
                marginal_sig + marginal_sig.transpose(-1, -2))
            result['u_mu_marginal'] = marginal_mu
            result['u_Sig_marginal'] = marginal_sig
            result['ranef_indices'] = (np.where(self.ranef_indices_)[0].astype(int)
                if self.ranef_indices_ is not None else np.array([], dtype=int))
            result['target_ranef_predictors'] = {
                tt: [self.predictor_names_[ii] for ii in self._ranef_ids_for_target(dd)]
                for dd, tt in enumerate(self.target_names_)}
            result['ranef_predictor_names'] = [
                self.predictor_names_[ii]
                for ii in result['ranef_indices']]
        return result

    def predict_random_effects(self, df, gb_col=None, mode='strict',
                               max_iters=100, tol=1e-8):
        """Public convenience API for new-subject local random effects.

        Returns the same structured inference result as :meth:`infer_new_data`,
        including q(z), class-conditional random-effect means/covariances, and
        optional test-cohort prevalence-adapted stick parameters. No fitted
        global trajectory parameter is modified.
        """
        return self.infer_new_data(
            df, gb_col=gb_col, mode=mode, max_iters=max_iters, tol=tol,
            return_random_effects=True)

    @staticmethod
    def _gaussian_kl_zero_mean_prior(mean, cov, prior_cov):
        """KL[N(mean,cov) || N(0,prior_cov)] for a leading batch."""
        q = mean.shape[-1]
        prior_inv = torch.inverse(prior_cov)
        sign_d, logdet_d = torch.linalg.slogdet(prior_cov)
        sign_s, logdet_s = torch.linalg.slogdet(cov)
        if sign_d <= 0 or torch.any(sign_s <= 0):
            raise RuntimeError("Random-effect covariance is not positive definite")
        tr = torch.einsum('ab,...ba->...', prior_inv, cov)
        quad = torch.einsum('...a,ab,...b->...', mean, prior_inv, mean)
        return 0.5 * (tr + quad - q + logdet_d - logdet_s)

    def update_u_structured(self):
        """Update q(b_i | z_i=k) with target-specific random-effect masks."""
        group_index_all = torch.as_tensor(self.N_to_G_index_map_, dtype=torch.long)
        for dd, tt in enumerate(self.target_names_):
            if self.target_type_[dd] != 'gaussian':
                continue
            ranef_ids = self._ranef_ids_for_target(dd)
            # Always clear this target so disabled coordinates cannot leak.
            self.u_mu_[:, dd, :, :] = 0.0
            self.u_Sig_[:, dd, :, :, :] = 1e-20
            if len(ranef_ids) == 0:
                continue
            mask = ~torch.isnan(self.Y_[:, dd])
            x = self.X_[mask, :]
            z = x[:, ranef_ids]
            y = self.Y_[mask, dd]
            g = group_index_all[mask]
            shared = self._get_gaussian_shared_mean(x, dd)
            traj = self._get_gaussian_traj_mean(x, dd)
            prior_inv = torch.inverse(self._get_structured_ranef_cov(tt))
            for kk in np.where(self.sig_trajs_)[0]:
                residual = y - shared - traj[:, kk]
                ztr = torch.zeros((self.G_, len(ranef_ids)), dtype=torch.float64)
                ztr.index_add_(0, g, z * residual[:, None])
                precision = self.lambda_a_[dd, kk] / self.lambda_b_[dd, kk]
                post_prec = prior_inv[None, :, :] + precision * self.G_r_r_by_target_[tt]
                post_cov = torch.linalg.inv(post_prec)
                post_mean = torch.einsum('gab,gb->ga', post_cov, precision * ztr)
                self.u_mu_[:, dd, kk, ranef_ids] = post_mean
                u_slice = self.u_Sig_[:, dd, kk, ranef_ids, :]
                u_slice[:, :, ranef_ids] = post_cov
                self.u_Sig_[:, dd, kk, ranef_ids, :] = u_slice

    def update_ranef_covariance_structured(self):
        """Estimate one covariance per Gaussian target using its active random effects."""
        if getattr(self, 'ranef_cov_mode_', 'fixed') != 'estimate':
            return
        r_group = self._get_group_responsibilities()
        active = np.where(self.sig_trajs_)[0]
        for dd, tt in enumerate(self.target_names_):
            if self.target_type_[dd] != 'gaussian':
                continue
            # Constrained refinement freezes imported target-level globals,
            # including the random-effect covariance D.  Subject-local
            # q(b_i | z_i=k) is still updated in update_u_structured().
            if self._target_is_frozen(dd):
                continue
            ranef_ids = self._ranef_ids_for_target(dd)
            if len(ranef_ids) == 0:
                continue
            observed = self.group_nobs_by_target_[dd] > 0
            if torch.sum(observed) == 0:
                continue
            numer = torch.zeros((len(ranef_ids), len(ranef_ids)), dtype=torch.float64)
            denom = torch.tensor(0.0, dtype=torch.float64)
            for kk in active:
                w = r_group[:, kk] * observed.double()
                mean = self.u_mu_[:, dd, kk, ranef_ids]
                cov = self.u_Sig_[:, dd, kk, :, :][:, ranef_ids, :][:, :, ranef_ids]
                second = cov + torch.einsum('gi,gj->gij', mean, mean)
                numer += torch.sum(w[:, None, None] * second, dim=0)
                denom += torch.sum(w)
            if denom <= 0:
                continue
            cov_new = numer / denom
            cov_new = 0.5 * (cov_new + cov_new.T)
            vals, vecs = torch.linalg.eigh(cov_new)
            vals = torch.clamp(vals, min=self.ranef_cov_min_eig_)
            cov_new = vecs @ torch.diag(vals) @ vecs.T
            self.ranef_cov_[tt] = cov_new
            self.inv_ranef_cov_[tt] = torch.inverse(cov_new)

    @staticmethod
    def _binary_jj_lambda(xi):
        """Jaakkola-Jordan curvature tanh(xi/2)/(4*xi), limit 1/8."""
        xi = torch.clamp(xi, min=0.0)
        safe = torch.clamp(xi, min=1e-12)
        exact = torch.tanh(0.5 * xi) / (4.0 * safe)
        # Even Taylor polynomial avoids loss of precision near zero.
        return torch.where(xi < 1e-4, 0.125 - xi**2 / 96.0, exact)

    @staticmethod
    def _normal_kl_full(mu, cov, mu0, prior_var):
        """KL of full-covariance q(w) against diagonal Normal prior."""
        if mu.numel() == 0:
            return mu.new_tensor(0.0)
        sign, logdet = torch.linalg.slogdet(cov)
        if sign <= 0 or torch.any(prior_var <= 0):
            raise RuntimeError('Binary posterior/prior covariance not positive definite')
        return 0.5 * (torch.sum(torch.diagonal(cov) / prior_var) +
                      torch.sum((mu - mu0)**2 / prior_var) - mu.numel() +
                      torch.sum(torch.log(prior_var)) - logdet)

    def _structured_binary_moments(self, x, d):
        """E[eta] and E[eta²] under independent Gaussian q(w_k), q(w_shared)."""
        ti = self._traj_ids_for_target(d)
        if len(ti):
            ids = torch.as_tensor(ti, dtype=torch.long)
            xt = x[:, ti]
            mean = xt @ self.w_mu_[ti, d, :]
            cov = torch.stack([
                self.w_covmat_[:, :, d, kk].index_select(
                    0, ids).index_select(1, ids)
                for kk in range(self.K_)], dim=-1)
            var = torch.einsum('np,pqk,nq->nk', xt, cov, xt)
        else:
            mean = torch.zeros((x.shape[0], self.K_), dtype=torch.float64)
            var = torch.zeros_like(mean)
        si = self._shared_predictor_ids_for_target(d)
        if len(si):
            sp = self._shared_positions_for_target(d)
            xs = x[:, si]
            mean = mean + (xs @ self.w_mu_shared_[sp, d])[:, None]
            var = var + (xs**2 @ self.w_var_shared_[sp, d])[:, None]
        second = mean**2 + torch.clamp(var, min=0.0)
        return mean, second

    def _structured_binary_bound(self, x, y, d):
        """Per-row/per-class expected Bernoulli log-likelihood lower bound."""
        if y.numel() and not torch.all((y == 0) | (y == 1)):
            raise ValueError(f'Binary target {self.target_names_[d]} must contain only 0/1/NaN')
        mean, second = self._structured_binary_moments(x, d)
        xi = torch.sqrt(torch.clamp(second, min=1e-12))
        curvature = self._binary_jj_lambda(xi)
        const = -torch.nn.functional.softplus(-xi) - xi / 2.0 + curvature * xi**2
        return (y[:, None] - 0.5) * mean - curvature * second + const

    def update_w_binary_structured(self):
        """Full-covariance variational logistic updates (no random effects).

        Alternates q(w_k) and q(w_shared) updates using a fixed quadratic
        Jaakkola-Jordan bound, then refreshes the local bound on demand.
        Missing targets contribute zero likelihood; no Gaussian precision
        posterior is used for binary targets.
        """
        for d, tt in enumerate(self.target_names_):
            if self.target_type_[d] != 'binary' or self._target_is_frozen(d):
                continue
            observed = ~torch.isnan(self.Y_[:, d])
            if not torch.any(observed):
                continue
            x, y = self.X_[observed, :], self.Y_[observed, d]
            r = self.R_[observed, :]
            mean, second = self._structured_binary_moments(x, d)
            lam = self._binary_jj_lambda(torch.sqrt(torch.clamp(second, min=1e-12)))
            ti = self._traj_ids_for_target(d)
            si = self._shared_predictor_ids_for_target(d)
            sp = self._shared_positions_for_target(d)
            xs = x[:, si]
            shared_mean = xs @ self.w_mu_shared_[sp, d] if len(si) else \
                torch.zeros(x.shape[0], dtype=torch.float64)
            if len(ti):
                xt = x[:, ti]
                all_prior_mu = self.w_mu0_[:, d, None].expand(-1, self.K_).clone()
                all_prior_var = self.w_var0_[:, d, None].expand(-1, self.K_).clone()
                if getattr(self, 'w_mu0_override_', None) is not None:
                    override = ~torch.isnan(self.w_mu0_override_[:, d, :])
                    all_prior_mu[override] = self.w_mu0_override_[:, d, :][override]
                    all_prior_var[override] = self.w_var0_override_[:, d, :][override]
                for kk in range(self.K_):
                    mu0 = all_prior_mu[ti, kk]
                    var0 = all_prior_var[ti, kk]
                    weight = 2.0 * r[:, kk] * lam[:, kk]
                    precision = torch.diag(1.0 / var0) + \
                        xt.T @ (weight[:, None] * xt)
                    covariance = torch.linalg.inv(precision)
                    rhs = mu0 / var0 + xt.T @ (
                        r[:, kk] * (y - 0.5 - 2.0 * lam[:, kk] * shared_mean))
                    mu = covariance @ rhs
                    self.w_covmat_[:, :, d, kk] = 0.0
                    for jj, m in enumerate(ti):
                        self.w_mu_[m, d, kk] = mu[jj]
                        self.w_var_[m, d, kk] = covariance[jj, jj]
                        for hh, n in enumerate(ti):
                            self.w_covmat_[m, n, d, kk] = covariance[jj, hh]
            if len(si):
                # Coordinate updates for shared coefficients, conditional on
                # trajectory coefficient moments and the fixed JJ curvature.
                traj_mean = (x[:, ti] @ self.w_mu_[ti, d, :]) if len(ti) \
                    else torch.zeros_like(lam)
                for jj, (m, pos) in enumerate(zip(si, sp)):
                    rest = (xs @ self.w_mu_shared_[sp, d] -
                            xs[:, jj] * self.w_mu_shared_[pos, d])
                    weight = 2.0 * r * lam
                    prec = 1.0 / self.w_var0_shared_[pos, d] + \
                        torch.sum(weight * xs[:, jj, None]**2)
                    rhs = self.w_mu0_shared_[pos, d] / self.w_var0_shared_[pos, d] + \
                        torch.sum(r * xs[:, jj, None] * (
                            (y - 0.5)[:, None] - 2.0 * lam *
                            (traj_mean + rest[:, None])))
                    self.w_var_shared_[pos, d] = 1.0 / prec
                    self.w_mu_shared_[pos, d] = rhs / prec

    def _structured_training_local_scores(self):
        """Return G x K local mixed-likelihood evidence."""
        scores = torch.zeros((self.G_, self.K_), dtype=torch.float64)
        group_index_all = torch.as_tensor(self.N_to_G_index_map_, dtype=torch.long)
        active = np.where(self.sig_trajs_)[0]
        for dd, tt in enumerate(self.target_names_):
            mask = ~torch.isnan(self.Y_[:, dd])
            x = self.X_[mask, :]
            y = self.Y_[mask, dd]
            g = group_index_all[mask]
            if self.target_type_[dd] == 'binary':
                scores.index_add_(0, g, self._structured_binary_bound(x, y, dd))
                continue
            shared_mean = self._get_gaussian_shared_mean(x, dd)
            traj_mean = self._get_gaussian_traj_mean(x, dd)
            ranef_mean = self._get_gaussian_ranef_mean(
                self.X_, dd, traj_ids=np.arange(self.K_), row_ids=mask, test_data=False)

            sp = self._shared_positions_for_target(dd)
            si = self._shared_predictor_ids_for_target(dd)
            shared_var = torch.zeros(x.shape[0], dtype=torch.float64)
            if len(si) > 0:
                shared_var = torch.sum(x[:, si] ** 2 * self.w_var_shared_[sp, dd].unsqueeze(0), dim=1)
            ti = self._traj_ids_for_target(dd)
            if len(ti) > 0:
                traj_var = torch.sum(
                    x[:, None, ti] ** 2 * self.w_var_[ti, dd, :].T[None, :, :], dim=2)
            else:
                traj_var = torch.zeros((x.shape[0], self.K_), dtype=torch.float64)

            ranef_ids = self._ranef_ids_for_target(dd)
            if len(ranef_ids) > 0:
                us = self.u_Sig_[self.N_to_G_index_map_, dd, :, :, :][mask]
                us = us[:, :, ranef_ids, :][:, :, :, ranef_ids]
                z = x[:, ranef_ids]
                ranef_var = torch.einsum('ni,nkij,nj->nk', z, us, z)
            else:
                ranef_var = torch.zeros((x.shape[0], self.K_), dtype=torch.float64)

            resid = y[:, None] - shared_mean[:, None] - traj_mean - ranef_mean
            esq = resid ** 2 + shared_var[:, None] + traj_var + ranef_var
            eloglam = torch.digamma(self.lambda_a_[dd, :]) - torch.log(self.lambda_b_[dd, :])
            elam = self.lambda_a_[dd, :] / self.lambda_b_[dd, :]
            row_ll = 0.5 * (eloglam[None, :] - np.log(2 * np.pi)) - 0.5 * elam[None, :] * esq
            scores.index_add_(0, g, row_ll)

            if len(ranef_ids) > 0:
                prior_cov = self._get_structured_ranef_cov(tt)
                for kk in active:
                    mean = self.u_mu_[:, dd, kk, ranef_ids]
                    cov = self.u_Sig_[:, dd, kk, :, :][:, ranef_ids, :][:, :, ranef_ids]
                    scores[:, kk] -= self._gaussian_kl_zero_mean_prior(mean, cov, prior_cov)
        return scores

    def _responsibilities_from_group_scores(self, group_scores, group_index,
                                            expected_log_weights=None):
        """Convert group-level local scores into row-level responsibilities.

        Parameters
        ----------
        group_scores : torch.Tensor, shape (G, K)
            Local expected log-likelihood minus local KL terms.

        group_index : torch.Tensor, shape (N,)
            Mapping from rows to group indices.

        expected_log_weights : torch.Tensor, shape (K,), optional
            Expected log mixture weights. If omitted, the fitted model's
            stick posterior is used. Supplying this explicitly is useful for
            independent-cohort prevalence adaptation while keeping trajectory
            parameters fixed.
        """
        # Structured DP mode deliberately does NOT hard-threshold or prune
        # components. K is only a truncation ceiling. A component with tiny
        # current mass remains eligible to revive on a later coordinate update.
        if expected_log_weights is None:
            expected_log_weights = self._expected_log_stick_weights()
        logits = group_scores + expected_log_weights[None, :]
        new_r = torch.softmax(logits, dim=1)
        if torch.any(~torch.isfinite(new_r)):
            raise RuntimeError(
                "Non-finite structured trajectory responsibilities")
        return new_r[group_index, :]

    def _update_z_structured_training(self):
        local = self._structured_training_local_scores()
        group_index = torch.as_tensor(
            self.N_to_G_index_map_, dtype=torch.long)
        r_new = self._responsibilities_from_group_scores(local, group_index)
        damping = getattr(self, 'structured_r_damping_', 1.0)
        if damping != 1.0:
            r_new = (1.0 - damping) * self.R_ + damping * r_new
            r_new = r_new / torch.sum(r_new, dim=1, keepdim=True)
        return r_new

    def get_R_matrix_structured(self, df=None, gb_col=None, df_helper=None,
                                test_data=False):
        """Infer trajectory probabilities under the structured factorization.

        Training-data calls perform the normal q(z) coordinate update. For an
        external dataframe, global parameters are frozen and fresh local
        q(b_i|z_i=k) factors are inferred for every candidate trajectory.
        ``test_data`` is retained for API compatibility; structured external
        inference never silently zeros random effects.
        """
        if df is None or df_helper is not None:
            return self._update_z_structured_training()
        return self.infer_new_data(
            df, gb_col=gb_col, mode='strict', return_random_effects=False)['R']

    @staticmethod
    def _normal_kl_diag(mu, var, mu0, var0):
        return 0.5 * torch.sum(
            (var + (mu - mu0) ** 2) / var0 - 1.0 + torch.log(var0 / var))

    @staticmethod
    def _gamma_kl_rate(a, b, a0, b0):
        a0 = torch.broadcast_to(a0, a.shape)
        b0 = torch.broadcast_to(b0, b.shape)
        return torch.sum(
            (a - a0) * torch.digamma(a)
            - torch.lgamma(a) + torch.lgamma(a0)
            + a0 * (torch.log(b) - torch.log(b0))
            + a * (b0 / b - 1.0))

    def compute_structured_elbo(self, local_scores=None):
        """Compute the structured Gaussian/Bernoulli variational lower bound.

        For binary targets this uses the Jaakkola-Jordan quadratic logistic
        bound with xi optimized to sqrt(E_q[eta**2]). The binary coefficient
        factor is multivariate normal; unlike Gaussian targets, its KL uses
        the full covariance rather than diagonal variances.
        """
        if local_scores is None:
            local_scores = self._structured_training_local_scores()
        rg = self._get_group_responsibilities()
        safe_r = torch.clamp(rg, min=1e-300)
        elogpi = self._expected_log_stick_weights()[None, :]
        val = torch.sum(rg * (local_scores + elogpi - torch.log(safe_r)))
        active = np.where(self.sig_trajs_)[0]
        mu0_eff = self.w_mu0_[:, :, None].expand(-1, -1, self.K_).clone()
        var0_eff = self.w_var0_[:, :, None].expand(-1, -1, self.K_).clone()
        if hasattr(self, 'w_mu0_override_') and self.w_mu0_override_ is not None:
            mask = ~torch.isnan(self.w_mu0_override_)
            mu0_eff[mask] = self.w_mu0_override_[mask]
            var0_eff[mask] = self.w_var0_override_[mask]
        fixed_mask = getattr(self, 'fixed_ids_', None)
        for dd in range(self.D_):
            ids = self._traj_ids_for_target(dd)
            for kk in active:
                mu = self.w_mu_[ids, dd, kk]
                var = self.w_var_[ids, dd, kk]
                p_mu = mu0_eff[ids, dd, kk]
                p_var = var0_eff[ids, dd, kk]
                if self.target_type_[dd] == 'binary':
                    if len(ids) > 0:
                        indices = torch.as_tensor(ids, dtype=torch.long)
                        cov = self.w_covmat_[:, :, dd, kk].index_select(
                            0, indices).index_select(1, indices)
                        val -= self._normal_kl_full(mu, cov, p_mu, p_var)
                    continue
                if fixed_mask is not None and len(ids) > 0:
                    keep = ~fixed_mask[ids, dd, kk]
                    mu, var, p_mu, p_var = mu[keep], var[keep], p_mu[keep], p_var[keep]
                if mu.numel() > 0:
                    val -= self._normal_kl_diag(mu, var, p_mu, p_var)
            sp = self._shared_positions_for_target(dd)
            if len(sp) > 0:
                val -= self._normal_kl_diag(
                    self.w_mu_shared_[sp, dd], self.w_var_shared_[sp, dd],
                    self.w_mu0_shared_[sp, dd], self.w_var0_shared_[sp, dd])
            if self.target_type_[dd] == 'gaussian':
                a = self.lambda_a_[dd, active]
                b = self.lambda_b_[dd, active]
                a0 = self.lambda_a0_mod_[dd].expand_as(a)
                b0 = self.lambda_b0_mod_[dd].expand_as(b)
                val -= self._gamma_kl_rate(a, b, a0, b0)
        a, b = self.v_a_.double(), self.v_b_.double()
        a0 = torch.ones_like(a)
        b0 = torch.full_like(b, float(self.alpha_))
        log_b0 = torch.lgamma(a0) + torch.lgamma(b0) - torch.lgamma(a0 + b0)
        log_b = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        beta_kl = torch.sum(log_b0 - log_b + (a-a0)*torch.digamma(a) +
                            (b-b0)*torch.digamma(b) +
                            (a0+b0-a-b)*torch.digamma(a+b))
        val -= beta_kl
        return float(val.detach().cpu())

    def fit_coordinate_ascent_structured(self, iters, verbose,
                                         weights_only=False,
                                         iteration_offset=0):
        """Coordinate ascent for mixed Gaussian/Bernoulli targets.

        Gaussian random effects use q(b|z); Bernoulli targets have fixed
        logistic coefficients only and no subject-level random effects.

        All K truncated-DP components remain computationally available. There
        is no probability threshold or irreversible component death in this
        path. Posterior occupancy is summarized diagnostically after updates.
        """
        # Structured DP mode always treats K as a truncation ceiling.
        self.sig_trajs_ = torch.ones(self.K_, dtype=torch.bool)
        if not hasattr(self, 'ranef_cov_strategy_'):
            self.ranef_cov_strategy_ = getattr(self, 'ranef_cov_mode_', 'fixed')
        if not hasattr(self, 'ranef_cov_stage_'):
            self.ranef_cov_stage_ = getattr(self, 'ranef_cov_mode_', 'fixed')
        if not hasattr(self, 'ranef_cov_release_iteration_'):
            self.ranef_cov_release_iteration_ = None
        self.fit_complete_ = False

        # Local factors must correspond to the starting global parameters.
        self.update_v()
        self.update_u_structured()
        local = self._structured_training_local_scores()
        prev_elbo = self.compute_structured_elbo(local)
        if verbose:
            print(f"initial structured ELBO {prev_elbo:.6f}")

        # In staged covariance mode ``iters`` is a per-phase budget: up to
        # ``iters`` fixed-D iterations are allowed to reach objective
        # convergence, followed by up to ``iters`` estimated-D iterations.
        # This prevents a late fixed-D convergence from starving the released-D
        # phase. A continuation that is already in the estimate phase receives
        # only one additional ``iters`` budget.
        strategy_at_start = getattr(
            self, 'ranef_cov_strategy_', self.ranef_cov_mode_)
        stage_at_start = getattr(self, 'ranef_cov_stage_', self.ranef_cov_mode_)
        staged_two_phase_segment = (
            strategy_at_start == 'staged' and stage_at_start == 'fixed')
        max_segment_iters = int(iters) * (2 if staged_two_phase_segment else 1)

        for inc in range(1, max_segment_iters + 1):
            old_r = self.R_.clone()
            old_w = self.w_mu_.clone()
            old_shared = self.w_mu_shared_.clone() if \
                getattr(self, 'num_shared_preds_', 0) > 0 else None
            old_lam = self.lambda_a_ / self.lambda_b_
            old_cov = {
                tt: self._get_structured_ranef_cov(tt).clone()
                for dd, tt in enumerate(self.target_names_)
                if len(self._ranef_ids_for_target(dd)) > 0
            }

            self.update_v()
            self.update_u_structured()
            cov_attempted = False
            cov_accepted = False
            cov_elbo_before = np.nan
            cov_elbo_after = np.nan

            if not weights_only:
                if self.num_binary_targets_:
                    self.update_w_binary_structured()
                self.update_w_gaussian()
                self.update_lambda()
                # Re-optimize q(b|z) for the just-updated globals before any
                # covariance M-step.
                self.update_u_structured()

                cov_ready = False
                if self.ranef_cov_mode_ == 'estimate':
                    if getattr(self, 'ranef_cov_strategy_', 'estimate') == 'staged':
                        cov_ready = self.ranef_cov_release_iteration_ is not None and \
                            (iteration_offset + inc) > self.ranef_cov_release_iteration_
                    else:
                        cov_ready = inc > self.ranef_cov_warmup_iters_
                if cov_ready:
                    cov_attempted = True
                    local_before_cov = self._structured_training_local_scores()
                    cov_elbo_before = self.compute_structured_elbo(
                        local_before_cov)
                    cov_backup = {
                        tt: self._get_structured_ranef_cov(tt).clone()
                        for dd, tt in enumerate(self.target_names_)
                        if len(self._ranef_ids_for_target(dd)) > 0
                    }
                    self.update_ranef_covariance_structured()
                    self.update_u_structured()
                    local_after_cov = self._structured_training_local_scores()
                    cov_elbo_after = self.compute_structured_elbo(
                        local_after_cov)

                    # The covariance block should not lower the ELBO. Reject
                    # a candidate update if numerical/model-update mismatch
                    # violates that coordinate-ascent property.
                    guard = 1e-10 * builtins.max(1.0, abs(cov_elbo_before))
                    if cov_elbo_after + guard < cov_elbo_before:
                        for tt in cov_backup:
                            self.ranef_cov_[tt] = cov_backup[tt]
                            self.inv_ranef_cov_[tt] = torch.inverse(cov_backup[tt])
                        self.update_u_structured()
                    else:
                        cov_accepted = True

            self.R_ = self._update_z_structured_training()
            # Never prune structured-DP components.
            self.sig_trajs_ = torch.ones(self.K_, dtype=torch.bool)
            self.update_v()

            local = self._structured_training_local_scores()
            elbo = self.compute_structured_elbo(local)
            rg = self._get_group_responsibilities()
            old_rg = self._get_group_responsibilities(old_r)
            dr = float(torch.max(torch.abs(rg - old_rg)))
            dw = float(torch.max(torch.abs(self.w_mu_ - old_w)))
            if old_shared is not None:
                dw = builtins.max(dw, float(torch.max(torch.abs(
                    self.w_mu_shared_ - old_shared))))
            lam = self.lambda_a_ / self.lambda_b_
            dl = float(torch.max(torch.abs(lam - old_lam)))
            dcov = (builtins.max(
                float(torch.max(torch.abs(
                    self._get_structured_ranef_cov(tt) - old_cov[tt])))
                for tt in old_cov) if old_cov else 0.0) \
                if self.ranef_cov_mode_ == 'estimate' else 0.0
            de = float(elbo - prev_elbo)
            rel = abs(de) / builtins.max(1.0, abs(prev_elbo))
            map_same = float(torch.mean((
                torch.argmax(rg, dim=1) == torch.argmax(old_rg, dim=1)
            ).double()))
            occ = self.get_structured_occupancy_diagnostics()
            self.structured_occupancy_diagnostics_ = occ
            objective_pass = None
            if self.structured_tol_elbo_rel_ is not None:
                objective_pass = bool(
                    rel < self.structured_tol_elbo_rel_)
            parameter_pass = bool(
                dr < self.structured_tol_r_ and
                dw < self.structured_tol_w_ and
                dl < self.structured_tol_lambda_ and
                dcov < self.structured_tol_ranef_cov_)

            row = {
                'iteration': int(iteration_offset + inc),
                'fit_segment': int(getattr(self, 'fit_segment_', 0)),
                'elbo': elbo,
                'delta_elbo': de,
                'relative_delta_elbo': rel,
                'max_delta_r': dr,
                'max_delta_w_mean': dw,
                'max_delta_expected_precision': dl,
                'max_delta_ranef_cov': dcov,
                'map_agreement_previous': map_same,
                'objective_tolerance_met': objective_pass,
                'parameter_tolerances_met': parameter_pass,
                'joint_convergence_met': bool(
                    objective_pass is True and parameter_pass),
                'ranef_cov_strategy': getattr(
                    self, 'ranef_cov_strategy_', self.ranef_cov_mode_),
                'ranef_cov_stage': getattr(
                    self, 'ranef_cov_stage_', self.ranef_cov_mode_),
                'ranef_cov_release_iteration': getattr(
                    self, 'ranef_cov_release_iteration_', None),
                'ranef_cov_released_after_iteration': False,
                'mean_max_posterior': float(torch.mean(torch.max(rg, dim=1).values)),
                'expected_occupied_k': occ['expected_occupied_k'],
                'map_occupied_k': occ['map_occupied_k'],
                'n_eff_ge_1_k': occ['n_eff_ge_1_k'],
                'residual_stick_mass_beyond_truncation': (
                    occ['residual_stick_mass_beyond_truncation']),
                'tail_expected_stick_weight': occ['tail_expected_stick_weight'],
                'ranef_cov_update_attempted': bool(cov_attempted),
                'ranef_cov_update_accepted': bool(cov_accepted),
                'ranef_cov_block_elbo_before': (
                    float(cov_elbo_before) if np.isfinite(cov_elbo_before) else np.nan),
                'ranef_cov_block_elbo_after': (
                    float(cov_elbo_after) if np.isfinite(cov_elbo_after) else np.nan),
            }
            if self.ranef_cov_mode_ == 'estimate':
                row['ranef_cov'] = {
                    tt: self.ranef_cov_[tt].detach().cpu().numpy().tolist()
                    for tt in self.target_names_}
            self.inference_history_.append(row)
            if isinstance(self.lower_bounds_, list):
                self.lower_bounds_.append(elbo)
            self.n_iter_ = int(iteration_offset + inc)

            if verbose:
                print(
                    f"iter {inc}, structured ELBO {elbo:.6f}, "
                    f"dELBO {de:+.3e}, dR {dr:.3e}, dW {dw:.3e}, "
                    f"dLam {dl:.3e}, dD {dcov:.3e}, MAPsame {map_same:.4f}, "
                    f"E[Kocc] {occ['expected_occupied_k']:.2f}, "
                    f"MAPK {occ['map_occupied_k']}")

                #torch.set_printoptions(precision=2)
                #print(f"iter {inc}, {torch.sum(self.R_, dim=0).numpy()}")

                
            global_iter = int(iteration_offset + inc)
            strategy = getattr(self, 'ranef_cov_strategy_', self.ranef_cov_mode_)
            stage = getattr(self, 'ranef_cov_stage_', self.ranef_cov_mode_)
            if strategy == 'staged' and stage == 'estimate' and \
               self.ranef_cov_release_iteration_ is not None:
                stage_iter = global_iter - int(self.ranef_cov_release_iteration_)
            else:
                stage_iter = inc

            convergence_min = self.structured_min_iters_
            if strategy == 'estimate':
                convergence_min = builtins.max(
                    convergence_min, self.ranef_cov_warmup_iters_ + 1)

            if stage_iter >= convergence_min:
                self.objective_converged_ = objective_pass
                self.parameter_converged_ = parameter_pass
                self.converged_ = bool(
                    objective_pass is True and parameter_pass)

                if strategy == 'staged' and stage == 'fixed' and \
                   objective_pass is True:
                    self.ranef_cov_release_iteration_ = global_iter
                    self.ranef_cov_stage_ = 'estimate'
                    self.ranef_cov_mode_ = 'estimate'
                    self.objective_converged_ = False
                    self.parameter_converged_ = False
                    self.converged_ = False
                    self.fit_complete_ = False
                    self.inference_history_[-1][
                        'ranef_cov_released_after_iteration'] = True
                    self.inference_history_[-1][
                        'ranef_cov_release_iteration'] = global_iter
                    if self.staged_covariance_diagnostics_ is None:
                        self.staged_covariance_diagnostics_ = {'strategy': 'staged'}
                    self.staged_covariance_diagnostics_.update({
                        'release_iteration': global_iter,
                        'fixed_phase_final_elbo': float(elbo),
                        'final_stage': 'estimate',
                        'fit_complete': False,
                    })
                    if verbose:
                        print(
                            f"fixed-D objective converged at iteration {global_iter}; "
                            "releasing D")
                elif objective_pass is True:
                    # Objective convergence is the practical completion
                    # criterion. Parameter convergence remains a stricter QC
                    # diagnostic and does not force indefinite fitting.
                    self.fit_complete_ = True
                    break

            # A staged segment gets an independent iteration budget for each
            # phase. If the fixed-D phase has not converged within its budget,
            # do not silently spend the estimate-phase budget continuing fixed D;
            # the repeat remains incomplete/ineligible and its QC is reported.
            if staged_two_phase_segment and \
               getattr(self, 'ranef_cov_stage_', None) == 'fixed' and \
               inc >= int(iters):
                break
            prev_elbo = elbo

        # Always leave a final occupancy/truncation summary on the model.
        self.structured_occupancy_diagnostics_ = \
            self.get_structured_occupancy_diagnostics()
        if len(self.inference_history_) > 0:
            last = self.inference_history_[-1]
            self.final_convergence_diagnostics_ = {
                key: last.get(key) for key in [
                    'iteration', 'fit_segment', 'elbo', 'delta_elbo',
                    'relative_delta_elbo', 'max_delta_r',
                    'max_delta_w_mean', 'max_delta_expected_precision',
                    'max_delta_ranef_cov', 'map_agreement_previous',
                    'objective_tolerance_met',
                    'parameter_tolerances_met',
                    'joint_convergence_met', 'ranef_cov_strategy',
                    'ranef_cov_stage', 'ranef_cov_release_iteration']
            }
            self.final_convergence_diagnostics_['fit_complete'] = bool(
                getattr(self, 'fit_complete_', False))
        if getattr(self, 'ranef_cov_strategy_', None) == 'staged':
            if self.staged_covariance_diagnostics_ is None:
                self.staged_covariance_diagnostics_ = {'strategy': 'staged'}
            final_elbo = (self.inference_history_[-1].get('elbo')
                          if len(self.inference_history_) > 0 else None)
            self.staged_covariance_diagnostics_.update({
                'release_iteration': getattr(
                    self, 'ranef_cov_release_iteration_', None),
                'final_stage': getattr(self, 'ranef_cov_stage_', None),
                'final_elbo': float(final_elbo) if final_elbo is not None else None,
                'final_covariance': {
                    tt: self._get_structured_ranef_cov(tt).detach().cpu().numpy().tolist()
                    for dd, tt in enumerate(self.target_names_)
                    if len(self._ranef_ids_for_target(dd)) > 0},
                'objective_converged': getattr(
                    self, 'objective_converged_', None),
                'parameter_converged': bool(getattr(
                    self, 'parameter_converged_', False)),
                'fit_complete': bool(getattr(self, 'fit_complete_', False)),
            })
            
    def update_v(self):
        """Updates the parameters of the Beta distributions for latent
        variable 'v' in the variational approximation.
        """
        self.v_a_ = 1.0 + \
            torch.sum(self._get_group_responsibilities(), dim=0)        

        for k in torch.arange(0, self.K_):
            self.v_b_[k] = self.alpha_ + \
                torch.sum(self._get_group_responsibilities()[:, k+1:])


    def get_R_matrix(self, df=None, gb_col=None, df_helper=None,
                     test_data=False):
        """For each individual, computes trajectory posterior probabilities.

        With historical mean-field random effects this preserves the original
        implementation. With structured random effects, new/grouped data are
        classified by analytically optimizing q(b_i | z_i=k) for every class
        and using its local ELBO contribution, so new subjects no longer have
        their random-effect contribution silently set to zero.
        """
        if getattr(self, 'ranef_factorization_', 'mean_field') == 'structured':
            return self.get_R_matrix_structured(
                df=df, gb_col=gb_col, df_helper=df_helper,
                test_data=test_data)
        def _to_double_tensor(x):
            if torch.is_tensor(x):
                return x.double()
            if isinstance(x, np.ndarray):
                if x.dtype != object:
                    return torch.from_numpy(x).double()
                # object array: coerce elementwise to float
                return torch.tensor([float(xx) for xx in x],
                                    dtype=torch.float64)
            if isinstance(x, (list, tuple)):
                return torch.tensor([float(xx) for xx in x],
                                    dtype=torch.float64)
            return torch.tensor(x, dtype=torch.float64)
        
        if not hasattr(self, 'ranef_indices_'):
            self.ranef_indices_ = None
    
        has_shared = hasattr(self, 'num_shared_preds_') \
            and (self.num_shared_preds_ > 0)

        v_a = _to_double_tensor(self.v_a_)
        v_b = _to_double_tensor(self.v_b_)
            
        expec_ln_v = torch.digamma(v_a) - torch.digamma(v_a + v_b)
        expec_ln_1_minus_v = torch.digamma(v_b) - torch.digamma(v_a + v_b)        
        expec_ln_v_terms = expec_ln_v.clone().detach()
        for k in range(1, self.K_):
            expec_ln_v_terms[k] = expec_ln_v_terms[k] + \
                torch.sum(expec_ln_1_minus_v[0:k])
    
        if df is not None:
            N = df.shape[0]
            Y = torch.from_numpy(df[self.target_names_].values).double()
            X = torch.from_numpy(df[self.predictor_names_].values).double()
        else:
            N = self.N_
            Y = self.Y_
            X = self.X_
    
        if df_helper is not None:
            df_helper = df_helper
            gb = self.gb_
        else:
            if gb_col is None:
                df_helper = pd.DataFrame(index=range(df.shape[0]))
            else:
                df_helper = pd.DataFrame(df[[gb_col]])
            for k in range(self.K_):
                df_helper['like_accum_' + str(k)] = np.nan * np.zeros(N)
    
            if gb_col is None:
                gb = df_helper.groupby(df.index)
            else:
                gb = df_helper.groupby(gb_col)
    
        likelihood_accum = torch.zeros([N, self.K_]).double()
    
        if self.num_binary_targets_ > 0:
            num_samples = 100
            mc_term = torch.zeros([N, self.K_]).double()
    
        for d in range(0, self.D_):
            non_nan_ids = ~torch.isnan(Y[:, d])
    
            if self.target_type_[d] == 'gaussian':
                X_non_nan = X[non_nan_ids, :]

                # --------------------------------------------------------------
                # Mean contributions via helper methods
                # --------------------------------------------------------------
                shared_mean = self._get_gaussian_shared_mean(X_non_nan, d)
                traj_mean = self._get_gaussian_traj_mean(X_non_nan, d)
                ranef_mean = self._get_gaussian_ranef_mean(
                    X,
                    d,
                    traj_ids=np.arange(self.K_),
                    row_ids=non_nan_ids,
                    test_data=test_data)
    
                # ---------------------------------------------------------------
                # Variance terms
                # ---------------------------------------------------------------
                shared_var_term = torch.zeros(torch.sum(non_nan_ids),
                                              dtype=torch.float64)
                if has_shared:
                    X_shared = X_non_nan[:, self.shared_indices_]
                    shared_var_term = torch.sum(
                        (X_shared ** 2) *
                        self.w_var_shared_[:, d].unsqueeze(0),
                        dim=1)

                if has_shared:
                    X_traj = X_non_nan[:, self.traj_indices_]

                    w_var_traj = self.w_var_[:, d, :]
                    w_var_traj = w_var_traj[self.traj_indices_, :]

                    traj_var_term = torch.sum(
                        (X_traj[:, None, :] ** 2) *
                        (w_var_traj.T)[None, :, :],
                        dim=2)                
                else:
                    traj_var_term = torch.sum(
                        (X_non_nan[:, None, :] ** 2) *
                        (self.w_var_[:, d, :].T)[None, :, :],
                        dim=2)

                ranef_var_term = torch.zeros(torch.sum(non_nan_ids), self.K_,
                                             dtype=torch.float64)
                if self.ranef_indices_ is not None and not test_data:
                    u_Sig_times_X = torch.einsum(
                        'nkij,ni->nkj',
                        self.u_Sig_[self.N_to_G_index_map_, d, :, :, :]
                            [non_nan_ids, :, :, :],
                        X_non_nan)
                    ranef_var_term = torch.einsum(
                        'nkj,nj->nk',
                        u_Sig_times_X,
                        X_non_nan)
                    
                y_term = Y[non_nan_ids, d][:, None]
                shared_mean_2d = shared_mean[:, None]
    
                sq_resid_expec = (
                    y_term ** 2
                    - 2 * y_term * (shared_mean_2d + traj_mean + ranef_mean)
                    + shared_var_term[:, None]
                    + traj_var_term
                    + ranef_var_term
                    + shared_mean_2d ** 2
                    + traj_mean ** 2
                    + ranef_mean ** 2
                    + 2 * shared_mean_2d * traj_mean
                    + 2 * shared_mean_2d * ranef_mean
                    + 2 * traj_mean * ranef_mean)
    
                likelihood_accum[non_nan_ids, :] = \
                    likelihood_accum[non_nan_ids, :] + \
                    0.5 * (
                        psi(self.lambda_a_[d, :]) -
                        torch.log(self.lambda_b_[d, :]) -
                        torch.log(torch.tensor(2 * np.pi)) -
                        (self.lambda_a_[d, :] / self.lambda_b_[d, :]) * \
                        sq_resid_expec)
    
            elif self.target_type_[d] == 'binary':
                for k in range(self.K_):
                    dist = MultivariateNormal(self.w_mu_[:, d, k],
                                              self.w_covmat_[:, :, d, k])
                    samples = dist.sample((num_samples,))
    
                    mc_term[non_nan_ids, k] = \
                        torch.mean(torch.log1p(torch.exp(
                            torch.matmul(X[non_nan_ids, :], samples.T))), dim=1)
    
                    likelihood_accum[non_nan_ids, k] = \
                        likelihood_accum[non_nan_ids, k] + \
                        Y[non_nan_ids, d] * \
                        torch.matmul(X[non_nan_ids, :], self.w_mu_[:, d, k]) - \
                        mc_term[non_nan_ids, k]
    
        like_accum_cols = []
        for k in range(self.K_):
            like_accum_cols.append('like_accum_' + str(k))
            df_helper[like_accum_cols[k]] = likelihood_accum[:, k]
    
        ln_rho_deb = torch.ones([gb.ngroups, self.K_],
            dtype=torch.float64) * expec_ln_v_terms.unsqueeze(0) + \
            torch.from_numpy(
                gb[like_accum_cols].sum().values).double()
    
        rho_10 = ln_rho_deb * np.log10(np.e)
        rho_10[:, ~self.sig_trajs_] = -sys.float_info.max
        rho_10_shift = \
            10 ** ((rho_10.T - torch.max(rho_10, dim=1).values).T + 300).\
            clip(-300, 300)
    
        R_grouped = (rho_10_shift.T / torch.sum(rho_10_shift, dim=1)).T
    
        R_grouped[R_grouped <= self.prob_thresh_] = 0
        R_grouped = R_grouped / torch.sum(R_grouped, dim=1).unsqueeze(1)
    
        R_indices = [index for group_indices in gb.groups.values()
                     for index in group_indices]
    
        gb_indices_rep = [kk for kk, gg in enumerate(gb.groups.keys())
                          for _ in range(gb.get_group(gg).shape[0])]
    
        R = np.zeros([N, self.K_])
        R[R_indices, :] = R_grouped[gb_indices_rep, :]
    
        return torch.from_numpy(R).double()
            
    def get_R_matrix_orig(self, df=None, gb_col=None, df_helper=None,
                     test_data=False):
        """For each individual, computes the probability that he/she belongs to
        each of the trajectories.
        """
        if not hasattr(self, 'ranef_indices_'):
            self.ranef_indices_ = None
        
        expec_ln_v = psi(self.v_a_) - psi(self.v_a_ + self.v_b_)
        expec_ln_1_minus_v = psi(self.v_b_) - psi(self.v_a_ + self.v_b_)
    
        expec_ln_v_terms = expec_ln_v.clone().detach()
        for k in range(1, self.K_):
            expec_ln_v_terms[k] = expec_ln_v_terms[k] + \
                torch.sum(expec_ln_1_minus_v[0:k])

        if df is not None:
            N = df.shape[0]
            Y = torch.from_numpy(df[self.target_names_].values).double()
            X = torch.from_numpy(df[self.predictor_names_].values).double()
        else:
            N = self.N_
            Y = self.Y_
            X = self.X_

        if df_helper is not None:
            # If we're here, it means this function has been called
            # from update_z
            df_helper = df_helper
            gb = self.gb_
        else:
            # If we're here, it means this function has been called
            # from augment_df_with_traj_info
            if gb_col is None:
                df_helper = pd.DataFrame(index=range(df.shape[0]))
            else:
                df_helper = pd.DataFrame(df[[gb_col]])                
            for k in range(self.K_):
                df_helper['like_accum_' + str(k)] = np.nan*np.zeros(N)            

            if gb_col is None:
                gb = df_helper.groupby(df.index)
            else:
                gb = df_helper.groupby(gb_col)
                
        likelihood_accum = torch.zeros([N, self.K_]).double()
        
        if self.num_binary_targets_ > 0:
            num_samples = 100 # Arbitrary. Should be "big enough"
            mc_term = torch.zeros([N, self.K_]).double()
        for d in range(0, self.D_):
            non_nan_ids = ~torch.isnan(Y[:, d])
            if self.target_type_[d] == 'gaussian':
                tmp = (torch.matmul(self.w_mu_[:, d, :].T, \
                    X[non_nan_ids, :].T)**2).T + \
                    torch.sum((X[non_nan_ids, None, :]**2)*\
                    (self.w_var_[:, d, :].T)[None, :, :], 2)

                #---------------------------------------------------------------
                # Tally ranef terms
                #---------------------------------------------------------------
                ranef_terms = torch.zeros(torch.sum(non_nan_ids), self.K_)
                if self.ranef_indices_ is not None and not test_data:
                    ranef_term1 = -2*(Y[non_nan_ids, d].unsqueeze(-1)*\
                        torch.sum(self.u_mu_[self.N_to_G_index_map_, d, :, :]\
                        [non_nan_ids, :, :]*X[non_nan_ids, :].unsqueeze(1),
                                  dim=-1))

                    ranef_term2 = 2*torch.matmul(X[non_nan_ids, :],
                        self.w_mu_[:, d, :])*\
                        torch.sum(self.u_mu_[self.N_to_G_index_map_, d, :, :]\
                        [non_nan_ids, :, :]*X[non_nan_ids, :].unsqueeze(1),
                                  dim=-1)

                    u_Sig_times_X = torch.einsum('nkij,ni->nkj',
                        self.u_Sig_[self.N_to_G_index_map_, d, :, :, :],
                        X[non_nan_ids, :])
                    X_times_u_Sig_times_X = torch.einsum('nkj,nj->nk', \
                        u_Sig_times_X, X[non_nan_ids, :])
                    ranef_term3 = X_times_u_Sig_times_X + \
                        torch.sum(self.u_mu_[self.N_to_G_index_map_, d, :, :]*\
                            X[non_nan_ids, :].unsqueeze(1), dim=-1)**2

                    ranef_terms = ranef_term1 + ranef_term2 + ranef_term3
                
                likelihood_accum[non_nan_ids, :] = \
                    likelihood_accum[non_nan_ids, :] + \
                  0.5*(psi(self.lambda_a_[d, :]) - \
                    torch.log(self.lambda_b_[d, :]) - \
                    torch.log(torch.tensor(2*np.pi)) - \
                    (self.lambda_a_[d, :]/self.lambda_b_[d, :])*\
                    (ranef_terms + tmp - \
                     2*Y[non_nan_ids, d, None]*torch.matmul(X[non_nan_ids, :], \
                    self.w_mu_[:, d, :]) + \
                     Y[non_nan_ids, d, None]**2))

            elif self.target_type_[d] == 'binary':
                for k in range(self.K_):
                    dist = MultivariateNormal(self.w_mu_[:, d, k],
                                              self.w_covmat_[:, :, d, k])
                    samples = dist.sample((num_samples,))

                    mc_term[non_nan_ids, k] = \
                        torch.mean(torch.log1p(torch.exp(\
                        torch.matmul(X[non_nan_ids, :], samples.T))), dim=1)

                    likelihood_accum[non_nan_ids, k] = \
                        likelihood_accum[non_nan_ids, k] + \
                        Y[non_nan_ids, d]*\
                        torch.matmul(X[non_nan_ids, :], self.w_mu_[:, d, k]) - \
                        mc_term[non_nan_ids, k]

        # Add columns to df_ for computational purposes
        like_accum_cols = []
        for k in range(self.K_):
            like_accum_cols.append('like_accum_' + str(k))
            df_helper[like_accum_cols[k]] = likelihood_accum[:, k]

        ln_rho_deb = torch.ones([gb.ngroups, self.K_], \
                            dtype=torch.float64)*expec_ln_v_terms.unsqueeze(0) + \
                            torch.from_numpy(\
                                gb[like_accum_cols].sum().values).double()
        
        # The values of 'ln_rho' will in general have large magnitude, causing
        # exponentiation to result in overflow. All we really care about is the
        # normalization of each row. We can use the identity exp(a) =
        # 10**(a*log10(e)) to put things in base ten, and then subtract from
        # each row the max value and also clipping the resulting row vector to
        # lie within -300, 300 to ensure that when we exponentiate we don't
        # have any overflow issues.
        rho_10 = ln_rho_deb*np.log10(np.e)
        
        # The following line ensures that once a trajectory has been assigned 0
        # weight (which sig_trajs_ keeps track of), it won't be resurrected.
        rho_10[:, ~self.sig_trajs_] = -sys.float_info.max
        rho_10_shift = \
            10**((rho_10.T - torch.max(rho_10, dim=1).values).T + 300).\
            clip(-300, 300)

        R_grouped = (rho_10_shift.T/torch.sum(rho_10_shift, dim=1)).T
        
        # Any instance that has miniscule probability of belonging to a
        # trajectory, set it's probability of belonging to that trajectory to 0
        R_grouped[R_grouped <= self.prob_thresh_] = 0
        R_grouped = R_grouped/torch.sum(R_grouped, dim=1).unsqueeze(1)

        R_indices = [index for group_indices in gb.groups.values() \
                     for index in group_indices]

        gb_indices_rep = [kk for kk, gg in enumerate(gb.groups.keys()) \
                          for _ in range(gb.get_group(gg).shape[0])]        

        R = np.zeros([N, self.K_])
        R[R_indices, :] = R_grouped[gb_indices_rep, :]

        return torch.from_numpy(R).double()            
            
    def _use_legacy_meanfield_updates(self):
        """Return True for the historical mean-field/no-shared layout.

        The original mean-field random-effect coordinate updates are retained
        verbatim for strict backward compatibility.  The generalized Gaussian
        helpers are needed only once shared/target-specific predictor roles are
        active; structured random effects always use the structured path.
        """
        if getattr(self, 'ranef_factorization_', 'mean_field') != 'mean_field':
            return False
        if int(getattr(self, 'num_shared_preds_', 0) or 0) != 0:
            return False
        traj_mask = getattr(self, 'target_traj_predictor_mask_', None)
        shared_mask = getattr(self, 'target_shared_predictor_mask_', None)
        if shared_mask is not None and np.any(np.asarray(shared_mask, dtype=bool)):
            return False
        if traj_mask is not None:
            tm = np.asarray(traj_mask, dtype=bool)
            if tm.shape != (self.M_, self.D_) or not np.all(tm):
                return False
        return True

    def update_z(self, X, Y):
        """Update trajectory responsibilities."""
        if getattr(self, 'ranef_factorization_', 'mean_field') == 'structured':
            return self._update_z_structured_training()
        if self._use_legacy_meanfield_updates():
            return self.get_R_matrix_orig(df_helper=self.df_helper_)
        return self.get_R_matrix(df_helper=self.df_helper_)

    
    def update_w_logistic(self, em_iters=1):
        """Uses an EM algorithm based on the approach in the reference to update
        the coefficient distributions corresponding to binary targets.
    
        Parameters
        ----------
        em_iters : int, optional
            The number of EM iterations to perform
    
        References
        ----------
        Durante D, Rigon T. Conditionally conjugate mean-field variational 
        Bayes for logistic models. Statistical science. 2019;34(3):472-85.
        """        
        d_bin = -1
        for d in range(self.D_):
            if self.target_type_[d] == 'binary':
                d_bin += 1
            
                for k in range(self.K_):
                    non_nan_ids = torch.isnan(self.Y_[:, d]).logical_not()
    
                    for i in range(em_iters):
                        # E-step
                        Z_vec = 0.5*self.R_[non_nan_ids, k]*\
                            (1/self.xi_[non_nan_ids, d_bin, k])*\
                            torch.tanh(0.5*self.xi_[non_nan_ids, d_bin, k])
                        
                        sig_mat_0 = torch.diag(self.w_var0_[:, d])
                        mu_0 = self.w_mu0_[:, d]
    
                        self.w_covmat_[:, :, d, k] = \
                            torch.inverse(torch.inverse(sig_mat_0) + \
                                torch.mm(self.X_[non_nan_ids, :].t(), \
                                    Z_vec[:, None]*self.X_[non_nan_ids, :]))

                        self.w_var_[:, d, k] = \
                            torch.diag(self.w_covmat_[:, :, d, k])

                        self.w_mu_[:, d, k] = \
                            torch.mv(self.w_covmat_[:, :, d, k], \
                                   torch.mv(self.X_[non_nan_ids, :].t(),
                                self.R_[non_nan_ids, k]*\
                                      (self.Y_[non_nan_ids, d] - 0.5)) + \
                                    torch.mv(torch.inverse(sig_mat_0), mu_0))

                        # M-step
                        self.xi_[non_nan_ids, d_bin, k] = \
                            torch.sqrt(torch.sum((self.X_[non_nan_ids, :]*\
                                torch.mm(self.w_covmat_[:, :, d, k], \
                                self.X_[non_nan_ids, :].t()).t()), 1) + \
                                torch.pow(torch.mv(self.X_[non_nan_ids, :], \
                                            self.w_mu_[:, d, k]), 2))
  

    def _target_is_frozen(self, d):
        mask = getattr(self, 'frozen_target_mask_', None)
        return bool(mask is not None and len(mask) > d and mask[d])

    def _shared_target_is_frozen(self, d):
        mask = getattr(self, 'frozen_shared_target_mask_', None)
        return bool(mask is not None and len(mask) > d and mask[d])

    def _precision_target_is_frozen(self, d):
        mask = getattr(self, 'frozen_precision_target_mask_', None)
        return bool(mask is not None and len(mask) > d and mask[d])

    def update_w_gaussian(self):
        """Update Gaussian fixed effects using target-specific role masks."""
        mu0_eff = self.w_mu0_[:, :, None].expand(-1, -1, self.K_).clone()
        var0_eff = self.w_var0_[:, :, None].expand(-1, -1, self.K_).clone()
        if hasattr(self, 'w_mu0_override_') and self.w_mu0_override_ is not None:
            override_mask = ~torch.isnan(self.w_mu0_override_)
            mu0_eff[override_mask] = self.w_mu0_override_[override_mask]
            var0_eff[override_mask] = self.w_var0_override_[override_mask]
        mu0_DIV_var0 = mu0_eff / var0_eff

        for d in range(self.D_):
            if self.target_type_[d] != 'gaussian' or self._target_is_frozen(d):
                continue
            non_nan_ids = ~torch.isnan(self.Y_[:, d])
            n_non_nan = int(torch.sum(non_nan_ids))
            if n_non_nan == 0:
                continue
            sig = self.sig_trajs_
            n_sig = int(torch.sum(sig))
            lam = self.lambda_a_[d, sig] / self.lambda_b_[d, sig]
            ranef_terms = self._get_gaussian_ranef_mean(
                self.X_, d, traj_ids=np.where(sig)[0], row_ids=non_nan_ids,
                test_data=False)
            shared_terms = self._get_gaussian_shared_mean(
                self.X_[non_nan_ids, :], d)

            ti = self._traj_ids_for_target(d)
            for m in ti:
                others = ti[ti != m]
                x_m = self.X_[non_nan_ids, m]
                weighted_x2 = torch.sum(
                    self.R_[non_nan_ids, :][:, sig] * x_m[:, None] ** 2, dim=0)
                self.w_var_[m, d, sig] = (
                    lam * weighted_x2 + 1.0 / var0_eff[m, d, sig]) ** -1
                if len(others) > 0:
                    other_terms = torch.matmul(
                        self.X_[non_nan_ids, :][:, others],
                        self.w_mu_[others, d, :][:, sig])
                else:
                    other_terms = torch.zeros((n_non_nan, n_sig), dtype=torch.float64)
                sum_term = torch.sum(
                    self.R_[non_nan_ids, :][:, sig] * x_m[:, None] *
                    (shared_terms[:, None] + other_terms + ranef_terms -
                     self.Y_[non_nan_ids, d][:, None]), dim=0)
                self.w_mu_[m, d, sig] = self.w_var_[m, d, sig] * (
                    -lam * sum_term + mu0_DIV_var0[m, d, sig])

            # Non-active trajectory coefficients must not leak into means or KL.
            inactive_t = np.setdiff1d(np.arange(self.M_), ti)
            if len(inactive_t) > 0:
                self.w_mu_[inactive_t, d, :] = 0.0
                self.w_var_[inactive_t, d, :] = self.w_var0_[inactive_t, d][:, None]

            si = self._shared_predictor_ids_for_target(d)
            sp = self._shared_positions_for_target(d)
            if len(si) > 0 and not self._shared_target_is_frozen(d):
                if len(ti) > 0:
                    traj_terms = torch.matmul(
                        self.X_[non_nan_ids, :][:, ti],
                        self.w_mu_[ti, d, :][:, sig])
                else:
                    traj_terms = torch.zeros((n_non_nan, n_sig), dtype=torch.float64)
                for loc, (m_shared, jj) in enumerate(zip(si, sp)):
                    other_pos = np.delete(sp, loc)
                    other_ids = np.delete(si, loc)
                    x_j = self.X_[non_nan_ids, m_shared]
                    if len(other_ids) > 0:
                        shared_other = torch.matmul(
                            self.X_[non_nan_ids, :][:, other_ids],
                            self.w_mu_shared_[other_pos, d])
                    else:
                        shared_other = torch.zeros(n_non_nan, dtype=torch.float64)
                    weighted_x2 = torch.sum(
                        self.R_[non_nan_ids, :][:, sig] * x_j[:, None] ** 2, dim=0)
                    post_prec = torch.sum(lam * weighted_x2) + 1.0 / self.w_var0_shared_[jj, d]
                    self.w_var_shared_[jj, d] = post_prec ** -1
                    sum_term = torch.sum(
                        self.R_[non_nan_ids, :][:, sig] * lam[None, :] *
                        x_j[:, None] * (shared_other[:, None] + traj_terms +
                                       ranef_terms - self.Y_[non_nan_ids, d][:, None]))
                    self.w_mu_shared_[jj, d] = self.w_var_shared_[jj, d] * (
                        -sum_term + self.w_mu0_shared_[jj, d] /
                        self.w_var0_shared_[jj, d])
            # Inactive shared slots are harmless but keep them exactly at prior.
            inactive_sp = np.setdiff1d(np.arange(self.num_shared_preds_), sp)
            if len(inactive_sp) > 0 and not self._shared_target_is_frozen(d):
                self.w_mu_shared_[inactive_sp, d] = self.w_mu0_shared_[inactive_sp, d]
                self.w_var_shared_[inactive_sp, d] = self.w_var0_shared_[inactive_sp, d]

            if self.w_mu_fixed_ is not None:
                self.w_mu_[self.fixed_ids_] = self.w_mu_fixed_[self.fixed_ids_]
                self.w_var_[self.fixed_ids_] = self.w_var_fixed_[self.fixed_ids_]

    def update_w_gaussian_orig(self):
        """ Updates the variational distributions over predictor coefficients 
        corresponding to continuous (Gaussian) target variables. 
        """
        # Expand prior mean/variance to shape (M, D, K)
        mu0_eff = self.w_mu0_[:, :, None].expand(-1, -1, self.K_).clone()
        var0_eff = self.w_var0_[:, :, None].expand(-1, -1, self.K_).clone()
    
        # Apply soft override where specified
        if hasattr(self, 'w_mu0_override_') and self.w_mu0_override_ is not None:
            override_mask = ~torch.isnan(self.w_mu0_override_)
            mu0_eff[override_mask] = self.w_mu0_override_[override_mask]
            var0_eff[override_mask] = self.w_var0_override_[override_mask]
    
        mu0_DIV_var0 = mu0_eff / var0_eff
    
        for m in range(0, self.M_):
            ids = torch.ones(self.M_, dtype=bool)
            ids[m] = False
            for d in range(0, self.D_):
                if self.target_type_[d] == 'gaussian':
                    non_nan_ids = ~torch.isnan(self.Y_[:, d])
    
                    tmp1 = (self.lambda_a_[d, self.sig_trajs_] /
                            self.lambda_b_[d, self.sig_trajs_]) * \
                           (torch.sum(self.R_[:, self.sig_trajs_, None]
                                [non_nan_ids, :, :]*\
                                self.X_[non_nan_ids, None, :]**2, 0).T) \
                                [:, None, :]
    
                    self.w_var_[:, :, self.sig_trajs_] = \
                        (tmp1 + (1.0 / var0_eff[:, :, self.sig_trajs_]))**-1
    
                    ranef_terms = torch.zeros(torch.sum(non_nan_ids),
                                              torch.sum(self.sig_trajs_))
                    if self.ranef_indices_ is not None:
                        ranef_terms = torch.einsum('nkm,nm->nk',
                            self.u_mu_[self.N_to_G_index_map_, d, :, :],
                                self.X_)[:, self.sig_trajs_]
    
                    sum_term = torch.sum(
                        self.R_[non_nan_ids, :][:, self.sig_trajs_] *
                        self.X_[non_nan_ids, m, None] *
                        (torch.matmul(self.X_[:, ids][non_nan_ids, :],
                            self.w_mu_[ids, d, :][:, self.sig_trajs_]) +
                         ranef_terms -
                         self.Y_[non_nan_ids, d][:, None]), 0)
    
                    self.w_mu_[m, d, self.sig_trajs_] = \
                        self.w_var_[m, d, self.sig_trajs_] * (
                            -(self.lambda_a_[d, self.sig_trajs_] /
                              self.lambda_b_[d, self.sig_trajs_]) * sum_term +
                            mu0_DIV_var0[m, d, self.sig_trajs_]
                        )
    
                # Apply hard fix after all updates (if needed)
                if self.w_mu_fixed_ is not None:
                    self.w_mu_[self.fixed_ids_] = \
                        self.w_mu_fixed_[self.fixed_ids_]
                    self.w_var_[self.fixed_ids_] = \
                        self.w_var_fixed_[self.fixed_ids_]
                        

    def update_lambda(self):
        """Update Gaussian residual precisions using target-specific masks."""
        if self._use_legacy_meanfield_updates():
            return self.update_lambda_orig()
        for d in range(self.D_):
            if (self.target_type_[d] != 'gaussian' or
                    self._target_is_frozen(d) or
                    self._precision_target_is_frozen(d)):
                continue
            non_nan = ~torch.isnan(self.Y_[:, d])
            self.lambda_a_[d, self.sig_trajs_] = self.lambda_a0_mod_[d, None] +                 0.5 * torch.sum(self.R_[:, self.sig_trajs_][non_nan, :], 0)[None, :]
            x = self.X_[non_nan, :]
            sig_ids = np.where(self.sig_trajs_)[0]
            shared_mean = self._get_gaussian_shared_mean(x, d)
            traj_mean = self._get_gaussian_traj_mean(x, d, traj_ids=sig_ids)
            ranef_mean = self._get_gaussian_ranef_mean(
                self.X_, d, traj_ids=sig_ids, row_ids=non_nan, test_data=False)

            si = self._shared_predictor_ids_for_target(d)
            sp = self._shared_positions_for_target(d)
            shared_var = torch.zeros(int(torch.sum(non_nan)), dtype=torch.float64)
            if len(si) > 0:
                shared_var = torch.sum(x[:, si] ** 2 *
                                       self.w_var_shared_[sp, d].unsqueeze(0), dim=1)
            ti = self._traj_ids_for_target(d)
            if len(ti) > 0:
                traj_var = torch.sum(
                    x[:, None, ti] ** 2 *
                    self.w_var_[ti, d, :][:, self.sig_trajs_].T[None, :, :], dim=2)
            else:
                traj_var = torch.zeros((int(torch.sum(non_nan)), len(sig_ids)), dtype=torch.float64)

            ranef_ids = self._ranef_ids_for_target(d)
            if len(ranef_ids) > 0:
                us = self.u_Sig_[self.N_to_G_index_map_, d, :, :, :][non_nan]
                us = us[:, :, ranef_ids, :][:, :, :, ranef_ids]
                z = x[:, ranef_ids]
                ranef_var = torch.einsum('ni,nkij,nj->nk', z, us[:, self.sig_trajs_], z)
            else:
                ranef_var = torch.zeros((int(torch.sum(non_nan)), len(sig_ids)), dtype=torch.float64)

            y = self.Y_[non_nan, d][:, None]
            sm = shared_mean[:, None]
            sq = (y ** 2 - 2*y*(sm + traj_mean + ranef_mean) +
                  shared_var[:, None] + traj_var + ranef_var +
                  sm**2 + traj_mean**2 + ranef_mean**2 +
                  2*sm*traj_mean + 2*sm*ranef_mean + 2*traj_mean*ranef_mean)
            self.lambda_b_[d, self.sig_trajs_] = self.lambda_b0_mod_[d, None] +                 0.5 * torch.sum(self.R_[non_nan, :][:, self.sig_trajs_] * sq, dim=0)

    def update_lambda_orig(self):
        """Updates the variational distribution over latent variable lambda.
        """
        for d in range(self.D_):
            if self.target_type_[d] == 'gaussian':
                non_nan_ids = ~torch.isnan(self.Y_[:, d])

                self.lambda_a_[d, self.sig_trajs_] = \
                    self.lambda_a0_mod_[d, None] + \
                    0.5*torch.sum(self.R_[:, self.sig_trajs_][non_nan_ids, :], 0)\
                    [None, :]

                #---------------------------------------------------------------
                # Tally ranef terms
                #---------------------------------------------------------------
                ranef_terms = torch.zeros(torch.sum(non_nan_ids), self.K_)
                if self.ranef_indices_ is not None:
                    ranef_term1 = -2*(self.Y_[non_nan_ids, d].unsqueeze(-1)*\
                        torch.sum(self.u_mu_[self.N_to_G_index_map_, d, :, :]\
                        [non_nan_ids, :, :]*self.X_[non_nan_ids, :].unsqueeze(1),
                                  dim=-1))

                    ranef_term2 = 2*torch.matmul(self.X_[non_nan_ids, :],
                        self.w_mu_[:, d, :])*\
                        torch.sum(self.u_mu_[self.N_to_G_index_map_, d, :, :]\
                        [non_nan_ids, :, :]*self.X_[non_nan_ids, :].unsqueeze(1),
                                  dim=-1)

                    u_Sig_times_X = torch.einsum('nkij,ni->nkj',
                        self.u_Sig_[self.N_to_G_index_map_, d, :, :, :],
                        self.X_[non_nan_ids, :])
                    X_times_u_Sig_times_X = torch.einsum('nkj,nj->nk', \
                        u_Sig_times_X, self.X_[non_nan_ids, :])
                    ranef_term3 = X_times_u_Sig_times_X + \
                        torch.sum(self.u_mu_[self.N_to_G_index_map_, d, :, :]*\
                            self.X_[non_nan_ids, :].unsqueeze(1), dim=-1)**2

                    ranef_terms = ranef_term1 + ranef_term2 + ranef_term3

                tmp = (torch.mm(self.w_mu_[:, d, self.sig_trajs_].T, \
                           self.X_[non_nan_ids, :].T)**2).T + \
                           torch.sum((self.X_[non_nan_ids, None, :]**2)*\
                                  (self.w_var_[:, d, self.sig_trajs_].T)\
                                  [None, :, :], 2)

                self.lambda_b_[d, self.sig_trajs_] = \
                    self.lambda_b0_mod_[d, None] + \
                    0.5*torch.sum(self.R_[non_nan_ids, :][:, self.sig_trajs_]*\
                            (ranef_terms[:, self.sig_trajs_] + tmp - \
                             2*self.Y_[non_nan_ids, d, None]*\
                             torch.mm(self.X_[non_nan_ids, :], \
                                    self.w_mu_[:, d, self.sig_trajs_]) + \
                             self.Y_[non_nan_ids, d, None]**2), 0)

    def update_u(self):
        """Updates the variational distribution over the random effects.
        Supports shared continuous fixed effects across trajectories.
        """
        if self._use_legacy_meanfield_updates():
            return self.update_u_orig()
        col_names = [f'col_{i}' for i in range(self.M_)]
    
        has_shared = hasattr(self, 'num_shared_preds_') and (self.num_shared_preds_ > 0)
    
        for dd, tt in enumerate(self.target_names_):
            if self.target_type_[dd] != 'gaussian':
                continue
    
            # Shared mean for this target across all observations
            shared_mean = np.zeros(self.N_)
            if has_shared:
                shared_mean = torch.matmul(
                    self.X_[:, self.shared_indices_],
                    self.w_mu_shared_[:, dd]
                ).detach().cpu().numpy()
    
            for kk in np.where(self.sig_trajs_)[0]:
                # ---------------------------------------------------------------
                # Compute the left part
                # ---------------------------------------------------------------
                tmp_vec = self.R_[:, kk] * (
                    -np.dot(self.X_, self.w_mu_[:, dd, kk]) -
                    shared_mean +
                    self.Y_[:, dd].numpy()
                )
    
                tmp_mat = (self.df_[self.predictor_names_].values.T *
                           tmp_vec[np.newaxis, :].numpy()).T
    
                df_tmp = pd.DataFrame(tmp_mat, columns=col_names)
                groupby_col = self.gb_.keys
                df_tmp['id'] = self.df_[groupby_col].values
    
                left_term = (self.lambda_a_[dd, kk] / self.lambda_b_[dd, kk]) * \
                    df_tmp.groupby('id')[col_names].sum().values
    
                # ---------------------------------------------------------------
                # Compute the right part
                # ---------------------------------------------------------------
                tmp_vec = (self.lambda_a_[dd, kk] / self.lambda_b_[dd, kk]) * \
                    self._get_group_responsibilities()[:, kk]
    
                tmp_mat = (self.G_r_r_.permute(2, 1, 0) *
                     tmp_vec[np.newaxis, np.newaxis, :]).permute(2, 1, 0) + \
                     self.invSig0_[tt][np.newaxis, :, :]
    
                right_term = torch.inverse(tmp_mat)
    
                u_Sig_slice = self.u_Sig_[:, dd, kk, self.ranef_indices_, :]
                u_Sig_slice[:, :, self.ranef_indices_] = right_term
                self.u_Sig_[:, dd, kk, self.ranef_indices_, :] = u_Sig_slice
    
                # ---------------------------------------------------------------
                # Compute the left-right product
                # ---------------------------------------------------------------
                dot_products = torch.bmm(
                    right_term,
                    left_term[:, self.ranef_indices_].unsqueeze(-1)
                ).squeeze(-1)
    
                for ii, ri in enumerate(np.where(self.ranef_indices_)[0]):
                    self.u_mu_[:, dd, kk, int(ri)] = dot_products[:, ii]
                
    def update_u_orig(self):
        """Updates the variational distribution over the random effects
        """    
        col_names = [f'col_{i}' for i in range(self.M_)]
        for dd, tt in enumerate(self.target_names_):
           for kk in np.where(self.sig_trajs_)[0]:
               #----------------------------------------------------------------
               # Compute the left part
               #----------------------------------------------------------------
               tmp_vec = self.R_[:, kk]*(-np.dot(self.X_, self.w_mu_[:,dd,kk]) \
                                         + self.Y_[:, dd].numpy())
    
               tmp_mat = (self.df_[self.predictor_names_].values.T*\
                          tmp_vec[np.newaxis, :].numpy()).T
    
               df_tmp = pd.DataFrame(tmp_mat, columns=col_names)
               groupby_col = self.gb_.keys
               df_tmp['id'] = self.df_[groupby_col].values
    
               left_term = (self.lambda_a_[dd, kk]/self.lambda_b_[dd, kk])*\
                   df_tmp.groupby('id')[col_names].sum().values
               
               #----------------------------------------------------------------
               # Compute the right part
               #----------------------------------------------------------------
               tmp_vec = (self.lambda_a_[dd, kk]/self.lambda_b_[dd, kk])*\
                   self._get_group_responsibilities()[:, kk]

               tmp_mat = (self.G_r_r_.permute(2, 1, 0) * \
                    tmp_vec[np.newaxis, np.newaxis, :]).permute(2, 1, 0) + \
                    self.invSig0_[tt][np.newaxis, :, :]
               
               #tmp_mat = \
               #    (self.G_r_r_.T*tmp_vec[np.newaxis, np.newaxis, :]).T + \
               #    self.invSig0_[tt][np.newaxis, :, :]
               
               right_term = torch.inverse(tmp_mat)

               # The following approach to setting the proper values of u_Sig_
               # is needed because of how PyTorch handles advanced indexing
               # operations
               u_Sig_slice = self.u_Sig_[:, dd, kk, self.ranef_indices_, :]
               u_Sig_slice[:, :, self.ranef_indices_] = right_term
               self.u_Sig_[:, dd, kk, self.ranef_indices_, :] = u_Sig_slice
        
               #----------------------------------------------------------------
               # Compute the left-right product
               #----------------------------------------------------------------
               dot_products = torch.bmm(right_term, \
                    left_term[:, self.ranef_indices_].unsqueeze(-1)).squeeze(-1)
               for ii, ri in enumerate(np.where(self.ranef_indices_)[0]):
                   self.u_mu_[:, dd, kk, int(ri)] = dot_products[:, ii]

               
#    def sample(self, index=None, x=None):
#        """sample from the posterior distribution using the input data.
#
#        Parameters
#        ----------
#        index : int, optional
#            The data sample index at which to sample. If none specified, samples
#            will be drawn for all of the 'N' sample points.
#
#        x : torch.Tensor, shape ( M ), optional
#            Only relevant if 'index' is also specified. If both 'index' and 'x'
#            are specified, a sample will be drawn for the data point specified
#            by 'index', using the predictor values specified by 'x'.  If 'x' is
#            not specified, the original predictor values for the 'index' data
#            point will be used to draw the sample. Here, 'M' is the dimension of
#            the predictors.
#
#        Returns
#        -------
#        y_rep : torch.Tensor, shape ( N, M ) or ( M )
#            The sample(s) randomly drawn from the posterior distribution
#        """
#        if index is None:
#            indices = range(0, self.N_)
#            y_rep = torch.zeros([self.N_, self.D_])
#            X = self.X_
#        else:
#            if not isinstance(index, int) and not isinstance(index, np.int64):
#                raise ValueError('index must be an integer if specified')
#
#            indices = range(index, index+1)
#            y_rep = torch.zeros([1, self.D_])
#
#            if x is not None:
#                if len(x.shape) != 1:
#                    raise ValueError('x must be a vector')
#
#                if x.shape[0] != self.M_:
#                    raise ValueError('x has incorrect dimension')
#                    
#        for n in indices:
#            z = torch.multinomial(self.R_[n, :]/torch.sum(self.R_[n, :]), 1)
#            for d in range(0, self.D_):
#                if self.target_type_[d] == 'gaussian':
#
#                    scale = 1./self.lambda_b_[d, z]
#                    shape = self.lambda_a_[d, z]
#                    var = 1./torch.distributions.Gamma(shape, scale).sample()
#
#                    mean = self.w_mu_[:, d, z][:, 0]
#                    covariance_matrix = torch.diag(self.w_var_[:, d, z][:, 0])
#                    dist = torch.distributions.\
#                        MultivariateNormal(mean, covariance_matrix)
#                    co = dist.sample()
#
#                    mu = torch.matmul(co, x if x is not None else self.X_[n, :])
#
#                    y_rep[n if index is None else 0, d] = \
#                        torch.sqrt(var)*torch.randn(1) + mu
#
#                else:
#                    # Target assumed to be binary
#                    mean = self.w_mu_[:, d, z][:, 0]
#                    covariance_matrix = self.w_covmat_[:, :, d, z][:, 0]
#                    dist = torch.distributions.\
#                        MultivariateNormal(mean, covariance_matrix)
#                    co = dist.sample()
#
#                    mu = torch.matmul(co, x if x is not None else self.X_[n, :])
#                    p = torch.exp(mu)/(1 + torch.exp(mu))
#                    y_rep[n if index is None else 0, d] = \
#                        torch.distributions.Binomial(1, p).sample()
#
#        return y_rep

#    def lppd(self, y, index, S=20, x=None):
#        """Compute the log pointwise predictive density (lppd) at a specified
#        point.
#
#        # TODO: test binary implementation
#
#        This function implements equation 7.5 of 'Bayesian Data Analysis, Third
#        Edition' for a single point.
#
#        Parameters
#        ----------
#        y : torch.Tensor, shape ( D )
#            The vector of target values at which to compute the log pointwise
#            predictive density.
#
#        index : int, optional
#            The data sample index at which to sample.
#
#        S : int, optional
#            The number of samples to draw in order to compute the lppd.
#
#        x : torch.Tensor, shape ( M ), optional
#            If specified, a sample will be drawn for the data point specified
#            by 'index', using the predictor values specified by 'x'.  If 'x' is
#            not specified, the original predictor values for the 'index' data
#            point will be used to draw the sample. Here, 'M' is the dimension of
#            the predictors.
#
#        Returns
#        -------
#        log_dens : float
#            The computed lppd.
#
#        References
#        ----------
#        Gelman et al, 'Bayesian Data Analysis, 3rd Edition'
#        """        
#        if not isinstance(index, int):
#            raise ValueError('index must be an integer')
#    
#        if x is not None:
#            if len(x.shape) != 1:
#                raise ValueError('x must be a vector')
#    
#            if x.shape[0] != self.M_:
#                raise ValueError('x has incorrect dimension')
#    
#        y = torch.from_numpy(y).float()
#        accums = torch.zeros([self.D_, S])
#        
#        for s in range(0, S):  
#            z = torch.multinomial(self.R_[index, :], 1)
#            for d in range(0, self.D_):
#                if self.target_type_[d] == 'gaussian':
#                    mu = self.w_mu_[:, d, z][0]
#                    var = self.w_var_[:, d, z][0]
#                    co = MultivariateNormal(mu, torch.diag(var)).sample()
#    
#                    if x is not None:
#                        mu = torch.dot(co, x)
#                    else:
#                        mu = torch.dot(co, self.X_[index, :])
#    
#                    shape = self.lambda_a_[d, z]
#                    scale = 1./self.lambda_b_[d, z]
#                    var = 1./Gamma(shape, scale).sample()
#    
#                    accums[d, s] = torch.clamp((1/torch.sqrt(var*2*torch.pi))*\
#                      torch.exp((-(0.5/var)*(y[d] - mu)**2).float()),
#                      1e-300, 1e300) 
#                else:
#                    mu = self.w_mu_[:, d, z][0]
#                    cov = self.w_covmat_[:, :, d, z]
#                    co = MultivariateNormal(mu, cov).sample()
#    
#                    if x is not None:
#                        mu = torch.dot(co, x)
#                    else:
#                        mu = torch.dot(co, self.X_[index, :])
#    
#                    accums[d, s] = \
#                        torch.clamp((torch.exp(mu)**y[d])/(1 + torch.exp(mu)),
#                                    1e-300, 1e300)
#    
#        log_dens = torch.sum(torch.log(torch.mean(accums, 1)))
#    
#        return log_dens.item()
    

    def cast_to_torch(self):
        """Casts numpy arrays to torch tensors
        """
        if not torch.is_tensor(self.Y_):
            self.Y_ = torch.from_numpy(self.Y_).double()

        if not torch.is_tensor(self.X_):
            self.X_ = torch.from_numpy(self.X_).double()

        if not torch.is_tensor(self.R_):
            self.R_ = torch.from_numpy(self.R_).double()

        if not torch.is_tensor(self.w_mu_):
            self.w_mu_ = torch.from_numpy(self.w_mu_).double()

        if not torch.is_tensor(self.w_var_):
            self.w_var_ = torch.from_numpy(self.w_var_).double()
            
        if not torch.is_tensor(self.lambda_a_):
            self.lambda_a_ = torch.from_numpy(self.lambda_a_).double()
            self.lambda_b_ = torch.from_numpy(self.lambda_b_).double()            

        if not torch.is_tensor(self.v_a_):
            self.v_a_ = torch.from_numpy(self.v_a_)
            self.v_b_ = torch.from_numpy(self.v_b_)            
            

    def log_likelihood(self):
        """Compute the log-likelihood given expected values of the latent
        variables.
    
        TODO: Test implementation of binary targets
    
        Returns
        -------
        log_likelihood : float
            The log-likelihood
        """
        if not torch.is_tensor(self.Y_):
            Y = torch.from_numpy(self.Y_).double()
        else:
            Y = self.Y_
    
        if not torch.is_tensor(self.X_):
            X = torch.from_numpy(self.X_).double()
        else:
            X = self.X_
    
        if not torch.is_tensor(self.R_):
            R = torch.from_numpy(self.R_).double()
        else:
            R = self.R_
    
        if not torch.is_tensor(self.w_mu_):
            w_mu = torch.from_numpy(self.w_mu_).double()
        else:
            w_mu = self.w_mu_
    
        if 'G_' not in dir(self):
            self.G_ = self.gb_.ngroups
    
        if 'N_to_G_index_map_' not in dir(self):
            self._set_N_to_G_index_map()
    
        if 'ranef_indices_' not in dir(self):
            self.ranef_indices_ = None
    
        if not torch.is_tensor(self.lambda_a_):
            lambda_a = torch.from_numpy(self.lambda_a_).double()
            lambda_b = torch.from_numpy(self.lambda_b_).double()
        else:
            lambda_a = self.lambda_a_
            lambda_b = self.lambda_b_
    
        has_shared = hasattr(self, 'num_shared_preds_') and (self.num_shared_preds_ > 0)
    
        tmp_k = torch.zeros(self.N_, dtype=torch.float64)
        for kk in range(self.K_):
            tmp_d = torch.zeros(self.N_, dtype=torch.float64)
            for dd in range(self.D_):
                ids = torch.isnan(Y[:, dd]) == 0
    
                if self.target_type_[dd] == 'gaussian':
                    mu = self._get_gaussian_mean(
                        X,
                        dd,
                        traj_ids=[kk],
                        test_data=False
                    ).squeeze(1)

                    v = lambda_b[dd, kk] / lambda_a[dd, kk]
                    co = torch.log(1 / torch.sqrt(2. * torch.pi * v))

                    tmp_d[ids] += co - ((Y[ids, dd] - mu[ids]) ** 2) / (2. * v)
                else:
                    # Target assumed to be binary
                    prod = torch.sum(X * w_mu[:, dd, kk], dim=1)
                    tmp_d[ids] += prod[ids] * Y[ids, dd] - \
                        torch.log(1 + torch.exp(prod[ids]))
    
            tmp_k = tmp_k + R[:, kk] * tmp_d
    
        log_likelihood = torch.sum(tmp_k)
    
        return log_likelihood
            
    def log_likelihood_orig(self):
        """Compute the log-likelihood given expected values of the latent 
        variables.
    
        TODO: Test implementation of binary targets
    
        Returns
        -------
        log_likelihood : float
            The log-likelihood
        """
        if not torch.is_tensor(self.Y_):
            Y = torch.from_numpy(self.Y_).double()
        else:
            Y = self.Y_

        if not torch.is_tensor(self.X_):
            X = torch.from_numpy(self.X_).double()
        else:
            X = self.X_

        if not torch.is_tensor(self.R_):
            R = torch.from_numpy(self.R_).double()
        else:
            R = self.R_

        if not torch.is_tensor(self.w_mu_):
            w_mu = torch.from_numpy(self.w_mu_).double()
        else:
            w_mu = self.w_mu_

        if 'G_' not in dir(self):
            self.G_ = self.gb_.ngroups

        if 'N_to_G_index_map_' not in dir(self):            
            self._set_N_to_G_index_map()

        if 'ranef_indices_' not in dir(self):            
            self.ranef_indices_ = None
            
        if not torch.is_tensor(self.lambda_a_):
            lambda_a = torch.from_numpy(self.lambda_a_).double()
            lambda_b = torch.from_numpy(self.lambda_b_).double()            
        else:
            lambda_a = self.lambda_a_
            lambda_b = self.lambda_b_                        

        tmp_k = torch.zeros(self.N_, dtype=torch.float64)
        for kk in range(self.K_):
            tmp_d = torch.zeros(self.N_, dtype=torch.float64)
            for dd in range(self.D_):
                # Some of the target variables can be missing (NaNs). Exclude
                # these from the computation.
                ids = torch.isnan(Y[:, dd]) == 0

                if ('u_mu_' not in dir(self)) or \
                   (self.target_type_[dd] != 'gaussian'):
                    u_mu = torch.zeros(self.G_, self.D_, self.K_, self.M_)
                else:
                    u_mu = self.u_mu_
                                
                if self.target_type_[dd] == 'gaussian':
                    mu = torch.sum(self.X_ * \
                        (self.w_mu_[:, dd, kk].unsqueeze(0) + \
                         u_mu[self.N_to_G_index_map_, dd, kk, :]), 1)
                    
                    v = lambda_b[dd, kk]/lambda_a[dd, kk]
                    co = torch.log(1/torch.sqrt(2.*torch.pi*v))
    
                    tmp_d[ids] += co - ((Y[ids, dd]-mu[ids])**2)/(2.*v)
                else:
                    # Target assumed to be binary
                    prod = torch.sum(self.X_ * self.w_mu_[:, dd, kk], 1)
                    tmp_d[ids] += prod[ids]*self.Y_[ids, dd] - \
                        torch.log(1 + torch.exp(prod[ids]))
                    
            tmp_k = tmp_k + R[ids, kk]*tmp_d
        log_likelihood = torch.sum(tmp_k)
                
        return log_likelihood


    def bic(self):
        """Computes the Bayesian Information Criterion according to formula 4.1
        in the reference.
    
        Returns
        -------
        bic_obs[, bic_groups] : float or tuple
            The BIC values.
        """
        self.cast_to_torch()
    
        ll = self.log_likelihood()
        num_trajs = torch.sum(torch.sum(self.R_, 0) > 0.0)
    
        num_gaussian_targets = self.D_ - self.num_binary_targets_
    
        has_shared = hasattr(self, 'num_shared_preds_')
        if has_shared:
            num_shared_preds = self.num_shared_preds_
            num_traj_preds = self.num_traj_preds_
        else:
            num_shared_preds = 0
            num_traj_preds = self.M_
    
        # Binary targets remain trajectory-specific over full predictor space
        num_binary_params = 2 * num_trajs * self.M_ * self.num_binary_targets_
    
        # Gaussian targets:
        #   - trajectory-specific coefficients and variances
        #   - shared coefficients and variances
        num_gaussian_traj_params = 2 * num_trajs * num_traj_preds * num_gaussian_targets
        num_gaussian_shared_params = 2 * num_shared_preds * num_gaussian_targets
    
        # Trajectory weights
        num_weight_params = num_trajs - 1.
    
        # Gamma params for Gaussian residual precisions
        num_lambda_params = 2 * num_trajs * num_gaussian_targets
    
        num_params = (
            num_binary_params +
            num_gaussian_traj_params +
            num_gaussian_shared_params +
            num_weight_params +
            num_lambda_params
        )
    
        # Add estimates of random effects to the total number of parameters if needed
        if self.ranef_indices_ is not None:
            num_ranefs = np.sum(self.ranef_indices_)
            num_params += num_trajs * num_ranefs * num_gaussian_targets * self.G_
    
        num_obs_tally = 0
        for d in range(self.D_):
            num_obs_tally = num_obs_tally + \
                torch.sum(torch.isnan(self.Y_[:, d]) == False)
    
        bic_obs = ll - 0.5 * num_params * torch.log(num_obs_tally)
    
        if self.gb_ is not None:
            num_subjects = self.gb_.ngroups
            bic_groups = ll - 0.5 * num_params * np.log(num_subjects)
            return (bic_obs, bic_groups)
        else:
            return bic_obs
    
    def bic_orig(self):
        """Computes the Bayesian Information Criterion according to formula 4.1 
        in the reference. Assumes same number of parameters for each trajectory 
        and for each target dimension.
    
        Returns
        -------
        bic_obs[, bic_groups] : float or tuple
            The BIC values. It 'groupby' was specified during the fitting 
            routine, the groups will indicate the number of individuals in the 
            data set. In this case, two BIC values will be computed: one in 
            which N is taken to be the number of observations (underestimates 
            true BIC) and one in which N is taken to be the number of subjects 
            (overstates true BIC). If the number of subjects can not be 
            ascertained, a single BIC value (where N is taken to be the number 
            of observations) is returned.
    
        References
        ----------
        Nagin DS, Group-based modeling of development. Harvard University Press; 
        2005.
        """
        self.cast_to_torch()
        
        ll = self.log_likelihood()
        num_trajs = torch.sum(torch.sum(self.R_, 0) > 0.0)
    
        # The first term below tallies the number of predictors for each
        # trajectory (means and variances) and for each target variable. Here we
        # assume the same number of predictors for each trajectory and for each
        # target variable. The second term tallies the number of parameters
        # derived from the total number of trajectories (i.e. the trajectory
        # weights). They must sum to one, that's why we subtract by one (the
        # last parameter value is determined by the sum of the others). We also
        # include the parameters estimated for each trajectory's residual
        # variance (2 params estimated for each Gamma distribution)
        num_params = (2*num_trajs*self.M_*self.D_) + (num_trajs - 1.) + \
            2*num_trajs*(self.D_ - self.num_binary_targets_)

        # Add estimates of random effects to the total number of parameters if
        # needed
        if self.ranef_indices_ is not None:
            num_ranefs = np.sum(self.ranef_indices_)
            num_params += num_trajs*num_ranefs*\
                (self.D_ - self.num_binary_targets_)*self.G_
        
        # Per recommendation in the reference, two BICs are computed: one in
        # which N is taken to be the number of observations (overstates true
        # "N") and one in which N is taken to be the number of subjects
        # (understates true "N"). Note that when we compute the total number of
        # observations, we sum across each of the target variable dimensions,
        # and for each dimension, we only consider those instances with
        # non-NaN values.
        num_obs_tally = 0
        for d in range(self.D_):
            num_obs_tally = num_obs_tally + \
                torch.sum(torch.isnan(self.Y_[:, d]) == False)
        
        bic_obs = ll - 0.5*num_params*torch.log(num_obs_tally)
        
        if self.gb_ is not None:
            num_subjects = self.gb_.ngroups
            bic_groups = ll - 0.5*num_params*np.log(num_subjects)
    
            return (bic_obs, bic_groups)
        else:
            return bic_obs


    def compute_waic2(self, S=100, seed=None):
        """Computes the Watanabe-Akaike (aka widely available) information
        criterion, using the variance of individual terms in the log predictive
        density summed over the observed row-target entries.
    
        Missing target values are ignored by assigning likelihood contribution 1.0
        (log contribution 0.0) for those row-target entries.
    
        Parameters
        ----------
        S : integer, optional
            The number of draws from the posterior to use when computing the
            required expectations.
    
        seed : int, optional
            The seed to use for reproducibility. If None, the default
            random seed will be used.
    
        Returns
        -------
        waic2 : float
            The Watanabe-Akaike information criterion.
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
    
        if 'N_to_G_index_map_' not in dir(self):
            self._set_N_to_G_index_map()
    
        if ('group_first_index_' not in dir(self)) or \
           (self.group_first_index_ is None):
            if self.gb_ is not None:
                group_first_index = np.zeros(self.N_, dtype=bool)
                for _, vv in self.gb_.groups.items():
                    group_first_index[vv[0]] = True
                self.group_first_index_ = group_first_index
            else:
                self.group_first_index_ = np.ones(self.N_, dtype=bool)
    
        if not hasattr(self, 'ranef_indices_'):
            self.ranef_indices_ = None
    
        has_shared = hasattr(self, 'num_shared_preds_') and \
            (self.num_shared_preds_ > 0)
    
        sig_traj_ids = np.where(self.sig_trajs_)[0]
        num_trajs = len(sig_traj_ids)
    
        # ----------------------------------------------------------------------
        # Sample trajectory assignments at the subject/group level, then repeat
        # across rows belonging to each subject.
        # ----------------------------------------------------------------------
        group_probs = self._get_group_responsibilities()[:, self.sig_trajs_]
        if group_probs.ndim == 1:
            group_probs = group_probs.unsqueeze(1)
    
        # Robust renormalization
        group_probs = group_probs / group_probs.sum(dim=1, keepdim=True)
    
        traj_samples = torch.multinomial(
            group_probs,
            num_samples=S,
            replacement=True
        )[self.N_to_G_index_map_, :]
    
        traj_samples_one_hot = torch.zeros(
            self.N_, S, num_trajs, dtype=torch.float64
        )
        traj_samples_one_hot.scatter_(2, traj_samples.unsqueeze(-1), 1.0)
    
        # ----------------------------------------------------------------------
        # likelihood_samples[n, d, s] = p(y_nd | posterior draw s)
        #
        # For missing y_nd, set likelihood contribution to 1 so that:
        #   log(mean_s likelihood)) = log(1) = 0
        # and
        #   var_s(log likelihood) = 0
        # ----------------------------------------------------------------------
        likelihood_samples = torch.ones(self.N_, self.D_, S, dtype=torch.float64)
    
        for dd in range(self.D_):
            obs_ids = ~torch.isnan(self.Y_[:, dd])
    
            # If this target dimension is completely missing, skip it
            if torch.sum(obs_ids) == 0:
                continue
    
            co_x_preds = torch.zeros(self.N_, S, num_trajs, dtype=torch.float64)
    
            # ------------------------------------------------------------------
            # Sample shared fixed effects once per target dimension
            # ------------------------------------------------------------------
            shared_linpred = torch.zeros(self.N_, S, dtype=torch.float64)
            if has_shared and self.target_type_[dd] == 'gaussian':
                shared_mu = self.w_mu_shared_[:, dd].expand(S, -1)
                shared_std = torch.sqrt(self.w_var_shared_[:, dd].expand(S, -1))
                shared_w_samples = torch.normal(mean=shared_mu, std=shared_std)
    
                X_shared = self.X_[:, self.shared_indices_]
                shared_linpred = torch.matmul(X_shared, shared_w_samples.T)
    
            for ii, kk in enumerate(sig_traj_ids):
                # --------------------------------------------------------------
                # Sample trajectory-specific fixed effects
                # --------------------------------------------------------------
                w_samples = torch.normal(
                    mean=self.w_mu_[:, dd, kk].expand(S, -1),
                    std=torch.sqrt(self.w_var_[:, dd, kk].expand(S, -1))
                )
    
                # Shared predictors should not contribute through the
                # trajectory-specific Gaussian block
                if has_shared and self.target_type_[dd] == 'gaussian':
                    w_samples[:, self.shared_indices_] = 0.0
    
                # --------------------------------------------------------------
                # Sample random effects for Gaussian targets, if present
                # --------------------------------------------------------------
                if self.ranef_indices_ is not None and self.target_type_[dd] == 'gaussian':
                    u_mu_tmp = self.u_mu_[:, dd, kk, self.ranef_indices_].unsqueeze(1)
    
                    u_Sig_tmp = self.u_Sig_[:, dd, kk, self.ranef_indices_, :] \
                        [:, :, self.ranef_indices_].unsqueeze(1)
    
                    mvn = MultivariateNormal(
                        u_mu_tmp.expand(-1, S, -1),
                        u_Sig_tmp.expand(-1, S, -1, -1)
                    )
    
                    # Subject-level draws -> row-level draws
                    ranef_samples = mvn.sample()[self.N_to_G_index_map_, :, :]
    
                    ranef_samples_holder = torch.zeros(
                        self.N_, S, self.M_, dtype=torch.float64
                    )
                    ranef_samples_holder[:, :, self.ranef_indices_] = ranef_samples
    
                    co_samples = w_samples.unsqueeze(0).repeat(self.N_, 1, 1) + \
                        ranef_samples_holder
                else:
                    co_samples = w_samples.unsqueeze(0).repeat(self.N_, 1, 1)
    
                assert co_samples.shape == (self.N_, S, self.M_)
    
                traj_ranef_linpred = torch.einsum('nsm,nm->ns', co_samples, self.X_)
    
                if self.target_type_[dd] == 'gaussian':
                    co_x_preds[:, :, ii] = traj_ranef_linpred + shared_linpred
                else:
                    co_x_preds[:, :, ii] = traj_ranef_linpred
    
            # ------------------------------------------------------------------
            # Select the prediction implied by the sampled trajectory draw
            # ------------------------------------------------------------------
            pred_samples = (co_x_preds * traj_samples_one_hot).sum(dim=2)  # (N, S)
    
            # ------------------------------------------------------------------
            # Compute likelihood samples only on observed entries
            # ------------------------------------------------------------------
            if self.target_type_[dd] == 'gaussian':
                lambda_b_ = self.lambda_b_[dd, sig_traj_ids].unsqueeze(0)
                lambda_a_ = self.lambda_a_[dd, sig_traj_ids].unsqueeze(0)
    
                # Gamma(shape, rate)
                prec_draws_by_traj = torch.distributions.Gamma(
                    lambda_a_, lambda_b_
                ).sample((S,)).squeeze(1)  # (S, K)
    
                prec_samples = (
                    prec_draws_by_traj.unsqueeze(0) * traj_samples_one_hot
                ).sum(dim=2)  # (N, S)
    
                y_obs = self.Y_[obs_ids, dd].unsqueeze(-1)
                pred_obs = pred_samples[obs_ids, :]
                prec_obs = prec_samples[obs_ids, :]
    
                likelihood_samples[obs_ids, dd, :] = \
                    ((prec_obs / (2 * torch.pi)) ** 0.5) * \
                    torch.exp(-0.5 * prec_obs * (y_obs - pred_obs) ** 2)
    
            elif self.target_type_[dd] == 'binary':
                y_obs = self.Y_[obs_ids, dd].unsqueeze(-1)
                pred_obs = pred_samples[obs_ids, :]
    
                # Stable Bernoulli probability computation
                p_obs = torch.sigmoid(pred_obs)
    
                likelihood_samples[obs_ids, dd, :] = \
                    (p_obs ** y_obs) * ((1.0 - p_obs) ** (1.0 - y_obs))
    
            else:
                raise AttributeError('Unknown target type')
    
        # ----------------------------------------------------------------------
        # Tally pointwise contributions over row-target cells
        # ----------------------------------------------------------------------
        likelihood_samples_clipped = torch.clamp(likelihood_samples, min=1e-45)
    
        log_mean_lik = torch.log(torch.mean(likelihood_samples_clipped, dim=2))
        log_lik_draws = torch.log(likelihood_samples_clipped)
    
        lppd = torch.sum(log_mean_lik)
        pwaic = torch.sum(torch.var(log_lik_draws, dim=2, unbiased=False))
    
        waic2 = -2.0 * (lppd - pwaic)
    
        return waic2.item() if torch.is_tensor(waic2) else waic2
        
    def compute_waic2_orig(self, S=100, seed=None):
        """Computes the Watanabe-Akaike (aka widely available) information
        criterion, using the variance of individual terms in the log predictive
        density summed over the n data points.
    
        TODO: Test implementation of binary target accomodation
    
        Parameters
        ----------
        S : integer, optional
            The number of draws from the posterior to use when computing the
            required expectations.
        seed : int, optional
            The seed to use for reproducibility. If None, the default
            random seed will be used.
    
        Returns
        -------
        waic2 : float
            The Watanable-Akaike information criterion.
    
        References
        ----------
        Gelman et al, 'Bayesian Data Analysis, 3rd Edition'
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        if 'N_to_G_index_map_' not in dir(self):
            self._set_N_to_G_index_map()
    
        if ('group_first_index_' not in dir(self)) or \
           (self.group_first_index_ is None):
            if self.gb_ is not None:
                group_first_index = np.zeros(self.N_, dtype=bool)
                for _, vv in self.gb_.groups.items():
                    group_first_index[vv[0]] = True
                self.group_first_index_ = group_first_index
            else:
                self.group_first_index_ = np.ones(self.N_, dtype=bool)
    
        if not hasattr(self, 'ranef_indices_'):
            self.ranef_indices_ = None
    
        has_shared = hasattr(self, 'num_shared_preds_') and \
            (self.num_shared_preds_ > 0)
    
        sig_traj_ids = np.where(self.sig_trajs_)[0]
        num_trajs = torch.sum(self.sig_trajs_)
    
        #-----------------------------------------------------------------------
        # Get samples of trajectory assignments. We'll one-hot code these. We
        # sample the traj assignments outside the loop over the target
        # dimensions because the model assumes conditional independenc.
        #-----------------------------------------------------------------------
        group_probs = self._get_group_responsibilities()[:, self.sig_trajs_]
        if group_probs.ndim == 1:
            group_probs = group_probs.unsqueeze(1)
        
        traj_samples = torch.multinomial(
            group_probs,
            num_samples=S,
            replacement=True
           )[self.N_to_G_index_map_, :]
                
        traj_samples_one_hot = torch.zeros(
            self.N_, S, num_trajs, dtype=torch.float32
        )
        traj_samples_one_hot.scatter_(2, traj_samples.unsqueeze(-1), 1)
    
        #-----------------------------------------------------------------------
        # Loop over the target dimensions and accumulate samples in
        # 'likelihood_samples'
        #-----------------------------------------------------------------------
        likelihood_samples = torch.zeros(self.N_, self.D_, S, dtype=torch.float64)
    
        for dd in range(self.D_):
            co_x_preds = torch.zeros(self.N_, S, num_trajs, dtype=torch.float64)
    
            #-------------------------------------------------------------------
            # Sample shared fixed effects once per target dimension
            #-------------------------------------------------------------------
            shared_linpred = torch.zeros(self.N_, S, dtype=torch.float64)
            if has_shared and self.target_type_[dd] == 'gaussian':
                shared_mu = self.w_mu_shared_[:, dd].expand(S, -1)
                shared_std = torch.sqrt(self.w_var_shared_[:, dd].expand(S, -1))
                shared_w_samples = torch.normal(mean=shared_mu, std=shared_std)
    
                X_shared = self.X_[:, self.shared_indices_]
                shared_linpred = torch.matmul(X_shared, shared_w_samples.T)
    
            for ii, kk in enumerate(sig_traj_ids):
                #---------------------------------------------------------------
                # Get samples from the trajectory-specific coefficients
                #---------------------------------------------------------------
                w_samples = torch.normal(
                    mean=self.w_mu_[:, dd, kk].expand(S, -1),
                    std=torch.sqrt(self.w_var_[:, dd, kk].expand(S, -1))
                )
    
                # Ensure shared predictor coordinates are inactive in the
                # trajectory-specific Gaussian block
                if has_shared and self.target_type_[dd] == 'gaussian':
                    w_samples[:, self.shared_indices_] = 0.0
    
                #---------------------------------------------------------------
                # Get samples from the random effects if specified
                #---------------------------------------------------------------
                if self.ranef_indices_ is not None and \
                   self.target_type_[dd] == 'gaussian':
                    u_mu_tmp = \
                        self.u_mu_[:, dd, kk, self.ranef_indices_].unsqueeze(1)
                    u_Sig_tmp = \
                        self.u_Sig_[:, dd, kk, self.ranef_indices_, :]\
                        [:, :, self.ranef_indices_].unsqueeze(1)
    
                    mvn = MultivariateNormal(
                        u_mu_tmp.expand(-1, S, -1),
                        u_Sig_tmp.expand(-1, S, -1, -1)
                    )
                    ranef_samples = mvn.sample()[self.N_to_G_index_map_, :, :]
    
                    ranef_samples_holder = torch.zeros(
                        self.N_, S, self.M_, dtype=torch.float64
                    )
                    ranef_samples_holder[:, :, self.ranef_indices_] = \
                        ranef_samples
    
                    #-----------------------------------------------------------
                    # Combine the trajectory-specific fixed effect and random
                    # effect samples
                    #-----------------------------------------------------------
                    co_samples = w_samples.unsqueeze(0).repeat(self.N_, 1, 1) + \
                        ranef_samples_holder
                else:
                    co_samples = w_samples.unsqueeze(0).repeat(self.N_, 1, 1)
    
                assert co_samples.shape == (self.N_, S, self.M_)
    
                #---------------------------------------------------------------
                # Populate the trajectory-specific + random-effect contribution
                #---------------------------------------------------------------
                traj_ranef_linpred = torch.einsum(
                    'nsm,nm->ns', co_samples, self.X_
                )
    
                # Add shared contribution for Gaussian targets
                if self.target_type_[dd] == 'gaussian':
                    co_x_preds[:, :, ii] = traj_ranef_linpred + shared_linpred
                else:
                    co_x_preds[:, :, ii] = traj_ranef_linpred
    
            #-------------------------------------------------------------------
            # Mask the samples of co_x_preds based on the randomly chosen
            # trajectory to get the actual predictions.
            #-------------------------------------------------------------------
            pred_samples = (co_x_preds * traj_samples_one_hot).sum(dim=2)  # NxS
    
            #-------------------------------------------------------------------
            # Compute likelihood samples
            #-------------------------------------------------------------------
            if self.target_type_[dd] == 'gaussian':
                lambda_b_ = self.lambda_b_[dd, sig_traj_ids].unsqueeze(0)
                lambda_a_ = self.lambda_a_[dd, sig_traj_ids].unsqueeze(0)
    
                samples_tmp = (
                    torch.distributions.Gamma(lambda_a_, lambda_b_).sample((S,))
                ).squeeze(1)
    
                prec_samples = (
                    samples_tmp.unsqueeze(0) * traj_samples_one_hot
                ).sum(dim=2)
    
                likelihood_samples[:, dd, :] = \
                    ((prec_samples / (2 * torch.pi)) ** 0.5) * \
                    torch.exp(
                        -0.5 * prec_samples *
                        (self.Y_[:, dd].unsqueeze(-1) - pred_samples) ** 2
                    )
    
            elif self.target_type_[dd] == 'binary':
                likelihood_samples[:, dd, :] = \
                    (torch.exp(pred_samples) ** self.Y_[:, dd].unsqueeze(-1)) / \
                    (1 + torch.exp(pred_samples))
            else:
                raise AttributeError('Unknown target type')
    
        #-----------------------------------------------------------------------
        # Tally. Clip the likelihood_samples to avoid infs
        #-----------------------------------------------------------------------
        likelihood_samples_clipped = torch.clamp(likelihood_samples, min=1e-45)
    
        lppd = \
            torch.sum(torch.log(torch.nanmean(likelihood_samples_clipped, 2)))
        pwaic = \
            np.sum(np.nanvar(torch.log(likelihood_samples_clipped).numpy(), 2))
        waic2 = -2 * (lppd - pwaic)
    
        return waic2


        
    def compute_waic2_orig(self, S=100, seed=None):
        """Computes the Watanabe-Akaike (aka widely available) information
        criterion, using the variance of individual terms in the log predictive
        density summed over the n data points.

        TODO: Test implementation of binary target accomodation

        Parameters
        ----------
        S : integer, optional
            The number of draws from the posterior to use when computing the
            required expectations.
        seed : int, optional
            The seed to use for reproducibility. If None, the default
            random seed will be used.

        Returns
        -------
        waic2 : float
            The Watanable-Akaike information criterion.

        References
        ----------
        Gelman et al, 'Bayesian Data Analysis, 3rd Edition'
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        if 'N_to_G_index_map_' not in dir(self):
            self._set_N_to_G_index_map()            
        
        num_trajs = torch.sum(self.sig_trajs_)
    
        #-----------------------------------------------------------------------
        # Get samples of trajectory assignments. We'll one-hot code these. We
        # sample the traj assignments outside the loop over the target
        # dimensions because the model assumes conditional independenc.
        #-----------------------------------------------------------------------
        traj_samples = torch.multinomial(\
                        self._get_group_responsibilities()[:, self.sig_trajs_],
                    num_samples=S, replacement=True)[self.N_to_G_index_map_, :]
            
        traj_samples_one_hot = torch.zeros(self.N_, S, num_trajs,
                                           dtype=torch.float32)
        traj_samples_one_hot.scatter_(2, traj_samples.unsqueeze(-1), 1)
    
        #-----------------------------------------------------------------------
        # Loop over the target dimensions and accumulate samples in
        # 'likelihood_samples'
        #-----------------------------------------------------------------------
        likelihood_samples = torch.zeros(self.N_, self.D_, S)
        for dd in range(self.D_):
            co_x_preds = torch.zeros(self.N_, S, num_trajs)
            for ii, kk in enumerate(np.where(self.sig_trajs_)[0]):
                #---------------------------------------------------------------
                # Get samples from the coefficients
                #--------------------------------------------------------------
                mus = torch.normal(mean=self.w_mu_[:, dd, kk].expand(S, -1),
                    std=torch.sqrt(self.w_var_[:, dd, kk].expand(S, -1)))
            
                w_samples = \
                    torch.normal(mean=self.w_mu_[:, dd, kk].expand(S, -1),
                    std=torch.sqrt(self.w_var_[:, dd, kk].expand(S, -1)))
            
                #---------------------------------------------------------------
                # Get samples from the random effects if specified
                #---------------------------------------------------------------
                if self.ranef_indices_ is not None and \
                   self.target_type_[dd] == 'gaussian':
                    u_mu_tmp = \
                        self.u_mu_[:, dd, kk, self.ranef_indices_].unsqueeze(1)
                    u_Sig_tmp = self.u_Sig_[:, dd, kk, self.ranef_indices_, :]\
                        [:, :, self.ranef_indices_].unsqueeze(1)

                    mvn = MultivariateNormal(u_mu_tmp.expand(-1, S, -1),
                                             u_Sig_tmp.expand(-1, S, -1, -1))
                    ranef_samples = mvn.sample()[self.N_to_G_index_map_, :, :]
                    ranef_samples_holder = \
                        torch.zeros(self.N_, S, self.M_, dtype=torch.float64)
                    ranef_samples_holder[:, :, self.ranef_indices_] = \
                        ranef_samples
            
                    #-----------------------------------------------------------
                    # Combine the fixed effect and random effect samples
                    #-----------------------------------------------------------
                    co_samples = w_samples + ranef_samples_holder
                else:
                    co_samples = w_samples.unsqueeze(0).repeat(self.N_, 1, 1)

                assert co_samples.shape == (self.N_, S, self.M_)
            
                #---------------------------------------------------------------
                # Now populate the co_x_preds tensor
                #---------------------------------------------------------------
                co_x_preds[:, :, ii] = \
                    torch.einsum('nsm,nm->ns', co_samples, self.X_)        
            
            #-------------------------------------------------------------------
            # Now mask the samples of co_x_preds based on the randomly chosen
            # trajectory to get the actual predictions. Note that at this point,
            # sanity-checking shows that the diffence between these predictions
            # and the actual observed values is indeed normally distributed
            # around 0.
            #-------------------------------------------------------------------
            pred_samples = (co_x_preds * traj_samples_one_hot).sum(dim=2) # NxS
            
            #-------------------------------------------------------------------
            # Get samples from the gamma distribution over the precisions
            #-------------------------------------------------------------------
            lambda_b_ = \
                self.lambda_b_[dd, np.where(self.sig_trajs_)[0]].unsqueeze(0)
            lambda_a_ = \
                self.lambda_a_[dd, np.where(self.sig_trajs_)[0]].unsqueeze(0)
            samples_tmp = \
                (torch.distributions.Gamma(lambda_a_, lambda_b_).sample((S,))).\
                squeeze(1)
            
            prec_samples = \
                (samples_tmp.unsqueeze(0) * traj_samples_one_hot).sum(dim=2) # 
            
            #-------------------------------------------------------------------
            # Compute likelihood samples
            #-------------------------------------------------------------------
            if self.target_type_[dd] == 'gaussian':
                likelihood_samples[:, dd, :] = \
                ((prec_samples/(2*torch.pi))**0.5)*\
                torch.exp(-0.5*prec_samples*(self.Y_[:, dd].unsqueeze(-1) - \
                                             pred_samples)**2)
            elif self.target_type_[dd] == 'binary':
                likelihood_samples[:, dd, :] = \
                    (torch.exp(pred_samples)**self.Y_[:, dd].unsqueeze(-1))/\
                    (1+torch.exp(pred_samples))
            else:
                raise AttributeError('Unknown target type')
        
        #-----------------------------------------------------------------------
        # Tally. Clip the likelihodd_samples to avoid infs
        #-----------------------------------------------------------------------
        likelihood_samples_clipped = torch.clamp(likelihood_samples, min=1e-45)
        
        lppd = \
            torch.sum(torch.log(torch.nanmean(likelihood_samples_clipped, 2)))
        pwaic = \
            np.sum(np.nanvar(torch.log(likelihood_samples_clipped).numpy(), 2))
        waic2 = -2*(lppd-pwaic)

        return waic2        

    def init_traj_params(self, traj_probs=None):
        """Initializes trajectory parameters.

        Parameters
        ----------
        traj_probs : array, shape ( K ), optional
            A priori probabilitiey of each of the K trajectories. Each element 
            must be >=0 and <= 1, and all elements must sum to one. Use of this
            vector assumes that w_mu_, w_var_, lambda_a_, lambda_b_, v_a_, and
            v_b_ have already been set (in the calling routine). These values
            are assumed to come from a prior, which in turn was informed by some
            previous model fit. The current function attempts to initialize 
            w_mu_, w_var_, lambda_a_, and lambda_b_ with reasonable values. 
            However, if these have already been set (in the calling routine), 
            we want to use those values instead of the ones produced by this
            function. If 'traj_probs' is 0 for any element, this function will
            graft the values determined by the method implemented here onto
            w_mu_, etc.
        """
        if self.w_var_ is None:
            self.w_var_ = torch.zeros([self.M_, self.D_, self.K_],
                                      dtype=torch.float64)
            for k in range(self.K_):
                self.w_var_[:, :, k] = self.w_var0_.clone().detach()

        if torch.isnan(torch.sum(self.w_var_)):
            for kk in range(self.K_):
                ids = torch.isnan(self.w_var_[:, :, kk])
                if torch.sum(ids) > 0:
                    self.w_var_[:, :, kk][ids] = \
                        torch.tensor(self.w_var0_[ids])

        w_mu_tmp = torch.from_numpy(sample_cos(self.w_mu0_, self.w_var0_,
                                               num_samples=self.K_)).double()

        # If overrides have been specified, initialize with those
        if hasattr(self, 'w_mu0_override_') and \
           self.w_mu0_override_ is not None:
            override_mask = ~torch.isnan(self.w_mu0_override_)
            for mm in np.where(override_mask.numpy())[0]:
                for dd in np.where(override_mask.numpy())[1]:
                    for kk in np.where(override_mask.numpy())[2]:
                        mu = self.w_mu0_override_[mm, dd, kk]
                        var = self.w_var0_override_[mm, dd, kk]
                        w_mu_tmp[mm, dd, kk] = \
                            mu + np.sqrt(var)*np.random.randn()
        
        if self.w_mu_ is not None:
            if torch.isnan(torch.sum(self.w_mu_)):
                ids = torch.isnan(self.w_mu_)
                self.w_mu_[ids] = w_mu_tmp[ids]

        if self.w_mu_ is None:
            self.w_mu_ = w_mu_tmp
        else:
            # A missing trajectory-probability vector does not request any
            # component reinitialization. In particular, `np.asarray(None)==0`
            # is a scalar numpy.bool_ and cannot be used as a tensor mask.
            if traj_probs is not None:
                zero_prob = np.asarray(traj_probs, dtype=float).reshape(-1) == 0.0
                if zero_prob.size != self.K_:
                    raise ValueError('traj_probs must have length K')
                if np.any(zero_prob):
                    chosen = self.w_mu_[:, :, zero_prob].clone()
                    proposed = w_mu_tmp[:, :, zero_prob].to(chosen.dtype)
                    may_replace = torch.ones_like(chosen, dtype=torch.bool)
                    frozen_targets = getattr(self, 'frozen_target_mask_', None)
                    if frozen_targets is not None:
                        may_replace[:, np.asarray(frozen_targets, dtype=bool), :] = False
                    # Individual fixed coefficients are protected even when
                    # the target itself is otherwise allowed to update.
                    if getattr(self, 'fixed_ids_', None) is not None:
                        may_replace &= ~self.fixed_ids_[:, :, zero_prob]
                    chosen[may_replace] = proposed[may_replace]
                    self.w_mu_[:, :, zero_prob] = chosen
            # A frozen coefficient must remain frozen regardless of whether
            # its component initially has any responsibility.
            if self.w_mu_fixed_ is not None:
                fixed_values = torch.as_tensor(
                    self.w_mu_fixed_, dtype=self.w_mu_.dtype)
                self.w_mu_[self.fixed_ids_] = fixed_values[self.fixed_ids_]
                self.w_var_[self.fixed_ids_] = self.w_var_fixed_[self.fixed_ids_]
            
        if self.lambda_a_ is None and self.lambda_b_ is None:
            if self.gb_ is not None:
                scale_factor = self.gb_.ngroups
            else:
                scale_factor = self.N_
            self.lambda_a_ = \
                (scale_factor*torch.ones([self.D_, self.K_])).double()
            self.lambda_b_ = \
                (scale_factor*torch.ones([self.D_, self.K_])).double()
            for d in range(self.D_):
                if self.target_type_[d] == 'gaussian':
                    scale = 1./self.lambda_b0_[d]
                    shape = self.lambda_a0_[d]                                
                    self.lambda_a_[d, :] = self.lambda_a_[d, :]*(\
                        torch.distributions.Gamma(shape, scale).\
                            sample((self.K_,)))

        if torch.isnan(torch.sum(self.lambda_a_)):
            for dd in range(self.D_):
                for kk in range(self.K_):
                    if torch.isnan(self.lambda_a_[dd, kk]):
                        self.lambda_b_[dd, kk] = 1
                        scale = 1./self.lambda_b0_[dd]
                        shape = self.lambda_a0_[dd]                     
                        self.lambda_a_[dd, kk] = \
                            torch.distributions.Gamma(shape, scale).sample()

        #-----------------------------------------------------------------------
        # Initialize xi if needed
        #-----------------------------------------------------------------------            
        if self.num_binary_targets_ > 0:
            self.xi_ = \
                torch.ones([self.N_, self.num_binary_targets_, self.K_]).\
                double()
        else:
            self.xi_ = None 
    
        d_bin = -1
        for d in range(self.D_):
            if self.target_type_[d] == 'binary':
                d_bin += 1

                for k in np.where(self.sig_trajs_)[0]:
                    non_nan_ids = ~torch.isnan(self.Y_[:, d])
                    self.w_covmat_[:, :, d, k] = \
                        torch.diag(self.w_var_[:, d, k]).double()

                    self.xi_[non_nan_ids, d_bin, k] = \
                        torch.sqrt(torch.sum((self.X_[non_nan_ids, :]*\
                            torch.mm(self.w_covmat_[:, :, d, k],
                                     self.X_[non_nan_ids, :].T).T), 1) + \
                                   torch.mv(self.X_[non_nan_ids, :],
                                            self.w_mu_[:, d, k])**2)
                    
        if not hasattr(self, 'has_shared_predictors_'):
            self.has_shared_predictors_ = False
            self.shared_predictor_names_ = []
            self.shared_indices_ = np.array([], dtype=int)
            self.traj_indices_ = np.arange(self.M_, dtype=int)
            self.num_shared_preds_ = 0
            self.num_traj_preds_ = self.M_

        self._init_shared_continuous_params()


    def init_R_mat(self, traj_probs=None, traj_probs_weight=None):
        """
        Initializes 'R_', using the stick-breaking construction.
    
        Parameters
        ----------
        traj_probs : torch.Tensor, shape ( K ), optional
            A priori probabilitiey of each of the K trajectories. Each element 
            must be >=0 and <= 1, and all elements must sum to one.
    
        traj_probs_weight : float, optional
            Value between 0 and 1 inclusive that controls how traj_probs are 
            combined with randomly generated trajectory probabilities using 
            stick-breaking: 
            traj_probs_weight*traj_probs + (1-traj_probs_weight)*random_probs.
        """
        # Draw a weight vector from the stick-breaking process
        tmp = torch.distributions.Beta(1, self.alpha_).sample((self.K_,))
        one_tmp = 1. - tmp
        vec = torch.Tensor([torch.prod(one_tmp[0:k])*\
                            tmp[k] for k in range(self.K_)]).double()
    
        if (traj_probs is None and traj_probs_weight is not None) or \
           (traj_probs_weight is None and traj_probs is not None):
            warnings.warn('Both traj_probs and traj_probs_weight \
            should be None or non-None')

        if traj_probs is not None and traj_probs_weight is not None:
            assert traj_probs_weight >= 0 and traj_probs_weight <= 1, \
                "Invalid traj_probs_weight"
            assert torch.isclose(torch.sum(torch.from_numpy(traj_probs)),
                                 torch.tensor(1.).double()), \
                "Invalid traj_probs"
            init_traj_probs = \
                traj_probs_weight*torch.from_numpy(traj_probs) + \
                (1-traj_probs_weight)*vec
        else:
            init_traj_probs = vec

        if torch.sum(init_traj_probs) < 0.95:
            warnings.warn("Initial trajectory probabilities sum to {}. \
            Alpha may be too high.".format(torch.sum(init_traj_probs)))

        self.R_ = torch.ones([self.N_, self.K_]).double()
        self.R_[:] = init_traj_probs
        self.sig_trajs_ = torch.max(self.R_, 0)[0] > self.prob_thresh_

    def augment_df_with_traj_info(self, df, gb_col=None, test_data=False,
                                  inference_mode='strict'):
        """Compute the probability that each data instance belongs to each of
        the 'k' clusters. Note that 'X' and 'Y' can be "new" data; that is,
        data that was not necessarily used to train the model.

        TODO: Test implementation of binary target accomodation

        Parameters
        ----------
        df : pandas DataFrame
            Input data frame to augment with trajectory info

        gb_col : str, optional
            df column to groupby. Should correspond to subject identifier.

        test_data : bool, optional
            Historical compatibility flag. Structured external inference does
            not zero random effects.

        inference_mode : {'strict', 'adapt_prevalence'}, optional
            Structured new-cohort inference mode. Strict inference freezes all
            trained global quantities. Prevalence adaptation additionally
            estimates test-cohort stick weights while keeping trajectory
            coefficients, residual precisions, and D fixed.

        Returns
        -------
        df_aug : pandas DataFrame
            Corresponds to input data frame, but with extra columns: 'traj'
            indicates the most probable trajectory assignment, and 
            'traj_<num>', <num> indicates each of the trajectories and the 
            column values are the probabilities of assignment. 
        """        
        if getattr(self, 'ranef_factorization_', 'mean_field') == 'structured' and            df is not None:
            R = self.infer_new_data(
                df, gb_col=gb_col, mode=inference_mode,
                return_random_effects=False)['R'].detach().cpu().numpy()
        else:
            R = self.get_R_matrix(df=df, gb_col=gb_col,
                                  test_data=test_data).numpy()
        N = df.shape[0]
        # Now augment the dataframe with trajectory info
        traj = []
        for i in range(N):
            traj.append(np.where(np.max(R[i, :]) == R[i, :])[0][0])
        df['traj'] = traj

        for s in np.where(self.sig_trajs_)[0]:
            df['traj_{}'.format(s)] = R[:, s]

        return df
        
            
    def compute_lower_bound(self):
        """Compute the variational lower bound

        NOTE: Currently not implemented.

        Returns
        -------
        lower_bound : float
            The variational lower bound
        """
        pass

    def get_traj_probs(self):
        """Computes the probability of each trajectory based on the marginal
        of the assignment matrix, where the marginalization is computed over
        individuals, not data points (individuals will in general have more
        or less data points than others). This function assumes that 'fit'
        has already been called.
    
        Returns
        -------
        traj_probs : array, shape ( K )
            Each element is the probability of the corresponding trajectory.
        """
        if ('group_first_index_' not in dir(self)) or (self.group_first_index_ is None):
            if self.gb_ is not None:
                group_first_index = np.zeros(self.N_, dtype=bool)
                for _, vv in self.gb_.groups.items():
                    group_first_index[vv[0]] = True
                self.group_first_index_ = group_first_index
            else:
                self.group_first_index_ = np.ones(self.N_, dtype=bool)
    
        group_R = self._get_group_responsibilities()
        if torch.is_tensor(group_R):
            R_np = group_R.detach().cpu().numpy()
        else:
            R_np = np.asarray(group_R)

        traj_probs = np.sum(R_np, 0) / np.sum(R_np)
    
        return traj_probs
    
    def get_traj_probs_orig(self):
        """Computes the probability of each trajectory based on the marginal 
        of the assignment matrix, where the marginalization is computed over 
        individuals, not data points (individuals will in general have more
        or less data points than others). This function assumes that 'fit'
        has already been called.

        Returns
        -------
        traj_probs : array, shape ( K )
            Each element is the probability of the corresponding trajectory.
        """
        if torch.is_tensor(self.R_):
            traj_probs = \
                np.sum(self.R_.numpy()\
                       [self.group_first_index_.astype(bool), :], 0)/\
                np.sum(self.R_.numpy()\
                       [self.group_first_index_.astype(bool), :])
        else:            
            traj_probs = \
                np.sum(self.R_[self.group_first_index_.astype(bool), :], 0)/\
                np.sum(self.R_[self.group_first_index_.astype(bool), :])

        return traj_probs
    
    def to_df(self):
        """Adds to the current data frame columns containing trajectory 
        assignments and probabilities.

        Returns
        -------
        df : Pandas dataframe
            Column 'traj' contains integer values indicating which trajectory
            the data instance belongs to. If the current data frame already has 
            a 'traj' column, the new columns will be called 'traj_'. 'traj_*' 
            contain actual probabilities that the data instance belongs to a 
            particular trajectory.
        """
        traj = []
        for i in range(0, self.R_.shape[0]):
            if torch.is_tensor(self.R_):
                traj.append(where(max(self.R_.numpy()[i, :]) == \
                                  self.R_.numpy()[i, :])[0][0])
            else:
                traj.append(where(max(self.R_[i, :]) == self.R_[i, :])[0][0])

        # Older models might not have self.df_ defined at this point. If not,
        # create it
        try:
            self.df_['traj'] = traj
        except AttributeError as error:
            self.df_ = pd.DataFrame()
            self.df_['traj'] = traj
            for ii, nn in enumerate(self.predictor_names_):
                if torch.is_tensor(self.X_):
                    self.df_[nn] = self.X_.numpy()[:, ii]
                else:
                    self.df_[nn] = self.X_[:, ii]
            for ii, nn in enumerate(self.target_names_):
                if torch.is_tensor(self.Y_):
                    self.df_[nn] = self.Y_.numpy()[:, ii]
                else:
                    self.df_[nn] = self.Y_[:, ii]
                    
        for s in np.where(self.sig_trajs_)[0]:
            if torch.is_tensor(self.R_):
                self.df_['traj_{}'.format(s)] = self.R_.numpy()[:, s]
            else:
                self.df_['traj_{}'.format(s)] = self.R_[:, s]
                
        return self.df_  


    def plot(self, x_axis, y_axis, x_label=None, y_label=None, which_trajs=None,
             show=True, min_traj_prob=0, max_traj_prob=1, traj_map=None,
             hide_traj_details=False, hide_scatter=False, traj_markers=None,
             traj_colors=None, fill_alpha=0.3, set_vals=None):
        """Generates a 2D plot of trajectory results. The original data will be
        shown as a scatter plot, color-coded according to trajectory membership.
        Trajectories will be plotted with line plots indicating the expected
        target value given predictor values. The user has control over what
        variables will appear on the x- and y-axes. This plotting function
        expects that predictors raised to a power use the ^ character. E.g.
        predictors might be: 'age' and 'age^2'. In this case, if the user
        wants to plot 'age' on the x-axis, he/she need only specify 'age' (the
        plotting routine will take care of the higher order terms). Predictor
        variables not specified to be on the x-axis will be set to their mean
        values for plotting.
        """
        if set_vals is None:
            set_vals = {}
    
        has_shared = hasattr(self, 'num_shared_preds_') and \
            (self.num_shared_preds_ > 0)
    
        # Compute the probability vector for each trajectory
        traj_probs = self.get_traj_probs()
    
        df_traj = self.to_df()
    
        num_dom_locs = 100
        x_dom = np.linspace(np.min(df_traj[x_axis].values),
                            np.max(df_traj[x_axis].values),
                            num_dom_locs)
    
        target_index = np.where(np.array(self.target_names_) == y_axis)[0][0]
    
        X_tmp = np.ones([num_dom_locs, self.M_])
        for (inc, pp) in enumerate(self.predictor_names_):
            tmp_pow = pp.split('^')
            tmp_int = pp.split('*')
    
            if pp in set_vals:
                X_tmp[:, inc] = set_vals[pp]
                continue
    
            if pp.lower() in ['intercept']:
                X_tmp[:, inc] = 1.0
                continue
    
            if len(tmp_pow) > 1:
                base_pred = tmp_pow[0]
                power = int(tmp_pow[-1])
    
                if x_axis == base_pred:
                    X_tmp[:, inc] = x_dom ** power
                elif base_pred in set_vals:
                    X_tmp[:, inc] = set_vals[base_pred] ** power
                else:
                    X_tmp[:, inc] = np.mean(self.df_[base_pred].values) ** power
    
            elif len(tmp_int) > 1:
                vals = []
                for pred_part in tmp_int:
                    if pred_part == x_axis:
                        vals.append(x_dom)
                    elif pred_part in set_vals:
                        vals.append(np.ones(num_dom_locs) * set_vals[pred_part])
                    elif pred_part.lower() in ['intercept']:
                        vals.append(np.ones(num_dom_locs))
                    else:
                        vals.append(np.ones(num_dom_locs) *
                                    np.mean(self.df_[pred_part].values))
    
                prod = np.ones(num_dom_locs)
                for vv in vals:
                    prod = prod * vv
                X_tmp[:, inc] = prod
    
            elif pp == x_axis:
                X_tmp[:, inc] = x_dom
    
            else:
                X_tmp[:, inc] = np.mean(self.df_[pp].values)
    
        X_tmp_torch = torch.from_numpy(X_tmp).double()
    
        fig, ax = plt.subplots(figsize=(6, 6))
    
        # Scatter plot of observed data
        if not hide_scatter:
            traj = df_traj['traj'].values
            plot_ids = self.get_reportable_trajectory_ids()
            for ii, kk in enumerate(plot_ids):
                if traj_probs[kk] < min_traj_prob or \
                   traj_probs[kk] > max_traj_prob:
                    continue
                if which_trajs is not None and kk not in which_trajs:
                    continue
                if traj_map is not None and kk not in traj_map.keys():
                    continue
    
                ids = traj == kk
    
                color = None
                if traj_colors is not None:
                    color = traj_colors[ii]
    
                ax.scatter(df_traj.loc[ids, x_axis].values,
                           df_traj.loc[ids, y_axis].values,
                           alpha=0.1, color=color, edgecolor='k')
    
        # Plot expected trajectory means
        inc = 0
        for kk in np.where(self.sig_trajs_)[0]:
            if traj_probs[kk] < min_traj_prob or traj_probs[kk] > max_traj_prob:
                continue
            if which_trajs is not None and kk not in which_trajs:
                continue
            if traj_map is not None and kk not in traj_map.keys():
                continue
    
            # ---------------------------------------------------------------
            # Mean trajectory prediction
            # ---------------------------------------------------------------
            if self.target_type_[target_index] == 'gaussian':
                mu = self._get_gaussian_mean(
                    X_tmp_torch,
                    target_index,
                    traj_ids=[kk],
                    test_data=True
                ).squeeze(1)
    
            else:
                mu = torch.sum(
                    X_tmp_torch * self.w_mu_[:, target_index, kk].unsqueeze(0),
                    dim=1
                )
    
            mu = mu.detach().cpu().numpy()
    
            # ---------------------------------------------------------------
            # Plot scale and uncertainty
            # ---------------------------------------------------------------
            if self.target_type_[target_index] == 'gaussian':
                y_plot = mu
                sig = np.sqrt(
                    self.lambda_b_[target_index, kk].item() /
                    self.lambda_a_[target_index, kk].item()
                )
                lower = y_plot - 2 * sig
                upper = y_plot + 2 * sig
    
            elif self.target_type_[target_index] == 'binary':
                y_plot = 1.0 / (1.0 + np.exp(-mu))
                lower = None
                upper = None
    
            else:
                y_plot = mu
                lower = None
                upper = None
    
            # ---------------------------------------------------------------
            # Legend label
            # ---------------------------------------------------------------
            display_traj = kk
            if traj_map is not None:
                display_traj = traj_map[kk]
    
            if hide_traj_details:
                label = f"Traj {display_traj}"
            else:
                n_k = int(np.sum(df_traj['traj'].values == kk))
                pct_k = 100 * traj_probs[kk]
                label = f"Traj {display_traj} (N={n_k}, {pct_k:.1f}%)"
    
            color = None
            marker = None
            if traj_colors is not None:
                color = traj_colors[inc]
            if traj_markers is not None:
                marker = traj_markers[inc]
    
            ax.plot(x_dom, y_plot, label=label, color=color, marker=marker,
                    linewidth=3)
    
            if self.target_type_[target_index] == 'gaussian':
                ax.fill_between(x_dom, lower, upper, alpha=fill_alpha,
                                color=color)
    
            inc += 1
    
        if x_label is None:
            x_label = x_axis
        if y_label is None:
            y_label = y_axis
    
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
    
        if self.target_type_[target_index] == 'binary':
            ax.set_ylim(-0.05, 1.05)
    
        ax.legend()
    
        if show:
            plt.show()
        else:
            return ax
    
    
    def plot_orig(self, x_axis, y_axis, x_label=None, y_label=None, which_trajs=None,
             show=True, min_traj_prob=0, max_traj_prob=1, traj_map=None,
             hide_traj_details=False, hide_scatter=False, traj_markers=None,
             traj_colors=None, fill_alpha=0.3):
        """Generates a 2D plot of trajectory results. The original data will be
        shown as a scatter plot, color-coded according to trajectory membership.
        Trajectories will be plotted with line plots indicating the expected 
        target value given predictor values. The user has control over what
        variables will appear on the x- and y-axes. This plotting function
        expects that predictors raised to a power use the ^ character. E.g.
        predictors might be: 'age' and 'age^2'. In this case, if the user
        wants to plot 'age' on the x-axis, he/she need only specify 'age' (the
        plotting routine will take care of the higher order terms). Predictor
        variables not specified to be on the x-axis will be set to their mean
        values for plotting.     
        
        TODO: Update to accomodate binary target variables as necessary

        Parameters
        ----------
        x_axis : str
            Predictor name corresponding to x-axis.

        y_axis : str
            Target variable name corresponding to y-axis.

        x_label : str, optional
            Label to display on x-axis. If none given, the variable name 
            specified with x_axis will be used

        y_label : str, optional
            Label to display on y-axis. If none given, the variable name 
            specified with y_axis will be used

        which_trajs : int or array, optional
            If specified, only these trajectories will be plotted. If not 
            specified, all trajectories will be plotted.

        show : bool, optional
            By default, invocation of this function will show the plot. If set
            to false, the handle to the axes will be returned, but the plot will
            not be displayed

        min_traj_prob : float, optional
            The probability of a given trajectory must be at least this value in
            order to be rendered. Value should be between 0 and 1 inclusive.

        max_traj_prob : float, optional
            The probability of a given trajectory can not be larger than this 
            value in order to be rendered. Value should be between 0 and 1 
            inclusive.

        traj_map : dict, optional
            Int-to-int mapping of trajectories, where keys are the original 
            (default) trajectory numbers, and the values are the new trajectory
            numbers. This for display purposes only. Supercedes which_trajs.

        hide_traj_details : bool, optional
            If true, trajectory details (N and percentage of sample) will not 
            appear in the legend.

        hide_scatter : bool, optional
            If true, data scatter plot will not render

        traj_markers : list of strings, optional
            List of markers to use for each trajectory's line plot. Length of
            list should match number of trajectories to plot.

        traj_colors : list of strings, optional
            List of colors to use for each trajectory's line plot. Length of
            list should match number of trajectories to plot.

        fill_alpha : float, optional
            Value between 0 and 1 that controls opacity of each trajectorys 
            fill region (which indicates +/- 2 residual standard deviations 
            about the mean)
        """
        # Compute the probability vector for each trajectory
        traj_probs = self.get_traj_probs()
        
        df_traj = self.to_df()
            
        num_dom_locs = 100
        x_dom = np.linspace(np.min(df_traj[x_axis].values),
                            np.max(df_traj[x_axis].values),
                            num_dom_locs)
    
        target_index = np.where(np.array(self.target_names_) == y_axis)[0][0]
    
        X_tmp = np.ones([num_dom_locs, self.M_])
        for (inc, pp) in enumerate(self.predictor_names_):
            tmp_pow = pp.split('^')
            tmp_int = pp.split('*')
            
            if len(tmp_pow) > 1:
                if x_axis in tmp_pow:                
                    X_tmp[:, inc] = x_dom**(int(tmp_pow[-1]))
                else:                
                    X_tmp[:, inc] = np.mean(df_traj[tmp_pow[0]].values)**\
                        (int(tmp_pow[-1]))
            elif len(tmp_int) > 1:
                if x_axis in tmp_int:                
                    X_tmp[:, inc] = \
                        x_dom**np.mean(df_traj[tmp_int[np.where(\
                            np.array(tmp_int) != x_axis)[0][0]]].values)
                else:
                    X_tmp[:, inc] = np.mean(df_traj[tmp_int[0]])*\
                        np.mean(df_traj[tmp_int[1]])                    
            elif pp == x_axis:
                X_tmp[:, inc] = x_dom
            else:
                X_tmp[:, inc] = np.nanmean(df_traj[tmp_pow[0]].values)

        # Create a trajeectory mapping for internal uses. By default, this is
        # the trivial mapping whereby every trajectory maps to itself. Using
        # this trajectory mapping consistently will facilitate the use case
        # when a user specifies a specific mapping. Note that traj_map_ is only
        # for plotting color selection and legend numbering
        traj_map_ = {}
        for ii in range(self.K_):
            traj_map_[ii] = ii
                
        if traj_map is not None:
            traj_ids = np.array(list(traj_map.keys()))
            traj_map_ = traj_map
        elif which_trajs is not None:
            if type(which_trajs) == int:
                traj_ids = np.array([which_trajs])
            else:
                traj_ids = which_trajs
        else:
            traj_ids = np.where(self.sig_trajs_)[0]
    
        cmap = plt.cm.get_cmap('tab20')
            
        # The following just maps trajectories to sequential integers starting
        # at 0. Otherwise, trajectory numbers greater than 19 will all be given
        # the same color. With the chosen colormap, we still only have access
        # to 20 unique colors, but this should suffice in most cases.
        # If a traj_map is specified, there will be a one-to-one mapping between
        # the mapped values and colors        
        traj_id_to_cmap_index = {}
        if traj_map is not None:
            for vv in traj_map.values():
                traj_id_to_cmap_index[vv] = vv
        else:
            for (ii, tt) in enumerate(np.where(self.sig_trajs_)[0]):
                traj_id_to_cmap_index[tt] = ii
            
        fig, ax = plt.subplots(figsize=(6, 6))
        if not hide_scatter:
            ax.scatter(df_traj[x_axis].values,
                       df_traj[y_axis].values,
                       edgecolor='k', color='None', alpha=0.1)

        if torch.is_tensor(self.lambda_a_):
            lambda_a = self.lambda_a_.numpy()
            lambda_b = self.lambda_b_.numpy()
        else:
            lambda_a = self.lambda_a_
            lambda_b = self.lambda_b_
            
        for (traj_inc, tt) in enumerate(traj_ids):
            if traj_probs[tt] >= min_traj_prob and \
               traj_probs[tt] <= max_traj_prob:
                
                ids_tmp = df_traj.traj.values == tt
                if not hide_scatter:
                    if traj_colors is not None:
                        color = traj_colors[traj_inc]
                    else:
                        color = cmap(traj_id_to_cmap_index[traj_map_[tt]])
                    ax.scatter(df_traj[ids_tmp][x_axis].values,
                               df_traj[ids_tmp][y_axis].values,
                               edgecolor='k',
                               color=color,
                               alpha=0.5)

                if self.gb_ is None:
                    n_traj = np.sum(df_traj.traj.values == tt)
                    perc_traj = 100*n_traj/df_traj.shape[0]
                else:
                    groupby_col = \
                        self.gb_.keys if isinstance(self.gb_.keys, str) \
                        else self.gb_.keys().name
                    n_traj = df_traj[df_traj.traj.values == tt].\
                        groupby(groupby_col).ngroups
                    gb_ngroups = (self.gb_.obj).groupby(groupby_col).ngroups
                    perc_traj = 100*n_traj/gb_ngroups

                co = self.w_mu_[:, target_index, tt]
                if self.target_type_[target_index] == 'gaussian':
                    std = np.sqrt(lambda_b[target_index][tt]/\
                                  lambda_a[target_index][tt])
                    y_tmp = np.dot(co, X_tmp.T)

                    if traj_colors is not None:
                        color = traj_colors[traj_inc]
                    else:
                        color = cmap(traj_id_to_cmap_index[traj_map_[tt]])
                    
                    ax.fill_between(x_dom, y_tmp-2*std, y_tmp+2*std,
                            color=color, alpha=fill_alpha)
                else:
                    # Target assumed binary
                    y_tmp = np.exp(np.dot(co, X_tmp.T))/\
                        (1 + np.exp(np.dot(co, X_tmp.T)))

                if hide_traj_details:
                    label = 'Traj {}'.format(traj_map_[tt])
                else:
                    label = 'Traj {} (N={}, {:.1f}%)'.\
                        format(traj_map_[tt], n_traj, perc_traj)

                marker = None
                if traj_markers is not None:
                    marker = traj_markers[traj_inc]

                if traj_colors is not None:
                    color = traj_colors[traj_inc]
                else:
                    color = cmap(traj_id_to_cmap_index[traj_map_[tt]])
                ax.plot(x_dom, y_tmp,
                        color=color,
                        linewidth=3,
                        label=label, marker=marker, ms=8, markevery=5)

        
        ax.set_xlabel(x_axis if x_label is None else x_label, fontsize=16)
        ax.set_ylabel(y_axis if y_label is None else y_label, fontsize=16)    
        plt.tight_layout()
        ax.legend(loc='upper right', framealpha=1)

        if show:
            plt.show()

        return ax    
