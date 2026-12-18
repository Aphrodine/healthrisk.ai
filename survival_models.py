"""
Survival analysis / time-to-event module (Section A3.3).

Uses `lifelines` CoxPHFitter as the primary implementation (matches the
project's Cox Proportional Hazards spec exactly — h(t|X) = h0(t)*exp(b'X)).
A scikit-survival RandomSurvivalForest baseline is included as the
"DeepSurv-style" non-linear extension (relaxes the proportional-hazards
linearity assumption), documented as the CPU-friendly analogue of the
DeepSurv / DeepHit neural survival models specified in the brief.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv


def simulate_time_to_readmission(patient_features: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Synthesises a time-to-readmission-or-censoring outcome driven by clinical
    risk features, for demonstration of the survival module (no real
    longitudinal readmission dates exist in the synthetic snapshot data)."""
    rng = np.random.default_rng(seed)
    df = patient_features.copy()
    risk = (
        0.15
        + 0.25 * df["hcc_risk_score"]
        + 0.08 * df["n_chronic_conditions"]
        + 0.15 * df["hba1c_worsening"]
        + 0.20 * df["egfr_declining"]
        + 0.10 * df["polypharmacy_flag"]
    ).clip(0.02, 0.95)
    # exponential time-to-event scaled inversely by risk; censor at 365 days
    scale = 365.0 / (risk * 4 + 0.1)
    event_time = rng.exponential(scale)
    censor_time = np.full(len(df), 365.0)
    time = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(int)
    df["time_to_event_days"] = time.round(1)
    df["event_observed"] = event
    return df


COX_COVARIATES = [
    "age", "hcc_risk_score", "n_chronic_conditions", "hba1c_worsening",
    "egfr_declining", "polypharmacy_flag", "hospitalisations_12m",
]


def fit_cox_model(surv_df: pd.DataFrame, covariates: list[str] = COX_COVARIATES,
                   penalizer: float = 0.1) -> tuple[CoxPHFitter, float]:
    cols = covariates + ["time_to_event_days", "event_observed"]
    data = surv_df[cols].dropna()
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(data, duration_col="time_to_event_days", event_col="event_observed")
    c_index = concordance_index(data["time_to_event_days"], -cph.predict_partial_hazard(data),
                                 data["event_observed"])
    return cph, round(c_index, 4)


def fit_random_survival_forest(surv_df: pd.DataFrame, covariates: list[str] = COX_COVARIATES,
                                n_estimators: int = 100, seed: int = 42):
    cols = covariates + ["time_to_event_days", "event_observed"]
    data = surv_df[cols].dropna()
    X = data[covariates].to_numpy()
    y = Surv.from_dataframe("event_observed", "time_to_event_days", data)
    rsf = RandomSurvivalForest(n_estimators=n_estimators, min_samples_leaf=15,
                                random_state=seed, n_jobs=-1)
    rsf.fit(X, y)
    c_index = rsf.score(X, y)
    return rsf, round(c_index, 4)


# ---------------------------------------------------------------------------
# DeepSurv: neural-network extension of Cox PH (Section A3.3).
#
# torch is not installable in this build environment (the CPU-only wheel
# index is not reachable from the sandboxed network, and the default PyPI
# wheel pulls multi-GB CUDA dependencies that do not fit available disk).
# This is a from-scratch, dependency-free (numpy only) implementation of the
# *exact* DeepSurv architecture and loss described in the brief: a small MLP
# phi(X) replaces the Cox linear predictor beta'X, trained by maximising the
# Cox partial log-likelihood via full-batch gradient descent with manual
# backpropagation (Breslow tie-handling; risk-set sums via the standard
# reverse-cumsum trick over time-sorted data). Swap-in path for production:
# replace with `pycox.models.CoxPH` (a torchtuples-based DeepSurv) once a
# CUDA-enabled or properly-indexed torch install is available.
# ---------------------------------------------------------------------------

class DeepSurvNet:
    """1-hidden-layer MLP risk function phi(x), trained on the Cox partial
    log-likelihood: LL = sum_{i: event_i=1} [phi_i - log(sum_{j in R(i)} exp(phi_j))]
    where R(i) = {j : time_j >= time_i}."""

    def __init__(self, n_features: int, hidden_size: int = 16, seed: int = 42):
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / n_features)
        scale2 = np.sqrt(2.0 / hidden_size)
        self.W1 = rng.normal(0, scale1, size=(n_features, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.W2 = rng.normal(0, scale2, size=(hidden_size, 1))
        self.b2 = np.zeros(1)
        self.x_mean = None
        self.x_std = None
        self.history: list[float] = []

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.x_mean = X.mean(axis=0)
            self.x_std = X.std(axis=0) + 1e-8
        return (X - self.x_mean) / self.x_std

    def _forward(self, Xs: np.ndarray):
        z1 = Xs @ self.W1 + self.b1
        a1 = np.tanh(z1)
        theta = (a1 @ self.W2 + self.b2).ravel()
        return theta, a1, z1

    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray,
            epochs: int = 400, lr: float = 0.02, l2: float = 1e-3, seed: int = 42) -> "DeepSurvNet":
        order = np.argsort(time)  # ascending: risk set of i is positions [i, n-1]
        Xs_raw = X[order]
        t_sorted = time[order]
        e_sorted = event[order].astype(float)
        Xs = self._standardize(Xs_raw, fit=True)
        n = len(t_sorted)

        # simple Adam optimiser state
        params = ["W1", "b1", "W2", "b2"]
        m = {p: np.zeros_like(getattr(self, p)) for p in params}
        v = {p: np.zeros_like(getattr(self, p)) for p in params}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for epoch in range(1, epochs + 1):
            theta, a1, z1 = self._forward(Xs)
            theta = np.clip(theta, -20, 20)  # numerical stability for exp()
            exp_theta = np.exp(theta)

            # reverse cumulative sum: S[i] = sum_{j=i}^{n-1} exp_theta[j]
            S = np.cumsum(exp_theta[::-1])[::-1]
            S = np.clip(S, 1e-12, None)
            log_lik = float(np.sum(e_sorted * (theta - np.log(S))))
            self.history.append(round(-log_lik / n, 6))  # store negative-LL per sample

            # d(logLik)/d(theta_k) = event_k - exp_theta_k * cumsum_from_start(event_i / S_i)
            w = e_sorted / S
            cum_w = np.cumsum(w)
            dtheta = e_sorted - exp_theta * cum_w  # gradient of log-likelihood
            grad_theta = -dtheta / n  # gradient of the loss (= -log-likelihood), averaged

            # backprop through output layer: theta = a1 @ W2 + b2
            grad_W2 = a1.T @ grad_theta.reshape(-1, 1) + l2 * self.W2
            grad_b2 = np.array([grad_theta.sum()])
            grad_a1 = grad_theta.reshape(-1, 1) @ self.W2.T

            # backprop through hidden layer: a1 = tanh(z1)
            grad_z1 = grad_a1 * (1 - a1 ** 2)
            grad_W1 = Xs.T @ grad_z1 + l2 * self.W1
            grad_b1 = grad_z1.sum(axis=0)

            grads = {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}
            for p in params:
                g = grads[p]
                m[p] = beta1 * m[p] + (1 - beta1) * g
                v[p] = beta2 * v[p] + (1 - beta2) * (g ** 2)
                m_hat = m[p] / (1 - beta1 ** epoch)
                v_hat = v[p] / (1 - beta2 ** epoch)
                setattr(self, p, getattr(self, p) - lr * m_hat / (np.sqrt(v_hat) + eps))
        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        Xs = self._standardize(X, fit=False)
        theta, _, _ = self._forward(Xs)
        return theta


def fit_deepsurv(surv_df: pd.DataFrame, covariates: list[str] = COX_COVARIATES,
                  hidden_size: int = 16, epochs: int = 400, lr: float = 0.02,
                  seed: int = 42) -> tuple["DeepSurvNet", float]:
    data = surv_df[covariates + ["time_to_event_days", "event_observed"]].dropna()
    X = data[covariates].to_numpy(dtype=float)
    time = data["time_to_event_days"].to_numpy(dtype=float)
    event = data["event_observed"].to_numpy(dtype=int)

    net = DeepSurvNet(n_features=X.shape[1], hidden_size=hidden_size, seed=seed)
    net.fit(X, time, event, epochs=epochs, lr=lr, seed=seed)
    risk = net.predict_risk(X)
    # higher risk (theta) => shorter survival; lifelines expects higher predicted
    # value == longer predicted survival, so pass -risk (matches the Cox usage above)
    c_index = concordance_index(time, -risk, event)
    return net, round(c_index, 4)


# ---------------------------------------------------------------------------
# Dynamic-DeepHit: recurrent (LSTM/RNN-based) survival model that produces
# time-varying, discrete-time hazard predictions from a patient's
# *longitudinal* clinical sequence (Section A3.3). Implemented here as a
# dependency-free Elman-RNN encoder (numpy, full manual backprop-through-time)
# feeding a discrete-time hazard head, trained on the standard discrete-time
# survival negative log-likelihood:
#   logL_i = sum_{j<b_i} log(1-h_j) + [event_i * log(h_{b_i}) + (1-event_i) * log(1-h_{b_i})]
# where b_i is the patient's observed time bin. Swap-in path for production:
# `pycox.models.DeepHit` / `pycox.models.DynamicDeepHitTorch`.
# ---------------------------------------------------------------------------

class DynamicDeepHitNet:
    def __init__(self, n_seq_features: int, hidden_size: int = 8, n_bins: int = 4, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.H = hidden_size
        self.K = n_bins
        self.Wxh = rng.normal(0, np.sqrt(2.0 / n_seq_features), size=(n_seq_features, hidden_size))
        self.Whh = rng.normal(0, np.sqrt(2.0 / hidden_size), size=(hidden_size, hidden_size))
        self.bh = np.zeros(hidden_size)
        self.Wo = rng.normal(0, np.sqrt(2.0 / hidden_size), size=(hidden_size, n_bins))
        self.bo = np.zeros(n_bins)
        self.x_mean = None
        self.x_std = None
        self.history: list[float] = []

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        # X: (n, T, d) — standardise per feature across all patients/timesteps
        flat = X.reshape(-1, X.shape[-1])
        if fit:
            self.x_mean = flat.mean(axis=0)
            self.x_std = flat.std(axis=0) + 1e-8
        return (X - self.x_mean) / self.x_std

    def _forward(self, Xs: np.ndarray):
        n, T, d = Xs.shape
        h = np.zeros((n, self.H))
        hs = [h.copy()]
        for t in range(T):
            z_t = Xs[:, t, :] @ self.Wxh + h @ self.Whh + self.bh
            h = np.tanh(z_t)
            hs.append(h.copy())
        z_out = h @ self.Wo + self.bo
        hazards = 1.0 / (1.0 + np.exp(-np.clip(z_out, -20, 20)))
        return hazards, hs, h

    def fit(self, X: np.ndarray, bin_idx: np.ndarray, event: np.ndarray,
            epochs: int = 300, lr: float = 0.03, l2: float = 1e-3) -> "DynamicDeepHitNet":
        Xs = self._standardize(X, fit=True)
        n = X.shape[0]
        K = self.K
        bins = np.arange(K)
        mask_before = bin_idx[:, None] > bins[None, :]
        mask_at = bin_idx[:, None] == bins[None, :]
        at_event = mask_at & (event[:, None] == 1)
        at_censor = mask_at & (event[:, None] == 0)

        params = ["Wxh", "Whh", "bh", "Wo", "bo"]
        m = {p: np.zeros_like(getattr(self, p)) for p in params}
        v = {p: np.zeros_like(getattr(self, p)) for p in params}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for epoch in range(1, epochs + 1):
            hazards, hs, h_final = self._forward(Xs)
            hz = np.clip(hazards, 1e-6, 1 - 1e-6)

            loss_terms = np.zeros_like(hz)
            loss_terms[mask_before] = -np.log(1 - hz[mask_before])
            loss_terms[at_event] = -np.log(hz[at_event])
            loss_terms[at_censor] = -np.log(1 - hz[at_censor])
            self.history.append(round(float(loss_terms.sum(axis=1).mean()), 6))

            dloss_dh = np.zeros_like(hz)
            dloss_dh[mask_before] = 1.0 / (1 - hz[mask_before])
            dloss_dh[at_event] = -1.0 / hz[at_event]
            dloss_dh[at_censor] = 1.0 / (1 - hz[at_censor])

            dz_out = dloss_dh * hz * (1 - hz) / n
            grad_Wo = h_final.T @ dz_out + l2 * self.Wo
            grad_bo = dz_out.sum(axis=0)
            dh = dz_out @ self.Wo.T

            grad_Wxh = np.zeros_like(self.Wxh)
            grad_Whh = np.zeros_like(self.Whh)
            grad_bh = np.zeros_like(self.bh)
            T = Xs.shape[1]
            for t in reversed(range(T)):
                h_t = hs[t + 1]
                h_prev = hs[t]
                x_t = Xs[:, t, :]
                dz_t = dh * (1 - h_t ** 2)
                grad_Wxh += x_t.T @ dz_t
                grad_Whh += h_prev.T @ dz_t
                grad_bh += dz_t.sum(axis=0)
                dh = dz_t @ self.Whh.T
            grad_Wxh += l2 * self.Wxh
            grad_Whh += l2 * self.Whh

            grads = {"Wxh": grad_Wxh, "Whh": grad_Whh, "bh": grad_bh, "Wo": grad_Wo, "bo": grad_bo}
            for p in params:
                g = grads[p]
                m[p] = beta1 * m[p] + (1 - beta1) * g
                v[p] = beta2 * v[p] + (1 - beta2) * (g ** 2)
                m_hat = m[p] / (1 - beta1 ** epoch)
                v_hat = v[p] / (1 - beta2 ** epoch)
                setattr(self, p, getattr(self, p) - lr * m_hat / (np.sqrt(v_hat) + eps))
        return self

    def predict_cumulative_risk(self, X: np.ndarray) -> np.ndarray:
        """1 - prod_k(1 - h_k): probability of the event occurring within the
        full observed horizon — a single time-varying-aware risk score."""
        Xs = self._standardize(X, fit=False)
        hazards, _, _ = self._forward(Xs)
        survival = np.prod(1 - hazards, axis=1)
        return 1 - survival


def build_sequence_tensor(labs: pd.DataFrame, patient_ids: pd.Series) -> np.ndarray:
    """Builds an (n_patients, n_visits, 2) tensor of [hba1c, egfr] sequences,
    ordered to match `patient_ids`, for the Dynamic-DeepHit encoder."""
    labs_sorted = labs.sort_values(["patient_id", "visit"])
    grouped = labs_sorted.groupby("patient_id")[["hba1c", "egfr"]].apply(lambda g: g.to_numpy())
    n_visits = labs["visit"].nunique()
    seqs = []
    for pid in patient_ids:
        arr = grouped.get(pid)
        if arr is None or len(arr) < n_visits:
            arr = np.tile([5.5, 90.0], (n_visits, 1))
        seqs.append(arr[:n_visits])
    return np.stack(seqs)


def fit_dynamic_deephit(surv_df: pd.DataFrame, labs: pd.DataFrame, n_bins: int = 4,
                         horizon_days: float = 365.0, hidden_size: int = 16,
                         epochs: int = 800, lr: float = 0.02, seed: int = 42):
    data = surv_df.dropna(subset=["time_to_event_days", "event_observed", "patient_id"])
    X_seq = build_sequence_tensor(labs, data["patient_id"])
    bin_width = horizon_days / n_bins
    bin_idx = np.clip((data["time_to_event_days"].to_numpy() // bin_width).astype(int), 0, n_bins - 1)
    event = data["event_observed"].to_numpy(dtype=int)

    net = DynamicDeepHitNet(n_seq_features=X_seq.shape[-1], hidden_size=hidden_size,
                             n_bins=n_bins, seed=seed)
    net.fit(X_seq, bin_idx, event, epochs=epochs, lr=lr)
    risk = net.predict_cumulative_risk(X_seq)
    c_index = concordance_index(data["time_to_event_days"].to_numpy(), -risk, event)
    return net, round(c_index, 4)
