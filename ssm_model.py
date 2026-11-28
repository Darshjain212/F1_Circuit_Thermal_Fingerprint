"""Bayesian state-space model of tyre degradation, fitted per circuit (PyMC).

Observation :  y[s,k] = alpha[s,k] + gamma * fuel[s,k] + eps
State       :  alpha[s,k+1] = alpha[s,k] + nu_s + eta,     alpha[s,0] ~ N(mu0, tau0)   (pit stop = reset)
Drift       :  step k adds nu[compound] + b_temp * (track_temp at lap k - circuit mean)   (time-varying)

nu[c]   : degradation rate (s/lap) of compound c at the circuit's average track temperature
b_temp  : extra s/lap of degradation per +1 degC of track temperature  -> the "thermal fingerprint"
"""
import numpy as np
import pandas as pd

import config

COMP_NAMES = ["SOFT", "MEDIUM", "HARD"]


def _arrays(df: pd.DataFrame):
    ids = {sid: i for i, sid in enumerate(df["stint_id"].unique())}
    row = df["stint_id"].map(ids).values
    col = df["age"].values
    s = df.groupby("stint_id").first().loc[list(ids)]
    comp = s["compound"].map(config.COMPOUND_IDX).values
    S, L = len(ids), int(col.max()) + 1
    lt = df["track_temp"].astype(float).values
    lt = np.where(np.isnan(lt), np.nanmean(lt), lt)
    T = np.full((S, L), np.nan)
    T[row, col] = lt - lt.mean()                          # centred lap-level track temperature
    T = pd.DataFrame(T).ffill(axis=1).bfill(axis=1).fillna(0.0).values   # carry through unobserved laps
    return row, col, comp, T, S, L, float(lt.std())


def fit_circuit(df: pd.DataFrame, obs_dist=config.SSM_OBS_DIST,
                draws=config.SSM_DRAWS, tune=config.SSM_TUNE, chains=config.SSM_CHAINS):
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    row, col, comp, T, S, L, temp_sd = _arrays(df)
    y = df["lap_time"].values
    fuel = df["fuel"].values

    with pm.Model():
        gamma = pm.TruncatedNormal("gamma", mu=config.GAMMA_FIXED, sigma=0.01, lower=0)
        nu = pm.TruncatedNormal("nu", mu=0.05, sigma=0.05, lower=0, shape=3)
        b_temp = pm.Normal("b_temp", 0.0, 0.01)
        s_eta = pm.HalfNormal("sigma_eta", 0.05)
        s_eps = pm.HalfNormal("sigma_eps", 0.3)
        mu0 = pm.Normal("mu0", float(y.mean()), 2.0)
        tau0 = pm.HalfNormal("tau0", 1.5)
        z0 = pm.Normal("z0", 0, 1, shape=S)
        z = pm.Normal("z", 0, 1, shape=(S, L))

        a0 = mu0 + tau0 * z0                                   # stint start pace (non-centred)
        # temperature acts on every lap step with that lap's own track temperature (time-varying)
        temp_cum = pt.cumsum(T, axis=1) - T                    # sum of centred temps for steps j<k
        rw = s_eta * (pt.cumsum(z, axis=1) - z)                # sum of eta_j for j<k
        alpha = a0[:, None] + nu[comp][:, None] * np.arange(L)[None, :] + b_temp * temp_cum + rw
        mu = alpha[row, col] + gamma * fuel

        if obs_dist == "normal":
            pm.Normal("y", mu=mu, sigma=s_eps, observed=y)
        elif obs_dist == "skewnormal":
            skew = pm.Normal("skew", 1.5, 1.0)                 # positive = slow-lap tail
            pm.SkewNormal("y", mu=mu, sigma=s_eps, alpha=skew, observed=y)
        else:
            pm.StudentT("y", nu=4, mu=mu, sigma=s_eps, observed=y)

        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1,
                          target_accept=0.9, progressbar=False, random_seed=42)

    post = idata.posterior
    out = {"n_stints": S, "temp_mean": float(df.groupby("stint_id")["track_temp"].mean().mean()),
           "rhat_max": float(az.summary(idata, var_names=["nu", "b_temp", "gamma", "sigma_eps"])["r_hat"].max()),
           "gamma": float(post["gamma"].mean()), "track_temp_sd": temp_sd}
    bt = post["b_temp"].values.ravel()
    out.update(b_temp=bt.mean(), b_temp_lo=np.percentile(bt, 2.5), b_temp_hi=np.percentile(bt, 97.5),
               sigma_eps=float(post["sigma_eps"].mean()), sigma_eta=float(post["sigma_eta"].mean()))
    counts = pd.Series(comp).value_counts()
    for i, name in enumerate(COMP_NAMES):
        v = post["nu"].values[..., i].ravel()
        out[f"nu_{name}"] = v.mean()
        out[f"nu_{name}_lo"] = np.percentile(v, 2.5)
        out[f"nu_{name}_hi"] = np.percentile(v, 97.5)
        out[f"n_stints_{name}"] = int(counts.get(i, 0))
    return out


def fit_all(laps: pd.DataFrame, **kw) -> pd.DataFrame:
    rows = []
    for loc, g in laps.groupby("location"):
        n = g["stint_id"].nunique()
        if n < config.SSM_MIN_STINTS:
            print(f"   SSM skip {loc}: only {n} stints")
            continue
        print(f"   SSM fitting {loc} ({n} stints, {len(g)} laps)")
        try:
            rows.append({"location": loc, **fit_circuit(g, **kw)})
        except Exception as e:
            print(f"   SSM failed for {loc}: {e}")
    return pd.DataFrame(rows)
