"""Stint degradation-rate prediction (s/lap) with honest model selection.

Three candidates are compared with race-grouped cross-validation:
  baseline : mean degradation per compound
  ridge    : strongly regularised linear model on weather + circuit prior
  hgb      : heavily regularised gradient boosting
The winner (lowest CV MAE) is used for the next-race forecast. If neither ML model beats the
baseline, the baseline is used - the pipeline never reports a model that is worse than "no model".

circuit_prior = how much a circuit's *other* races departed from the compound average
(leave-race-out, so it is only available when a circuit appears in 2+ races, i.e. multi-year runs).
Bands (q10/q90) come from the cross-validated residuals of the chosen model.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

NUM = ["track_temp", "air_temp", "track_temp_rel", "humidity", "wind", "start_age",
       "prerace_tmean", "prerace_tmax", "prerace_precip", "circuit_prior", "temp_dev"]
MIN_LAPS_ML = 10          # short stints give very noisy slopes


def _opt_cols():
    f = config.DATA_DIR / "circuit_attributes.csv"
    return [c for c in pd.read_csv(f).columns if c != "location"] if f.exists() else []


class DegModel:
    def __init__(self, kind):
        self.kind = kind

    # -- circuit prior ------------------------------------------------------------
    def _prior(self, d):
        """Leave-race-out circuit features: (a) residual degradation of the circuit's other races,
        (b) this race's track temperature minus the circuit's typical temperature in other races."""
        key = (d["year"].astype(str) + "-" + d["round"].astype(str)).values
        tt = d["track_temp"].values
        prior, tdev = np.full(len(d), np.nan), np.full(len(d), np.nan)
        for loc, idx in d.groupby("location").indices.items():
            e = self.ev[self.ev["location"] == loc]
            for i in idx:
                o = e[e["key"] != key[i]]
                if len(o):
                    prior[i] = o["res"].mean()
                    tdev[i] = tt[i] - o["tt"].mean()
        return prior, tdev

    def _X(self, d):
        d = d.copy()
        d["circuit_prior"], d["temp_dev"] = self._prior(d)
        d["compound_idx"] = d["compound"].map(config.COMPOUND_IDX)
        cols = [c for c in NUM + _opt_cols() if c in d.columns]
        X = d[cols + ["compound_idx"]].astype(float)
        if self.kind == "ridge":
            for i, n in enumerate(config.DRY_COMPOUNDS):
                X[f"is_{n}"] = (X["compound_idx"] == i).astype(float)
            X = X.drop(columns="compound_idx")
            X[["circuit_prior", "temp_dev"]] = X[["circuit_prior", "temp_dev"]].fillna(0.0)
        return X

    # -- fit / predict ------------------------------------------------------------
    def fit(self, d):
        d = d.reset_index(drop=True)
        self.cm = d.groupby("compound")["deg_rate"].mean()
        self.gm = float(d["deg_rate"].mean())
        res = d["deg_rate"] - d["compound"].map(self.cm)
        self.ev = (d.assign(res=res, key=d["year"].astype(str) + "-" + d["round"].astype(str))
                    .groupby(["location", "key"]).agg(res=("res", "mean"), tt=("track_temp", "mean")).reset_index())
        if self.kind == "baseline":
            return self
        X = self._X(d)
        self.cols = list(X.columns)
        if self.kind == "ridge":
            self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50.0))
        else:
            self.m = HGB(max_iter=120, learning_rate=0.03, max_depth=2, min_samples_leaf=30,
                         l2_regularization=5.0, random_state=0)
        self.m.fit(X, res)
        self.Xtr, self.rtr = X, res
        return self

    def _base(self, d):
        return d["compound"].map(self.cm).fillna(self.gm).values

    def predict(self, d):
        d = d.reset_index(drop=True)
        base = self._base(d)
        if self.kind == "baseline":
            return base
        return base + self.m.predict(self._X(d)[self.cols])

    def importance(self):
        if self.kind == "baseline":
            return pd.Series(dtype=float)
        if self.kind == "ridge":
            return pd.Series(np.abs(self.m[-1].coef_), index=self.cols)
        r = permutation_importance(self.m, self.Xtr, self.rtr, n_repeats=5, random_state=0)
        return pd.Series(r.importances_mean, index=self.cols)


def train(st: pd.DataFrame):
    d = st.dropna(subset=["deg_rate", "compound"])
    d = d[d["n_laps"] >= MIN_LAPS_ML].reset_index(drop=True)
    groups = d["year"].astype(str) + "-" + d["round"].astype(str)
    n_ev = groups.nunique()
    y = d["deg_rate"].values

    kinds = ["baseline", "ridge", "hgb"]
    metrics, cv_tbl, chosen, cvpred = {}, pd.DataFrame(), "baseline", None
    if n_ev >= 4:
        preds = {k: np.zeros(len(d)) for k in kinds}
        for tr, te in GroupKFold(n_splits=min(5, n_ev)).split(d, y, groups):
            for k in kinds:
                preds[k][te] = DegModel(k).fit(d.iloc[tr]).predict(d.iloc[te])
        maes = {k: mean_absolute_error(y, preds[k]) for k in kinds}
        chosen = min(maes, key=maes.get)
        cvpred = preds[chosen]
        metrics = {"cv_mae": maes[chosen], "baseline_mae": maes["baseline"], "cv_r2": r2_score(y, cvpred),
                   "chosen": chosen, "all_mae": maes, "n_stints": len(d), "n_races": n_ev}
        cv_tbl = d[["stint_id", "location", "compound"]].assign(
            actual=y, predicted=cvpred, baseline=preds["baseline"])

    model = DegModel(chosen).fit(d)
    resid = (y - cvpred) if cvpred is not None else (y - model.predict(d))
    model.q10, model.q90 = (float(np.quantile(resid, 0.10)), float(np.quantile(resid, 0.90)))
    joblib.dump(model, config.OUT_DIR / "degradation_model.joblib")
    return model, list(NUM), metrics, cv_tbl, model.importance().sort_values(ascending=False)


def _weather_imputer(st):
    """Race-day track/air temp is unknown before the race: predict it from the 14-day pre-race window."""
    ev = st.drop_duplicates(["year", "round"]).dropna(subset=["prerace_tmax", "prerace_tmean"])
    out = {"humidity": st["humidity"].mean(), "wind": st["wind"].mean()}
    for tgt, src in (("track_temp", "prerace_tmax"), ("air_temp", "prerace_tmean")):
        e = ev.dropna(subset=[tgt])
        if len(e) >= 4:
            out[tgt] = ("lr", LinearRegression().fit(e[[src]], e[tgt]), src)
        else:
            out[tgt] = ("offset", float((e[tgt] - e[src]).mean()) if len(e) else 10.0, src)
    return out


def predict_next_race(next_ev: pd.Series, st: pd.DataFrame, model, feats) -> pd.DataFrame:
    imp = _weather_imputer(st)
    row = {"location": next_ev["location"], "year": int(pd.Timestamp(next_ev["race_date"]).year),
           "round": int(next_ev.get("round", 99)),
           "prerace_tmean": next_ev.get("prerace_tmean"), "prerace_tmax": next_ev.get("prerace_tmax"),
           "prerace_precip": next_ev.get("prerace_precip"), "start_age": 0, "track_temp_rel": 0.0,
           "humidity": imp["humidity"], "wind": imp["wind"]}
    for tgt in ("track_temp", "air_temp"):
        kind, obj, src = imp[tgt]
        v = row["prerace_tmax"] if src == "prerace_tmax" else row["prerace_tmean"]
        if v is None or pd.isna(v):
            row[tgt] = st[tgt].mean()
        elif kind == "lr":
            row[tgt] = float(obj.predict(pd.DataFrame({src: [v]}))[0])
        else:
            row[tgt] = v + obj
    f = config.DATA_DIR / "circuit_attributes.csv"
    if f.exists():
        a = pd.read_csv(f)
        m = a[a["location"] == next_ev["location"]]
        for c in a.columns:
            if c != "location":
                row[c] = m[c].iloc[0] if len(m) else np.nan
    X = pd.DataFrame([dict(row, compound=c) for c in config.DRY_COMPOUNDS])
    mean = model.predict(X)
    seen = int((model.ev["location"] == row["location"]).sum())
    return pd.DataFrame({
        "event": next_ev["event"], "location": next_ev["location"], "race_date": next_ev["race_date"].date(),
        "compound": config.DRY_COMPOUNDS, "pred_track_temp": round(row["track_temp"], 1),
        "deg_s_per_lap": mean, "q10": mean + model.q10, "q90": mean + model.q90,
        "loss_over_15_laps_s": 15 * mean, "model": model.kind, "past_races_at_circuit": seen})
