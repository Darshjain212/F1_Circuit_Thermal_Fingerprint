"""Interactive Plotly dashboard (single self-contained HTML file)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config

COLORS = {"SOFT": "#e10600", "MEDIUM": "#f5c400", "HARD": "#9a9a9a"}


def build(stints, ssm, cv, importance, forecast, weather_cmp, metrics, path):
    chosen = (metrics or {}).get("chosen", "model")
    names = {"baseline": "compound average", "ridge": "ridge regression", "hgb": "gradient boosting"}
    cname = names.get(chosen, chosen)
    titles = ["Circuit thermal fingerprint: degradation (s/lap) by compound [SSM, 95% CI]",
              "Degradation vs track temperature (stint level)",
              f"Selected model ({cname}): cross-validated predicted vs actual",
              f"Next-race forecast ({cname}; 10-90% band from CV residuals)",
              "Feature importance" + (" (n/a: compound average selected)" if chosen == "baseline" else f" ({cname})"),
              "Cross-validated error by model (MAE s/lap, lower is better)",
              "Pre-race window (14 days) vs race-day temperature",
              "Weather provider comparison (richness score)"]
    fig = make_subplots(rows=4, cols=2, subplot_titles=titles, vertical_spacing=0.09)

    # 1) SSM bars
    if ssm is not None and len(ssm):
        for comp in config.DRY_COMPOUNDS:
            c = f"nu_{comp}"
            fig.add_trace(go.Bar(x=ssm["location"], y=ssm[c], name=comp, marker_color=COLORS[comp],
                                 error_y=dict(type="data", symmetric=False,
                                              array=ssm[c + "_hi"] - ssm[c], arrayminus=ssm[c] - ssm[c + "_lo"])),
                          row=1, col=1)
    # 2) deg vs temperature
    for comp in config.DRY_COMPOUNDS:
        d = stints[(stints["compound"] == comp)].dropna(subset=["track_temp", "deg_rate"])
        if d.empty:
            continue
        fig.add_trace(go.Scatter(x=d["track_temp"], y=d["deg_rate"], mode="markers", name=comp,
                                 marker=dict(color=COLORS[comp], size=6, opacity=.6), showlegend=False,
                                 text=d["location"]), row=1, col=2)
        if len(d) > 3:
            m, b = np.polyfit(d["track_temp"], d["deg_rate"], 1)
            xs = np.linspace(d["track_temp"].min(), d["track_temp"].max(), 20)
            fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", line=dict(color=COLORS[comp]),
                                     showlegend=False), row=1, col=2)
    # 3) CV scatter
    if cv is not None and len(cv):
        fig.add_trace(go.Scatter(x=cv["actual"], y=cv["predicted"], mode="markers", text=cv["location"],
                                 marker=dict(color="#1f77b4", opacity=.6), showlegend=False), row=2, col=1)
        lo, hi = float(cv["actual"].min()), float(cv["actual"].max())
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="black"),
                                 showlegend=False), row=2, col=1)
    # 4) forecast
    if forecast is not None and len(forecast):
        fig.add_trace(go.Bar(x=forecast["compound"], y=forecast["deg_s_per_lap"],
                             marker_color=[COLORS[c] for c in forecast["compound"]], showlegend=False,
                             error_y=dict(type="data", symmetric=False,
                                          array=forecast["q90"] - forecast["deg_s_per_lap"],
                                          arrayminus=forecast["deg_s_per_lap"] - forecast["q10"])), row=2, col=2)
    # 5) importance
    if importance is not None and len(importance):
        imp = importance.sort_values()
        fig.add_trace(go.Bar(x=imp.values, y=imp.index, orientation="h", showlegend=False,
                             marker_color="#2ca02c"), row=3, col=1)
    if importance is None or not len(importance):
        fig.add_annotation(text="No feature importance:<br>the compound-average baseline was selected",
                           xref="x5 domain", yref="y5 domain", x=0.5, y=0.5, showarrow=False)
    # model comparison panel
    if metrics and metrics.get("all_mae"):
        lab = {"baseline": "compound avg", "ridge": "ridge", "hgb": "gradient boosting"}
        ks = list(metrics["all_mae"])
        fig.add_trace(go.Bar(x=[lab[k] for k in ks], y=[metrics["all_mae"][k] for k in ks], showlegend=False,
                             marker_color=["#2ca02c" if k == chosen else "#bbbbbb" for k in ks]), row=3, col=2)
    else:
        fig.add_annotation(text="Needs at least 4 races for cross-validation", xref="x6 domain",
                           yref="y6 domain", x=0.5, y=0.5, showarrow=False)
    # 6) pre-race window vs race-day temperature (event level)
    ev = stints.drop_duplicates(["year", "round"])
    for xcol, ycol, name, col in (("prerace_tmax", "track_temp", "track temp", "#d62728"),
                                  ("prerace_tmean", "air_temp", "air temp", "#1f77b4")):
        e = ev.dropna(subset=[xcol, ycol]) if xcol in ev else ev.iloc[0:0]
        if len(e):
            fig.add_trace(go.Scatter(x=e[xcol], y=e[ycol], mode="markers", name=name, text=e["event"],
                                     marker=dict(color=col, size=9)), row=4, col=1)
    fig.update_xaxes(title_text="mean pre-race temp, 14 days before (C)", row=4, col=1)
    fig.update_yaxes(title_text="race-day temp (C)", row=4, col=1)
    # 7) provider comparison
    if weather_cmp is not None and len(weather_cmp):
        for prov, g in weather_cmp.groupby("provider"):
            fig.add_trace(go.Bar(x=g["event"], y=g["richness"], name=prov), row=4, col=2)
    else:
        fig.add_annotation(text="No provider comparison in this run<br>(demo mode, or only one provider available)",
                           xref="x8 domain", yref="y8 domain", x=0.5, y=0.5, showarrow=False)

    sub = (f"selected: {cname} | CV MAE {metrics['cv_mae']:.4f} s/lap vs compound-average {metrics['baseline_mae']:.4f}" if metrics else "")
    fig.update_layout(height=1450, template="plotly_white", barmode="group",
                      title=f"F1 Circuit Thermal Fingerprint - tyre degradation  |  {sub}")
    fig.update_xaxes(title_text="Track temp (C)", row=1, col=2)
    fig.update_yaxes(title_text="s/lap", row=1, col=1)
    fig.update_yaxes(title_text="deg rate (s/lap)", row=1, col=2)
    fig.update_xaxes(title_text="actual (s/lap)", row=2, col=1)
    fig.update_yaxes(title_text="predicted (s/lap)", row=2, col=1)
    fig.write_html(path, include_plotlyjs="cdn")
    return path
