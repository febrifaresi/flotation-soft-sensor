"""Flotation silica soft sensor: control-room replay.

Reads the small files in app/data (built by src/export_app_data.py) and the model registry in models/.
Every number shown for May-September 2017 is out-of-time: each hour is predicted by the model release
that was in service then, trained only on earlier data.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
DATA, MODELS = HERE / "data", HERE.parent / "models"

# ----------------------------------------------------------------------------- palette (validated, see docs/)
SURFACE, PAPER, INK, MUTED, RULE = "#FFFFFF", "#F4F4F1", "#191919", "#5E5E5E", "#E2E1DC"
C = {"lab_ridge": "#257de0", "lab_core_ridge": "#f47230", "lab_proc_gbm": "#00b894", "proc_gbm": "#f2a600",
     "persistence": "#8A8A8A"}
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
NAMES = {"persistence": "Last lab result", "lab_ridge": "Soft sensor (lab history)",
         "lab_core_ridge": "+ 9 process means", "lab_proc_gbm": "+ all 119 process features (GBM)",
         "proc_gbm": "Process sensors only (GBM)"}
LABELS = {"amina_mean": "Amina flow", "starch_mean": "Starch flow", "pulp_ph_mean": "Pulp pH",
          "pulp_density_mean": "Pulp density", "pulp_flow_mean": "Pulp flow", "air_mean_all": "Air flow",
          "level_mean_all": "Column level", "si_feed": "% Silica feed", "fe_feed": "% Iron feed",
          "si_last": "Newest lab silica"}
SPEC = 3.0

st.set_page_config(page_title="Flotation silica soft sensor", page_icon="⚗️", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; color: {INK}; }}
.stApp {{ background: {PAPER}; }}
.block-container {{ padding-top: 2.6rem; max-width: 1260px; }}
h1, h2, h3 {{ font-family: 'IBM Plex Sans', system-ui, sans-serif !important; font-weight: 600 !important; color: {INK}; letter-spacing: -0.015em; }}
.kicker {{ text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; color: {MUTED}; font-weight: 600; }}
.hero {{ font-size: 2.35rem; line-height: 1.1; font-weight: 600; margin: .25rem 0 .5rem; letter-spacing: -0.02em; }}
.hero .strike {{ text-decoration: line-through; text-decoration-color: {CRIT}; text-decoration-thickness: 3px; color: {MUTED}; }}
.lede {{ font-size: 1.02rem; color: #333; max-width: 820px; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: .9rem 0 .5rem; }}
.tile {{ background: {SURFACE}; border: 1px solid {RULE}; border-radius: 8px; padding: 12px 15px 11px; }}
.tile .lab {{ font-size: .72rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .09em; font-weight: 600; }}
.tile .val {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 1.8rem; font-weight: 500; line-height: 1.15; margin-top: 4px; }}
.tile .note {{ font-size: .8rem; color: #444; margin-top: 2px; }}
.status {{ display: inline-flex; align-items: center; gap: 8px; font-weight: 600; font-size: 1.15rem; margin-top: 6px; }}
.dot {{ width: 12px; height: 12px; border-radius: 50%; display: inline-block; }}
.note-card {{ background: {SURFACE}; border-left: 3px solid {C['lab_ridge']}; padding: 10px 14px; border-radius: 4px;
  font-size: .92rem; color: #2b2b2b; margin: .4rem 0 1rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{ font-size: 1rem; font-weight: 500; padding: 8px 14px; }}
.stTabs [aria-selected="true"] {{ color: {C['lab_ridge']} !important; }}
footer, #MainMenu {{ visibility: hidden; }}
@media (max-width: 900px) {{ .tiles {{ grid-template-columns: repeat(2, 1fr); }} .hero {{ font-size: 1.8rem; }} }}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_data
def load():
    rj = lambda n: json.loads((DATA / f"{n}.json").read_text())  # noqa: E731
    H = pd.read_parquet(DATA / "hourly.parquet").rename(columns={"persistence": "si_last"}).set_index("hour")
    P = pd.read_parquet(DATA / "predictions.parquet")
    return {"H": H, "P": P, "leak": rj("leakage_audit"), "bench": rj("soft_sensor"), "alarms": rj("alarms"),
            "drift": rj("drift"), "meta": rj("meta"), "reg": json.loads((MODELS / "registry.json").read_text())}


@st.cache_resource
def release_models(version):
    return {k: joblib.load(MODELS / version / f"h{k}.joblib") for k in range(7)}


D = load()
H, P, REG = D["H"], D["P"], D["reg"]
REL = pd.DataFrame([{"version": r["version"], "from": pd.Timestamp(r["in_service_from"]),
                     "to": pd.Timestamp(r["in_service_to"]) if r["in_service_to"] else pd.NaT, "status": r["status"]}
                    for r in REG["releases"]])
BM = pd.DataFrame(D["bench"]["metrics"])
AL = pd.DataFrame(D["alarms"]["rows"])
LK = pd.DataFrame(D["leak"]["results"])


def layout(fig, h=380, **kw):
    legend = kw.pop("legend", dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_layout(height=h, margin=dict(l=10, r=20, t=36, b=10), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=INK, size=13),
                      hoverlabel=dict(bgcolor=SURFACE, bordercolor=RULE, font=dict(color=INK, size=12)),
                      legend={**legend, "bgcolor": "rgba(0,0,0,0)"}, **kw)
    fig.update_xaxes(gridcolor=RULE, zeroline=False, linecolor=RULE)
    fig.update_yaxes(gridcolor=RULE, zeroline=False, linecolor=RULE)
    return fig


def psi(deciles, cur):
    cur = cur.dropna().values
    if len(cur) < 12:
        return np.nan
    e = np.unique(np.array(deciles, float))
    e[0], e[-1] = -np.inf, np.inf
    r = np.full(len(e) - 1, 1 / (len(e) - 1))
    c = np.histogram(cur, e)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def tile(label, val, note, color=None):
    style = f' style="border-top:4px solid {color}"' if color else ""
    return f'<div class="tile"{style}><div class="lab">{label}</div><div class="val">{val}</div><div class="note">{note}</div></div>'


# ----------------------------------------------------------------------------- header
k0 = BM[BM.k == 0].set_index("model")
k6 = BM[BM.k == 6].set_index("model")
st.markdown('<div class="kicker">Iron-ore flotation · Brazil · Mar–Sep 2017 · 4,092 plant hours</div>', unsafe_allow_html=True)
st.markdown('<div class="hero">How far ahead can a flotation plant see its silica?<br>'
            '<span class="strike">R² 0.92</span> Honestly: a few hours, and mostly from the lab.</div>', unsafe_allow_html=True)
st.markdown(f'<div class="lede">The public Kaggle dataset scores R² 0.92 when 20-second rows are split at random and the iron '
            f'assay is left in. Tested on later months, the process sensors alone do <b>worse than repeating the last lab result</b>. '
            f'A small model on the lab history beats that baseline by {k0.loc["lab_ridge","rmse_skill"]:.0%} this hour and '
            f'{k6.loc["lab_ridge","rmse_skill"]:.0%} six hours out, with honest 80% intervals. This app replays May–September hour by hour.</div>',
            unsafe_allow_html=True)

tabs = st.tabs(["Control room", "Leakage audit", "Benchmark", "Alarms", "Why sensors don't travel", "About"])

# ----------------------------------------------------------------------------- control room
with tabs[0]:
    test_hours = P[P.k == 0]["hour"].sort_values()
    lo, hi = test_hours.min(), test_hours.max()
    c1, c2, c3 = st.columns([1.2, 1, 1.4])
    day = c1.date_input("Replay day", value=pd.Timestamp("2017-08-04").date(), min_value=lo.date(), max_value=hi.date())
    hours_today = [t.hour for t in H.index[H.index.normalize() == pd.Timestamp(day)]]
    if not hours_today:
        st.warning("No plant data on this day. Pick another.")
        st.stop()
    hr = c2.selectbox("End of hour", hours_today, index=hours_today.index(6) if 6 in hours_today else 0,
                      format_func=lambda h: f"{h:02d}:00–{h:02d}:59")
    reveal = c3.toggle("Show what the lab reported afterwards", value=True)
    t = pd.Timestamp(day) + pd.Timedelta(hours=hr)
    rel = REL[(REL["from"] <= t) & ((REL["to"] > t) | REL["to"].isna())].iloc[-1]
    models = release_models(rel["version"])
    row = H.loc[[t]]
    fc = []
    for k in range(7):
        m = models[k]
        x = row[m["features"]].fillna(pd.Series(m["fill"]))
        fc.append({"k": k, "target": t + pd.Timedelta(hours=k), "p": float(m["pipeline"].predict(x)[0]), "q": m["q"]})
    fc = pd.DataFrame(fc)
    si_last, age = float(row["si_last"].iloc[0]), int(row["si_last_age"].iloc[0])
    p0, q0 = fc.loc[0, "p"], fc.loc[0, "q"]
    p3, q3 = fc.loc[3, "p"], fc.loc[3, "q"]
    if p0 > SPEC:
        status, scol, snote = "Off-spec likely", CRIT, "nowcast above 3.0 %: check reagent dosage and froth"
    elif fc["p"].add(fc["q"]).max() > SPEC:
        status, scol, snote = "Watch", WARN, "upper 80 % bound crosses 3.0 % within 6 h"
    else:
        status, scol, snote = "In spec", GOOD, "whole 6-hour band below 3.0 %"
    st.markdown('<div class="tiles">' +
                tile("Newest lab result", f"{si_last:.2f}%", f"silica, sample from {age + 1} h ago (lab delay)", C["persistence"]) +
                tile("Nowcast, this hour", f"{p0:.2f}%", f"80 % band {max(p0 - q0, 0):.2f}–{p0 + q0:.2f}", C["lab_ridge"]) +
                tile("Forecast, +3 h", f"{p3:.2f}%", f"80 % band {max(p3 - q3, 0):.2f}–{p3 + q3:.2f}", C["lab_ridge"]) +
                f'<div class="tile" style="border-top:4px solid {scol}"><div class="lab">Status vs 3.0 % spec</div>'
                f'<div class="status"><span class="dot" style="background:{scol}"></span>{status}</div>'
                f'<div class="note">{snote}</div></div>' + '</div>', unsafe_allow_html=True)

    left, right = st.columns([1.65, 1])
    with left:
        past = H.loc[t - pd.Timedelta(hours=36): t - pd.Timedelta(hours=1), "y_0"]
        fig = go.Figure()
        fig.add_hrect(y0=SPEC, y1=max(6, fc["p"].add(fc["q"]).max() + 0.3), fillcolor=CRIT, opacity=0.05, line_width=0)
        fig.add_hline(y=SPEC, line=dict(color=CRIT, width=1.5, dash="dash"),
                      annotation_text="spec 3.0 %", annotation_position="top left", annotation_font_color=CRIT)
        fig.add_trace(go.Scatter(x=past.index, y=past.values, mode="lines+markers", name="Lab result (known)",
                                 line=dict(color=INK, width=2), marker=dict(size=7, color=INK, line=dict(color=SURFACE, width=2)),
                                 hovertemplate="%{x|%d %b %H:00}<br>lab silica %{y:.2f}%<extra></extra>"))
        band_x = list(fc["target"]) + list(fc["target"][::-1])
        band_y = list(fc["p"] + fc["q"]) + list((fc["p"] - fc["q"]).clip(lower=0)[::-1])
        fig.add_trace(go.Scatter(x=band_x, y=band_y, fill="toself", fillcolor="rgba(37,125,224,0.16)", mode="lines",
                                 line=dict(width=0), name="80 % band", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc["target"], y=fc["p"], mode="lines+markers", name="Soft sensor",
                                 line=dict(color=C["lab_ridge"], width=2.5), marker=dict(size=8, color=C["lab_ridge"], line=dict(color=SURFACE, width=2)),
                                 customdata=np.c_[fc["k"], fc["p"] - fc["q"], fc["p"] + fc["q"]],
                                 hovertemplate="+%{customdata[0]} h · %{x|%d %b %H:00}<br>forecast %{y:.2f}% "
                                               "(%{customdata[1]:.2f}–%{customdata[2]:.2f})<extra></extra>"))
        fig.add_trace(go.Scatter(x=fc["target"], y=[si_last] * 7, mode="lines", name="Last lab result, carried forward",
                                 line=dict(color=C["persistence"], width=2, dash="dot"), hoverinfo="skip"))
        if reveal:
            fut = H["y_0"].reindex(fc["target"])
            fig.add_trace(go.Scatter(x=fut.index, y=fut.values, mode="markers", name="What the lab reported",
                                     marker=dict(size=10, symbol="diamond-open", color=INK, line=dict(width=2)),
                                     hovertemplate="%{x|%d %b %H:00}<br>actual %{y:.2f}%<extra></extra>"))
        fig.add_vline(x=t, line=dict(color=MUTED, width=1))
        fig.add_annotation(x=t, y=1.0, yref="paper", text="now", showarrow=False, xanchor="left", xshift=4,
                           font=dict(color=MUTED, size=12))
        layout(fig, h=420, yaxis_title="% silica in concentrate")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Model release in service: **{rel['version']}** (trained on data up to "
                   f"{pd.Timestamp(REG['releases'][REL.index[REL.version == rel['version']][0]]['horizons']['0']['train_end']):%d %b %Y %H:00}). "
                   "Forecasts are computed live from the saved model files.")
    with right:
        st.markdown("**Drift monitor**: last 7 days vs training data")
        ref = next(r for r in REG["releases"] if r["version"] == rel["version"])["reference"]["deciles"]
        win = H.loc[t - pd.Timedelta(hours=167): t]
        ps = pd.Series({c: psi(ref[c], win[c]) for c in ref}).dropna().sort_values()
        colors = [GOOD if v < 0.1 else WARN if v < 0.25 else CRIT for v in ps.values]
        band = ["stable" if v < 0.1 else "watch" if v < 0.25 else "shifted" for v in ps.values]
        f2 = go.Figure(go.Bar(x=ps.values, y=[LABELS[c] for c in ps.index], orientation="h", marker_color=colors,
                              text=[f"{v:.2f} {b}" for v, b in zip(ps.values, band)], textposition="outside",
                              textfont=dict(color=INK, size=11), cliponaxis=False,
                              hovertemplate="%{y}: PSI %{x:.2f}<extra></extra>"))
        f2.add_vline(x=0.1, line=dict(color=MUTED, width=1, dash="dot"))
        f2.add_vline(x=0.25, line=dict(color=MUTED, width=1, dash="dot"))
        layout(f2, h=400, xaxis_title="population stability index", showlegend=False,
               xaxis=dict(range=[0, max(1.0, ps.max() * 1.35)]))
        f2.update_traces(marker_line_width=0)
        st.plotly_chart(f2, width="stretch")
        st.caption("PSI below 0.10 is stable, 0.10–0.25 worth watching, above 0.25 a real shift. Feed grade moves in steps, so it "
                   "nearly always reads as shifted. The soft sensor uses only the lab history: process drift does not break it, "
                   "drift in the lab silica itself would.")
        hist = P[(P.k == 0) & (P.hour >= t - pd.Timedelta(hours=168)) & (P.hour < t)]
        if len(hist) >= 24:
            e, pe = hist["y"] - hist["lab_ridge"], hist["y"] - hist["persistence"]
            hit = (e.abs() <= hist["lab_ridge_q"]).mean()
            rm, prm = float(np.sqrt((e ** 2).mean())), float(np.sqrt((pe ** 2).mean()))
            hc = GOOD if (hit >= 0.7 and rm <= prm) else WARN
            st.markdown(f'<div class="tile" style="border-top:4px solid {hc}"><div class="lab">Model health, last 7 days</div>'
                        f'<div class="note" style="font-size:.9rem">Nowcast RMSE <b>{rm:.2f}</b> vs {prm:.2f} for the last lab result · '
                        f'<b>{hit:.0%}</b> of lab results inside the 80 % band · {len(hist)} scored hours</div></div>',
                        unsafe_allow_html=True)

    st.markdown("**Model registry**")
    rr = []
    for r in REG["releases"]:
        h0, h3 = r["horizons"]["0"], r["horizons"]["3"]
        rr.append({"Release": r["version"], "Status": "▶ in service" if r["version"] == rel["version"] else r["status"],
                   "In service": f"{pd.Timestamp(r['in_service_from']):%d %b}" + (f" – {pd.Timestamp(r['in_service_to']) - pd.Timedelta(hours=1):%d %b}" if r["in_service_to"] else " onward"),
                   "Training hours": h0["n_train"],
                   "RMSE now / persistence": f"{h0['test_rmse']:.2f} / {h0['persistence_rmse']:.2f}" if "test_rmse" in h0 else "–",
                   "RMSE +3 h / persistence": f"{h3['test_rmse']:.2f} / {h3['persistence_rmse']:.2f}" if "test_rmse" in h3 else "–",
                   "80 % band hit rate": f"{h0['coverage']:.0%}" if "coverage" in h0 else "–"})
    st.dataframe(pd.DataFrame(rr), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- leakage
with tabs[1]:
    st.subheader("Same data, same algorithm: R² from 0.92 to below zero")
    st.markdown('<div class="note-card">Three things inflate the usual score. <b>Random splits</b> put neighbouring 20-second rows, '
                'which share one hourly lab value, on both sides. <b>% Iron Concentrate</b> comes from the same lab sample as the target. '
                'And <b>310 hours of silica are interpolated</b> between lab results, so the "target" already contains the next answer '
                '(another 375 hours simply repeat a held value). '
                'Remove them and the process sensors alone stop predicting anything.</div>', unsafe_allow_html=True)
    LK["split"] = np.where(LK["description"].str.contains("random"), "Random split", "Split in time (train Mar–Jun, test Jul–Sep)")
    LK["lab"] = LK["setup"] + "  " + LK["description"].str.replace(", random split", "").str.replace(", split in time", "")
    fig = go.Figure()
    for sp, col in [("Random split", C["lab_core_ridge"]), ("Split in time (train Mar–Jun, test Jul–Sep)", C["lab_ridge"])]:
        d = LK[LK.split == sp]
        fig.add_trace(go.Bar(y=d["lab"], x=d["r2"], orientation="h", name=sp, marker_color=col,
                             text=[f"{v:.2f}" for v in d["r2"]], textposition="outside", cliponaxis=False,
                             textfont=dict(color=INK), hovertemplate="%{y}<br>R² %{x:.3f}<extra></extra>"))
    pr2 = LK["persistence_r2"].dropna().iloc[0]
    fig.add_vline(x=pr2, line=dict(color=C["persistence"], width=2, dash="dot"),
                  annotation_text=f"last lab result: R² {pr2:.2f}", annotation_position="top right",
                  annotation_font_color=MUTED)
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    layout(fig, h=380, xaxis=dict(range=[-0.38, 1.08], title="R² on held-out rows"), yaxis=dict(autorange="reversed"),
           barmode="overlay")
    fig.update_traces(marker_line_width=0, width=0.6)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(LK[["setup", "description", "r2", "mae", "n_train", "n_test"]].rename(
        columns={"r2": "R²", "mae": "MAE (pp)", "n_train": "train rows", "n_test": "test rows"}).round(3),
        hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- benchmark
with tabs[2]:
    st.subheader("Out-of-time benchmark, five monthly test blocks (May – 10 Sep)")
    st.markdown('<div class="note-card">Each month is predicted by a model trained only on earlier months, with a purge gap. '
                'Skill is the RMSE reduction against carrying the last lab result forward (0 = no better than that). '
                'Adding process sensors to the lab history makes the forecast <b>worse</b> at every horizon (Diebold–Mariano test: '
                'significant at p &lt; 0.05 at all seven horizons for the full feature set, at five of seven for the nine means).</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=C["persistence"], width=2, dash="dot"))
    fig.add_annotation(x=6, y=0, text="last lab result", showarrow=False, yshift=-10, xanchor="right", font=dict(color=MUTED))
    for m in ["lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]:
        d = BM[BM.model == m].sort_values("k")
        fig.add_trace(go.Scatter(x=d["k"], y=d["rmse_skill"], mode="lines+markers", name=NAMES[m],
                                 line=dict(color=C[m], width=2), marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                                 hovertemplate=NAMES[m] + "<br>+%{x} h: skill %{y:.1%}<extra></extra>"))
    layout(fig, h=420, xaxis=dict(title="hours ahead (0 = this hour, lab result not yet back)", dtick=1, range=[-0.2, 6.2]),
           yaxis=dict(title="RMSE skill vs last lab result", tickformat=".0%"))
    st.plotly_chart(fig, width="stretch")
    cA, cB = st.columns(2)
    with cA:
        st.markdown("**RMSE (percentage points) by horizon**")
        T = BM.pivot(index="k", columns="model", values="rmse")[list(NAMES)].rename(columns=NAMES).round(3)
        T.index = [f"+{k} h" for k in T.index]
        st.dataframe(T, width="stretch")
    with cB:
        st.markdown("**80 % interval: share of hours inside the band**")
        I = pd.DataFrame(D["bench"]["intervals"]).pivot(index="k", columns="model", values="coverage")
        I = I[["persistence", "lab_ridge", "lab_core_ridge"]].rename(columns=NAMES)
        I.index = [f"+{k} h" for k in I.index]
        st.dataframe(I.style.format("{:.0%}"), width="stretch")
        st.caption("Split-conformal intervals, calibrated on the last 21 days before each test month.")

# ----------------------------------------------------------------------------- alarms
with tabs[3]:
    A = D["alarms"]
    st.subheader("Can it warn before the plant goes off-spec?")
    st.markdown(f'<div class="note-card">{A["n_offspec_hours"]} of {A["n_test_hours"]} test hours were above 3.0 % silica, '
                f'in {A["n_onsets"]} separate episodes. Every alarm is tuned to flag 10 % of in-spec hours, so they are compared fairly. '
                f'Once silica is high, the lab history keeps the alarm on. But <b>no model sees an episode coming</b>: '
                f'2–3 hours ahead the best alarm catches about one onset in five, only twice what an alarm firing at random would.</div>',
                unsafe_allow_html=True)
    cA, cB = st.columns(2)
    for col, metric, title in [(cA, "recall_far10", "Share of off-spec hours flagged"),
                               (cB, "onset_recall_far10", "Share of episode starts flagged in advance")]:
        fig = go.Figure()
        for m in ["persistence", "lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]:
            d = AL[AL.model == m].sort_values("k")
            fig.add_trace(go.Scatter(x=d["k"], y=d[metric], mode="lines+markers", name=NAMES[m],
                                     line=dict(color=C[m], width=2, dash="dot" if m == "persistence" else "solid"),
                                     marker=dict(size=7, line=dict(color=SURFACE, width=2)),
                                     hovertemplate=NAMES[m] + "<br>+%{x} h: %{y:.0%}<extra></extra>"))
        fig.add_hline(y=0.10, line=dict(color=MUTED, width=1, dash="dash"), annotation_text="random alarm",
                      annotation_position="bottom left", annotation_font_color=MUTED)
        layout(fig, h=400, title=dict(text=title, font=dict(size=15)), legend=dict(orientation="h", y=-0.25, x=0),
               xaxis=dict(title="hours ahead", dtick=1), yaxis=dict(tickformat=".0%", range=[0, 0.8]))
        col.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- drift
with tabs[4]:
    Dr = D["drift"]
    st.subheader("Why the process sensors don't travel")
    mx = pd.DataFrame(Dr["corr"]).abs().max().max()
    st.markdown(f'<div class="note-card">Inside one month, silica is only weakly related to any sensor (|r| ≤ {mx:.2f}), and every '
                'one of them changes the sign of that relationship at least once between months. Meanwhile the operating window moves: '
                'most variables have a PSI far above 0.25 against March–April. The steadiest signal, <b>more amina with more silica</b> '
                '(positive in six of seven months), is most likely operators adding collector when silica runs high: a reaction, '
                'not a cause a model can use.</div>', unsafe_allow_html=True)
    core = D["meta"]["core_features"]
    cA, cB = st.columns(2)
    Cm = pd.DataFrame(Dr["corr"]).T[core]
    fig = go.Figure(go.Heatmap(z=Cm.values.T, x=[pd.Period(m).strftime("%b") for m in Cm.index], y=[LABELS[c] for c in core],
                               zmin=-0.5, zmax=0.5, colorscale=[[0, "#b52a2b"], [0.25, "#ec8b8c"], [0.5, "#efefef"],
                                                                [0.75, "#84b9f3"], [1, "#1757ac"]],
                               text=np.round(Cm.values.T, 2), texttemplate="%{text:.2f}", textfont=dict(size=11),
                               colorbar=dict(title="r", thickness=10), xgap=2, ygap=2,
                               hovertemplate="%{y}, %{x}: r = %{z:.2f}<extra></extra>"))
    layout(fig, h=420, title=dict(text="Correlation with silica, by month", font=dict(size=15)))
    cA.plotly_chart(fig, width="stretch")
    Pm = pd.DataFrame(Dr["psi_vs_mar_apr"]).T[core]
    fig = go.Figure(go.Heatmap(z=np.minimum(Pm.values.T, 3), x=[pd.Period(m).strftime("%b") for m in Pm.index],
                               y=[LABELS[c] for c in core], zmin=0, zmax=3,
                               colorscale=[[0, "#cce3fd"], [0.33, "#6aabf1"], [0.66, "#2370cd"], [1, "#0e3d7e"]],
                               text=np.round(Pm.values.T, 1), texttemplate="%{text:.1f}", textfont=dict(size=11),
                               colorbar=dict(title="PSI", thickness=10), xgap=2, ygap=2,
                               hovertemplate="%{y}, %{x}: PSI %{text}<extra></extra>"))
    layout(fig, h=420, title=dict(text="Shift vs March–April (PSI, capped at 3)", font=dict(size=15)))
    cB.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- about
with tabs[5]:
    st.subheader("Data, method and limits")
    st.markdown("""
**Data.** *Quality Prediction in a Mining Process* (Kaggle, Eduardo Magalhães Oliveira, CC0): 737,453 rows of 20-second sensor
readings from a reverse cationic flotation plant, March–September 2017, with hourly lab assays of iron and silica in the concentrate.
Cleaning removed 1,171 duplicate rows, 4 frozen hours, a 13-day gap in March, 310 hours whose silica was interpolated and
375 hours that only repeat a held lab value (runs of 3+ identical hourly results, up to 73 hours long).

**Timing.** A lab result for hour *h* is assumed back one hour later. At the end of hour *h* the control room knows the
process data up to *h* and lab results up to *h − 1*. "+0 h" is the nowcast of hour *h*.

**Validation.** Rolling origin: five test blocks (May, June, July, August, 1–10 September), each predicted by a model trained only on
earlier data, with a 12 h + horizon purge gap. Intervals are split-conformal, calibrated on the last 21 days before each block.

**Models.** Ridge regression on five lab-history features (newest result, 6 h and 24 h means, 3 h trend, age). Challengers add nine
process means (ridge) or all 119 hourly process features (gradient boosting); a process-only model is the classic soft sensor.

**Limits.** One plant, six months, an anonymised dataset with no operating notes; the lab delay is an assumption; alarm thresholds at a
fixed false-alarm rate are set on the pooled test predictions, which flatters every model alike. Associations in the drift tab are not causes.

Code, notebooks and tests: see the GitHub repository.
""")
