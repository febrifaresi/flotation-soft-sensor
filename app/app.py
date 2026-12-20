"""Flotation silica soft sensor: control-room replay, laid out as a set of engineering drawing sheets.

Reads the small files in app/data (built by src/export_app_data.py) and the model registry in models/.
Every number shown for May-September 2017 is out-of-time: each hour is predicted by the model release
that was in service then, trained only on earlier data.
"""
import base64
import json
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
DATA, MODELS = HERE / "data", HERE.parent / "models"
REPO = "https://github.com/febrifaresi/flotation-soft-sensor"

# ----------------------------------------------------------------------------- drawing tokens
PAPER = "#EDF1F0"      # drafting film
SHEET = "#F8FAF9"      # inside the frame, chart surface
INK = "#13253A"        # drawing ink (navy)
INK2 = "#3E5163"       # secondary text
LINE = "#A9BAC4"       # construction lines
FAINT = "#D6DFE3"      # grid
# chart series (validated categorical order) and status colours
C = {"lab_ridge": "#257de0", "lab_core_ridge": "#f47230", "lab_proc_gbm": "#00b894", "proc_gbm": "#f2a600",
     "persistence": "#7E8A94"}
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
FONT = "IBM Plex Sans Condensed, Arial Narrow, sans-serif"
NAMES = {"persistence": "Last lab result", "lab_ridge": "Soft sensor (lab history)",
         "lab_core_ridge": "+ 9 process means", "lab_proc_gbm": "+ all 119 process features (GBM)",
         "proc_gbm": "Process sensors only (GBM)"}
LABELS = {"amina_mean": "Amina flow", "starch_mean": "Starch flow", "pulp_ph_mean": "Pulp pH",
          "pulp_density_mean": "Pulp density", "pulp_flow_mean": "Pulp flow", "air_mean_all": "Air flow",
          "level_mean_all": "Column level", "si_feed": "% Silica feed", "fe_feed": "% Iron feed",
          "si_last": "Newest lab silica"}
SPEC = 3.0
SHEETS = ["Control room", "Leakage audit", "Benchmark", "Alarms", "Why sensors fail", "General notes"]

st.set_page_config(page_title="Flotation silica soft sensor", page_icon="⚗️", layout="wide")


@st.cache_data
def font_faces() -> str:
    """IBM Plex (SIL OFL, app/fonts) embedded in the page, so the drawing type never depends on an outside host."""
    faces = [("IBM Plex Sans Condensed", w, "normal", f"ibm-plex-sans-condensed-latin-{w}-normal") for w in (500, 600, 700)]
    faces += [("IBM Plex Sans", 400, "normal", "ibm-plex-sans-latin-400-normal"),
              ("IBM Plex Sans", 400, "italic", "ibm-plex-sans-latin-400-italic"),
              ("IBM Plex Sans", 600, "normal", "ibm-plex-sans-latin-600-normal")]
    css = ""
    for fam, w, style, f in faces:
        b64 = base64.b64encode((HERE / "fonts" / f"{f}.woff2").read_bytes()).decode()
        css += (f"@font-face{{font-family:'{fam}';font-weight:{w};font-style:{style};font-display:swap;"
                f"src:url(data:font/woff2;base64,{b64}) format('woff2');}}\n")
    return css


st.markdown(f"<style>{font_faces()}</style>", unsafe_allow_html=True)
st.markdown(f"""
<style>
:root {{ --ink:{INK}; --ink2:{INK2}; --line:{LINE}; --faint:{FAINT}; --paper:{PAPER}; --sheet:{SHEET}; }}
html, body, .stApp, .stMarkdown, p, li, label, input, textarea {{ font-family:'IBM Plex Sans', system-ui, sans-serif; color:var(--ink); }}
.stApp {{ background:var(--paper);
  background-image:linear-gradient(var(--faint) 1px, transparent 1px), linear-gradient(90deg, var(--faint) 1px, transparent 1px);
  background-size:32px 32px; background-position:-1px -1px; }}
header[data-testid="stHeader"] {{ background:transparent; }}
footer, #MainMenu {{ visibility:hidden; }}
.block-container {{ max-width:1320px; padding:2.2rem 2.4rem 3rem; margin-top:1.4rem; margin-bottom:2rem;
  background:var(--sheet); border:2px solid var(--ink); outline:1px solid var(--ink); outline-offset:6px; }}
h1, h2, h3, h4 {{ font-family:'IBM Plex Sans Condensed', sans-serif !important; color:var(--ink) !important; letter-spacing:0; }}

/* ---- head: question + title block ---- */
.head {{ display:grid; grid-template-columns:minmax(0,1fr) 380px; gap:40px; align-items:start; }}
h1.q {{ font-family:'IBM Plex Sans Condensed', sans-serif !important; font-weight:700 !important; font-size:3.1rem !important; line-height:1.02 !important; margin:0 !important; padding:0 !important; color:var(--ink); max-width:19ch; }}
.head p.a {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:500; font-size:1.6rem; line-height:1.2; margin:.8rem 0 0; color:var(--ink2); }}
.head p.lede {{ font-size:1rem; line-height:1.6; color:var(--ink2); max-width:68ch; margin:1rem 0 0; }}
.tb {{ border:1.5px solid var(--ink); border-collapse:collapse; width:100%; font-size:.86rem; }}
.tb td {{ border:1px solid var(--ink); padding:6px 10px; vertical-align:top; line-height:1.3; }}
.tb td.k {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; color:var(--ink2); width:86px; }}
.tb td.big {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:700; font-size:1.15rem; }}
.tb a {{ color:var(--ink); }}

/* ---- revision table (the hero) ---- */
.rev {{ border-collapse:collapse; width:100%; margin:1.8rem 0 .4rem; font-size:.95rem; }}
.rev th {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; text-align:left; color:var(--ink2);
  border-top:2px solid var(--ink); border-bottom:1px solid var(--ink); padding:7px 12px; font-size:.86rem; }}
.rev td {{ border-bottom:1px solid var(--line); padding:12px 12px; vertical-align:middle; }}
.rev tr:last-child td {{ border-bottom:2px solid var(--ink); }}
.rev .v {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:700; font-size:1.7rem; white-space:nowrap; font-variant-numeric:tabular-nums; }}
.rev tr.old .v {{ text-decoration:line-through; text-decoration-thickness:2px; text-decoration-color:{CRIT}; color:var(--ink2); }}
.rev tr.old td.d, .rev tr.mid td.d {{ color:var(--ink2); }}
.rev tr.mid .v {{ color:var(--ink2); }}
.tri {{ position:relative; display:inline-block; width:36px; height:32px; }}
.tri svg {{ position:absolute; inset:0; }}
.tri b {{ position:absolute; left:0; right:0; bottom:3px; text-align:center; font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:700; font-size:.95rem; color:var(--ink); }}
.st-old {{ color:{CRIT}; font-weight:600; }} .st-mid {{ color:#9a6a00; font-weight:600; }} .st-now {{ color:#0a7a1c; font-weight:600; }}

/* ---- sheet index (navigation) ---- */
div[data-testid="stRadio"] > label[data-testid="stWidgetLabel"] {{ display:none; }}
div[data-testid="stRadio"], div[data-testid="stElementContainer"]:has(div[data-testid="stRadio"]) {{ width:100% !important; }}
div[data-testid="stRadioGroup"] {{ display:grid !important; grid-template-columns:repeat(6, minmax(0,1fr)); gap:0 !important;
  border:2px solid var(--ink); margin:1.6rem 0 1.4rem; counter-reset:sheet; background:var(--sheet); width:100%; }}
div[data-testid="stRadioGroup"] > div {{ margin:0 !important; border-right:1px solid var(--ink); counter-increment:sheet; transition:background-color .15s; display:flex; }}
div[data-testid="stRadioGroup"] > div:last-child {{ border-right:none; }}
div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"] {{ display:block; flex:1; width:100%; margin:0; padding:9px 14px 10px; min-height:58px; cursor:pointer; box-sizing:border-box; }}
div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"]::before {{ content:"Sheet " counter(sheet) " of 6"; display:block;
  font-family:'IBM Plex Sans Condensed', sans-serif; font-size:.78rem; color:var(--ink2); margin-bottom:2px; }}
div[data-testid="stRadioGroup"] label[data-testid="stRadioOption"] p {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; font-size:1.1rem; color:var(--ink); line-height:1.15; margin:0; }}
div[data-testid="stRadioGroup"] > div:hover {{ background:#E3EAEE; }}
div[data-testid="stRadioGroup"] > div[data-selected="true"] {{ background:var(--ink); }}
div[data-testid="stRadioGroup"] > div[data-selected="true"] p,
div[data-testid="stRadioGroup"] > div[data-selected="true"] label::before {{ color:#EEF3F6 !important; }}
div[data-testid="stRadioGroup"] label:has(input:focus-visible) {{ outline:3px solid {C['lab_ridge']}; outline-offset:-3px; }}

/* ---- sheet heading ---- */
.sh {{ display:flex; align-items:baseline; gap:16px; border-bottom:1.5px solid var(--ink); padding-bottom:8px; margin:.4rem 0 1rem; }}
.sh .t {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-size:1.8rem; font-weight:700; line-height:1.1; color:var(--ink); }}
.sh span {{ font-family:'IBM Plex Sans Condensed', sans-serif; color:var(--ink2); font-size:.95rem; }}
.note {{ border:1px solid var(--ink); background:#fff; padding:12px 16px; margin:0 0 1.2rem; font-size:.95rem; line-height:1.55; max-width:980px; color:var(--ink); }}
.note b.n {{ font-family:'IBM Plex Sans Condensed', sans-serif; margin-right:6px; }}
.detail {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; font-size:1.02rem; margin:.6rem 0 .3rem; color:var(--ink); }}
.detail .tag {{ display:inline-block; border:1.5px solid var(--ink); border-radius:50%; width:26px; height:26px; line-height:23px; text-align:center;
  font-size:.82rem; margin-right:8px; }}
div[data-testid="stMarkdownContainer"] p.cap {{ font-size:.85rem; color:var(--ink2); line-height:1.5; margin:.2rem 0 .8rem; max-width:80ch; }}

/* ---- instrument faceplates ---- */
.plates {{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); border:1.5px solid var(--ink); margin:.6rem 0 1.2rem; background:#fff; }}
.plate {{ padding:14px 16px 14px; border-right:1px solid var(--ink); display:grid; grid-template-columns:52px 1fr; gap:4px 12px; align-items:start; }}
.plate:last-child {{ border-right:none; }}
.bub {{ grid-row:span 3; width:50px; height:50px; border:1.5px solid var(--ink); border-radius:50%; box-sizing:border-box;
  display:flex; flex-direction:column; justify-content:center; align-items:stretch;
  font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:700; font-size:.8rem; line-height:1; text-align:center; background:#fff; }}
.bub b {{ border-bottom:1.5px solid var(--ink); padding:0 0 3px; font-weight:700; }} .bub i {{ font-style:normal; padding-top:3px; }}
.plate .lab {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; font-size:.92rem; color:var(--ink2); }}
.plate .val {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:700; font-size:2.3rem; line-height:1; font-variant-numeric:tabular-nums; color:var(--ink); }}
.plate .val small {{ font-size:1.1rem; font-weight:600; margin-left:2px; }}
.plate .sub {{ font-size:.82rem; color:var(--ink2); line-height:1.35; }}
.lamp {{ display:inline-block; width:14px; height:14px; border-radius:50%; border:1.5px solid var(--ink); margin-right:8px; vertical-align:-1px; }}
.plate .stat {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:700; font-size:1.5rem; line-height:1.15; }}

/* ---- schedules (tables) ---- */
.sched {{ border-collapse:collapse; width:100%; font-size:.9rem; background:#fff; border:1.5px solid var(--ink); }}
.sched th {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; text-align:left; border:1px solid var(--ink); padding:6px 10px; background:#E7EDF0; color:var(--ink); }}
.sched td {{ border:1px solid var(--line); padding:6px 10px; font-variant-numeric:tabular-nums; }}
.sched td.r, .sched th.r {{ text-align:right; }}
.sched tr.on td {{ background:#E4EFFB; font-weight:600; }}
.health {{ border:1.5px solid var(--ink); background:#fff; padding:10px 14px; font-size:.88rem; line-height:1.45; margin-top:.4rem; }}
.notes ol {{ padding-left:1.4rem; columns:2 420px; column-gap:64px; }} .notes li {{ break-inside:avoid; }} .notes li {{ margin-bottom:.8rem; line-height:1.6; font-size:.97rem; }}
.notes b {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-size:1.02rem; }}

/* ---- widgets in drawing style ---- */
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-testid="stDateInput"] div[data-baseweb="input"] {{ border-radius:0 !important; border:1.5px solid var(--ink) !important; background:#fff !important; }}
div[data-testid="stWidgetLabel"] p {{ font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; font-size:.95rem; color:var(--ink2); }}
div[data-testid="stPlotlyChart"] {{ border:1px solid var(--ink); background:#fff; padding:4px 0 6px; box-sizing:border-box; overflow:hidden; }}
@media (max-width: 980px) {{
  .head {{ grid-template-columns:1fr; gap:20px; }} .q {{ font-size:2.3rem; }}
  .plates {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} .plate:nth-child(2) {{ border-right:none; }}
  .plate:nth-child(-n+2) {{ border-bottom:1px solid var(--ink); }}
  div[data-testid="stRadioGroup"] {{ grid-template-columns:repeat(3, minmax(0,1fr)); }}
  div[data-testid="stRadioGroup"] > div {{ border-bottom:1px solid var(--ink); }}
  .block-container {{ padding:1.2rem 1rem 2rem; outline:none; }}
}}
@media (max-width: 640px) {{
  .rev tr:first-child {{ display:none; }}
  .rev tr {{ display:grid; grid-template-columns:48px 1fr; border-bottom:1px solid var(--line); padding:10px 0; }}
  .rev tr:last-child {{ border-bottom:2px solid var(--ink); }}
  .rev td {{ border:none !important; padding:2px 8px; }} .rev td:first-child {{ grid-row:span 3; }}
  .rev .v {{ font-size:1.5rem; }}
  .plates {{ grid-template-columns:1fr; }} .plate {{ border-right:none !important; border-bottom:1px solid var(--ink); }}
  .plate:last-child {{ border-bottom:none; }}
  .sh {{ flex-wrap:wrap; gap:4px 12px; }}
  h1.q {{ font-size:2.1rem !important; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; }} }}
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
LK = pd.DataFrame(D["leak"]["results"]).set_index("setup")


def fmt(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")


def pct(x, d=0, sign=False):
    return (f"{100 * x:+.{d}f}%" if sign else f"{100 * x:.{d}f}%").replace("-", "−")


def layout(fig, h=380, **kw):
    legend = kw.pop("legend", dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_layout(height=h, margin=dict(l=12, r=24, t=40, b=12), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      font=dict(family=FONT, color=INK, size=14),
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=INK, font=dict(family=FONT, color=INK, size=13)),
                      legend={**legend, "bgcolor": "rgba(0,0,0,0)", "font": {"size": 13}}, **kw)
    fig.update_xaxes(gridcolor=FAINT, griddash="dot", zeroline=False, linecolor=INK, linewidth=1.2, ticks="outside",
                     tickcolor=INK, ticklen=4)
    fig.update_yaxes(gridcolor=FAINT, griddash="dot", zeroline=False, linecolor=INK, linewidth=1.2, ticks="outside",
                     tickcolor=INK, ticklen=4)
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


def sheet_head(title, sub):
    st.markdown(f'<div class="sh"><div class="t" role="heading" aria-level="2">{title}</div><span>{sub}</span></div>', unsafe_allow_html=True)


def detail(tag, text):
    st.markdown(f'<div class="detail"><span class="tag">{tag}</span>{text}</div>', unsafe_allow_html=True)


def note(html):
    st.markdown(f'<div class="note"><b class="n">Note.</b>{html}</div>', unsafe_allow_html=True)


def schedule(df, right=(), highlight=None):
    head = "".join(f'<th class="{"r" if c in right else ""}">{escape(str(c))}</th>' for c in df.columns)
    rows = ""
    for i, (_, r) in enumerate(df.iterrows()):
        cls = ' class="on"' if highlight is not None and i == highlight else ""
        rows += f"<tr{cls}>" + "".join(f'<td class="{"r" if c in right else ""}">{escape(str(r[c]))}</td>' for c in df.columns) + "</tr>"
    st.markdown(f'<table class="sched"><tr>{head}</tr>{rows}</table>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- head: question, title block, revisions
TRI = '<svg viewBox="0 0 36 32" width="36" height="32" aria-hidden="true"><path d="M18 2 L34 30 L2 30 Z" fill="#fff" stroke="#13253A" stroke-width="1.8" stroke-linejoin="round"/></svg>'
k0 = BM[BM.k == 0].set_index("model")
k6 = BM[BM.k == 6].set_index("model")
st.markdown(f"""
<div class="head">
 <div>
  <h1 class="q">How far ahead can a flotation plant see its silica?</h1>
  <p class="a">A few hours, and mostly from the lab.</p>
  <p class="lede">The public dataset behind this app is usually scored with random splits, which let a model see the answer.
  Tested the way a plant lives it, one hour at a time on months it has never seen, the process sensors lose to simply
  repeating the last lab result. The revision table below is the whole story; the sheets that follow are the evidence.</p>
 </div>
 <table class="tb">
  <tr><td class="k">Project</td><td class="big">Flotation silica soft sensor</td></tr>
  <tr><td class="k">Plant</td><td>Reverse cationic iron-ore flotation, Brazil (public Kaggle data, CC0)</td></tr>
  <tr><td class="k">Data</td><td>737,453 twenty-second rows, March–September 2017; 4,092 plant hours</td></tr>
  <tr><td class="k">Spec</td><td>3.0 % silica in concentrate (assumed); lab delay 1 h (assumed)</td></tr>
  <tr><td class="k">Revision</td><td>C, 20 Dec 2026</td></tr>
  <tr><td class="k">Source</td><td><a href="{REPO}" target="_blank">github.com/febrifaresi/flotation-soft-sensor</a></td></tr>
 </table>
</div>
<table class="rev">
 <tr><th style="width:56px">Rev</th><th>What was claimed and how it was tested</th><th>Score</th><th>Status</th></tr>
 <tr class="old"><td><span class="tri" aria-label="Revision A">{TRI}<b>A</b></span></td><td class="d">20-second rows split at random, with the iron assay as an input (the usual Kaggle setup)</td>
   <td class="v">R² {fmt(LK.loc['A','r2'])}</td><td class="st-old">Superseded: leakage</td></tr>
 <tr class="mid"><td><span class="tri" aria-label="Revision B">{TRI}<b>B</b></span></td><td class="d">Process sensors only, trained March–June and tested on July–September</td>
   <td class="v">R² {fmt(LK.loc['E','r2'])}</td><td class="st-mid">Worse than the last lab result (R² {fmt(LK.loc['E','persistence_r2'])})</td></tr>
 <tr><td><span class="tri" aria-label="Revision C">{TRI}<b>C</b></span></td><td class="d">Ridge on the lab history, rolling origin over five months, against the last lab result</td>
   <td class="v">{pct(k0.loc['lab_ridge','rmse_skill'], sign=True)} / {pct(k6.loc['lab_ridge','rmse_skill'], sign=True)}</td>
   <td class="st-now">Current: RMSE skill now / six hours ahead</td></tr>
</table>
""", unsafe_allow_html=True)

sheet = st.radio("Sheet", SHEETS, horizontal=True, key="sheet", label_visibility="collapsed")

# ----------------------------------------------------------------------------- sheet 1: control room
if sheet == SHEETS[0]:
    sheet_head("Control room", "replay any hour from 1 May to 9 September 2017")
    test_hours = P[P.k == 0]["hour"].sort_values()
    lo, hi = test_hours.min(), test_hours.max()
    c1, c2, c3 = st.columns([1.1, 1, 1.3])
    day = c1.date_input("Replay day", value=pd.Timestamp("2017-08-04").date(), min_value=lo.date(), max_value=hi.date())
    hours_today = [t.hour for t in H.index[H.index.normalize() == pd.Timestamp(day)]]
    if not hours_today:
        st.markdown('<div class="note"><b class="n">No data.</b>The plant has no usable hours on this day. Pick another day.</div>',
                    unsafe_allow_html=True)
        st.stop()
    hr = c2.selectbox("End of hour", hours_today, index=hours_today.index(6) if 6 in hours_today else 0,
                      format_func=lambda h: f"{h:02d}:00–{h:02d}:59")
    c3.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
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
    p0, q0, p3, q3 = fc.loc[0, "p"], fc.loc[0, "q"], fc.loc[3, "p"], fc.loc[3, "q"]
    if p0 > SPEC:
        status, scol, snote = "Off-spec likely", CRIT, "Nowcast above 3.0 %. Check collector and depressant dosage."
    elif fc["p"].add(fc["q"]).max() > SPEC:
        status, scol, snote = "Watch", WARN, "The upper 80 % bound crosses 3.0 % within six hours."
    else:
        status, scol, snote = "In spec", GOOD, "The whole six-hour band stays below 3.0 %."

    def plate(tag, num, label, value, sub):
        return (f'<div class="plate"><div class="bub" title="ISA tag {tag} {num}"><b>{tag}</b><i>{num}</i></div>'
                f'<div class="lab">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>')

    st.markdown('<div class="plates">' +
                plate("AI", "301", "Silica, newest lab result", f"{si_last:.2f}<small>%</small>",
                      f"Sample from {age + 1} h ago; the lab runs an hour behind.") +
                plate("AY", "301", "Silica, soft sensor now", f"{p0:.2f}<small>%</small>",
                      f"80 % band {max(p0 - q0, 0):.2f} to {p0 + q0:.2f}") +
                plate("AY", "302", "Silica, soft sensor +3 h", f"{p3:.2f}<small>%</small>",
                      f"80 % band {max(p3 - q3, 0):.2f} to {p3 + q3:.2f}") +
                f'<div class="plate"><div class="bub" title="ISA tag AAH 301: analyzer alarm, high"><b>AAH</b><i>301</i></div>'
                f'<div class="lab">Silica against 3.0 % spec</div>'
                f'<div class="stat"><span class="lamp" style="background:{scol}"></span>{status}</div>'
                f'<div class="sub">{snote}</div></div>' + '</div>', unsafe_allow_html=True)

    left, right = st.columns([1.65, 1], gap="large")
    with left:
        detail("A", f"Forecast from the end of hour {hr:02d}, release {rel['version']}")
        past = H.loc[t - pd.Timedelta(hours=36): t - pd.Timedelta(hours=1), "y_0"]
        fig = go.Figure()
        top = max(6, fc["p"].add(fc["q"]).max() + 0.3)
        fig.add_hrect(y0=SPEC, y1=top, fillcolor=CRIT, opacity=0.05, line_width=0)
        fig.add_hline(y=SPEC, line=dict(color=CRIT, width=1.5, dash="dash"),
                      annotation_text="spec 3.0 %", annotation_position="top left", annotation_font_color=CRIT)
        fig.add_trace(go.Scatter(x=past.index, y=past.values, mode="lines+markers", name="Lab result, known",
                                 line=dict(color=INK, width=2), marker=dict(size=7, color=INK, line=dict(color="#fff", width=2)),
                                 hovertemplate="%{x|%d %b %H:00}<br>lab silica %{y:.2f}%<extra></extra>"))
        band_x = list(fc["target"]) + list(fc["target"][::-1])
        band_y = list(fc["p"] + fc["q"]) + list((fc["p"] - fc["q"]).clip(lower=0)[::-1])
        fig.add_trace(go.Scatter(x=band_x, y=band_y, fill="toself", fillcolor="rgba(37,125,224,0.15)", mode="lines",
                                 line=dict(width=0), name="80 % band", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc["target"], y=fc["p"], mode="lines+markers", name="Soft sensor",
                                 line=dict(color=C["lab_ridge"], width=2.5),
                                 marker=dict(size=8, color=C["lab_ridge"], line=dict(color="#fff", width=2)),
                                 customdata=np.c_[fc["k"], fc["p"] - fc["q"], fc["p"] + fc["q"]],
                                 hovertemplate="+%{customdata[0]} h, %{x|%d %b %H:00}<br>forecast %{y:.2f}% "
                                               "(%{customdata[1]:.2f} to %{customdata[2]:.2f})<extra></extra>"))
        fig.add_trace(go.Scatter(x=fc["target"], y=[si_last] * 7, mode="lines", name="Last lab result, carried forward",
                                 line=dict(color=C["persistence"], width=2, dash="dot"), hoverinfo="skip"))
        if reveal:
            fut = H["y_0"].reindex(fc["target"])
            fig.add_trace(go.Scatter(x=fut.index, y=fut.values, mode="markers", name="What the lab reported",
                                     marker=dict(size=10, symbol="diamond-open", color=INK, line=dict(width=2)),
                                     hovertemplate="%{x|%d %b %H:00}<br>actual %{y:.2f}%<extra></extra>"))
        fig.add_vline(x=t, line=dict(color=INK, width=1))
        fig.add_annotation(x=t, y=1.0, yref="paper", text="now", showarrow=False, xanchor="left", xshift=4,
                           font=dict(color=INK2, size=13))
        layout(fig, h=430, yaxis_title="% silica in concentrate")
        st.plotly_chart(fig, width="stretch")
        st.markdown(f'<p class="cap">Computed live from the saved model files of release {rel["version"]}, '
                    f'trained only on data before {pd.Timestamp(REG["releases"][REL.index[REL.version == rel["version"]][0]]["horizons"]["0"]["train_end"]):%d %b %Y}.</p>',
                    unsafe_allow_html=True)
    with right:
        detail("B", "Drift: last 7 days against the training data")
        ref = next(r for r in REG["releases"] if r["version"] == rel["version"])["reference"]["deciles"]
        win = H.loc[t - pd.Timedelta(hours=167): t]
        ps = pd.Series({c: psi(ref[c], win[c]) for c in ref}).dropna().sort_values()
        colors = [GOOD if v < 0.1 else WARN if v < 0.25 else CRIT for v in ps.values]
        band = ["stable" if v < 0.1 else "watch" if v < 0.25 else "shifted" for v in ps.values]
        f2 = go.Figure(go.Bar(x=ps.values, y=[LABELS[c] for c in ps.index], orientation="h", marker_color=colors,
                              text=[f"{v:.2f} {b}" for v, b in zip(ps.values, band)], textposition="outside",
                              textfont=dict(color=INK, size=12), cliponaxis=False,
                              hovertemplate="%{y}: PSI %{x:.2f}<extra></extra>"))
        for v in (0.1, 0.25):
            f2.add_vline(x=v, line=dict(color=INK2, width=1, dash="dot"))
        layout(f2, h=392, xaxis_title="population stability index", showlegend=False,
               xaxis=dict(range=[0, max(1.0, ps.max() * 1.4)]))
        f2.update_traces(marker_line_width=0)
        st.plotly_chart(f2, width="stretch")
        hist = P[(P.k == 0) & (P.hour >= t - pd.Timedelta(hours=168)) & (P.hour < t)]
        if len(hist) >= 24:
            e, pe = hist["y"] - hist["lab_ridge"], hist["y"] - hist["persistence"]
            hit = (e.abs() <= hist["lab_ridge_q"]).mean()
            rm, prm = float(np.sqrt((e ** 2).mean())), float(np.sqrt((pe ** 2).mean()))
            ok = hit >= 0.7 and rm <= prm
            st.markdown(f'<div class="health"><span class="lamp" style="background:{GOOD if ok else WARN}"></span>'
                        f'<b>Model health, last 7 days: {"healthy" if ok else "check"}.</b> Nowcast RMSE {rm:.2f} against '
                        f'{prm:.2f} for the last lab result; {hit:.0%} of {len(hist)} lab results inside the 80 % band.</div>',
                        unsafe_allow_html=True)
        st.markdown('<p class="cap">PSI under 0.10 is stable, 0.10 to 0.25 worth watching, above 0.25 shifted. '
                    'Feed grade moves in steps, so it nearly always reads as shifted. The soft sensor reads only the lab '
                    'history, so process drift does not break it.</p>', unsafe_allow_html=True)

    detail("C", "Model registry: one release per month")
    rr = []
    for r in REG["releases"]:
        h0, h3 = r["horizons"]["0"], r["horizons"]["3"]
        rr.append({"Release": r["version"], "Status": "in service" if r["version"] == rel["version"] else r["status"],
                   "In service": f"{pd.Timestamp(r['in_service_from']):%d %b}" + (f" to {pd.Timestamp(r['in_service_to']) - pd.Timedelta(hours=1):%d %b}" if r["in_service_to"] else " onward"),
                   "Training hours": f"{h0['n_train']:,}",
                   "RMSE now, model / last lab": f"{h0['test_rmse']:.2f} / {h0['persistence_rmse']:.2f}" if "test_rmse" in h0 else "not yet tested",
                   "RMSE +3 h, model / last lab": f"{h3['test_rmse']:.2f} / {h3['persistence_rmse']:.2f}" if "test_rmse" in h3 else "not yet tested",
                   "80 % band hit": f"{h0['coverage']:.0%}" if "coverage" in h0 else "not yet tested"})
    RR = pd.DataFrame(rr)
    schedule(RR, right=("Training hours", "RMSE now, model / last lab", "RMSE +3 h, model / last lab", "80 % band hit"),
             highlight=int(RR.index[RR.Release == rel["version"]][0]))

# ----------------------------------------------------------------------------- sheet 2: leakage
elif sheet == SHEETS[1]:
    sheet_head("Leakage audit", "same data, same algorithm, six ways of scoring it")
    note('Three things inflate the usual score. <b>Random splits</b> put neighbouring 20-second rows, which share one '
         'hourly lab value, on both sides. <b>% Iron Concentrate</b> comes from the same lab sample as the target. And '
         '<b>310 hours of silica are interpolated</b> between lab results, so the target already contains the next answer; '
         'another 375 hours simply repeat a held value. Remove them and the process sensors stop predicting anything.')
    L = LK.reset_index()
    L["split"] = np.where(L["description"].str.contains("random"), "Random split", "Split in time: train March–June, test July–September")
    L["lab"] = L["setup"] + "  " + L["description"].str.replace(", random split", "").str.replace(", split in time", "")
    detail("A", "R² on held-out rows")
    fig = go.Figure()
    for sp, col in [("Random split", C["lab_core_ridge"]), ("Split in time: train March–June, test July–September", C["lab_ridge"])]:
        d = L[L.split == sp]
        fig.add_trace(go.Bar(y=d["lab"], x=d["r2"], orientation="h", name=sp, marker_color=col,
                             text=[fmt(v) for v in d["r2"]], textposition="outside", cliponaxis=False,
                             textfont=dict(color=INK, size=14), hovertemplate="%{y}<br>R² %{x:.3f}<extra></extra>"))
    pr2 = L["persistence_r2"].dropna().iloc[0]
    fig.add_vline(x=pr2, line=dict(color=C["persistence"], width=2, dash="dot"))
    fig.add_annotation(x=pr2, y=1.0, yref="paper", yanchor="bottom", xanchor="left", xshift=4, showarrow=False,
                       text=f"last lab result, R² {fmt(pr2)}", font=dict(color=INK2, size=13))
    fig.add_vline(x=0, line=dict(color=INK, width=1.2))
    layout(fig, h=430, xaxis=dict(range=[-0.38, 1.08], title="R²"), yaxis=dict(autorange="reversed"), barmode="overlay",
           legend=dict(orientation="h", y=-0.22, x=0))
    fig.update_traces(marker_line_width=0, width=0.6)
    st.plotly_chart(fig, width="stretch")
    detail("B", "Schedule of setups")
    T = L[["setup", "description", "r2", "mae", "n_train", "n_test"]].copy()
    T["r2"], T["mae"] = T["r2"].map(lambda v: fmt(v, 3)), T["mae"].map(lambda v: fmt(v, 3))
    T["n_train"], T["n_test"] = T["n_train"].map("{:,}".format), T["n_test"].map("{:,}".format)
    T.columns = ["Setup", "Description", "R²", "MAE (pp)", "Train rows", "Test rows"]
    schedule(T, right=("R²", "MAE (pp)", "Train rows", "Test rows"))

# ----------------------------------------------------------------------------- sheet 3: benchmark
elif sheet == SHEETS[2]:
    sheet_head("Benchmark", "five monthly test blocks, May to 10 September, each predicted from earlier data only")
    note('Skill is the RMSE reduction against carrying the last lab result forward; zero means no better than that. '
         'Adding process sensors to the lab history makes the forecast <b>worse</b> at every horizon (Diebold–Mariano test: '
         'significant at p &lt; 0.05 at all seven horizons for the full feature set, at five of seven for the nine means).')
    detail("A", "RMSE skill against the last lab result, by horizon")
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=C["persistence"], width=2, dash="dot"))
    fig.add_annotation(x=6, y=0, text="last lab result", showarrow=False, yshift=-12, xanchor="right", font=dict(color=INK2))
    for m in ["lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]:
        d = BM[BM.model == m].sort_values("k")
        fig.add_trace(go.Scatter(x=d["k"], y=d["rmse_skill"], mode="lines+markers", name=NAMES[m],
                                 line=dict(color=C[m], width=2.2), marker=dict(size=8, line=dict(color="#fff", width=2)),
                                 hovertemplate=NAMES[m] + "<br>+%{x} h: skill %{y:.1%}<extra></extra>"))
    layout(fig, h=430, xaxis=dict(title="hours ahead (0 = this hour, lab result not yet back)", dtick=1, range=[-0.2, 6.2]),
           yaxis=dict(title="RMSE skill", tickformat=".0%"))
    st.plotly_chart(fig, width="stretch")
    cA, cB = st.columns(2, gap="large")
    with cA:
        detail("B", "RMSE by horizon, percentage points")
        T = BM.pivot(index="k", columns="model", values="rmse")[list(NAMES)]
        T = T.map(lambda v: f"{v:.3f}").rename(columns=NAMES)
        T.insert(0, "Horizon", [f"+{k} h" for k in T.index])
        schedule(T, right=tuple(NAMES.values()))
    with cB:
        detail("C", "Share of lab results inside the 80 % band")
        I = pd.DataFrame(D["bench"]["intervals"]).pivot(index="k", columns="model", values="coverage")
        I = I[["persistence", "lab_ridge", "lab_core_ridge"]].map(lambda v: f"{v:.0%}").rename(columns=NAMES)
        I.insert(0, "Horizon", [f"+{k} h" for k in I.index])
        schedule(I, right=(NAMES["persistence"], NAMES["lab_ridge"], NAMES["lab_core_ridge"]))
        st.markdown('<p class="cap">Split-conformal intervals, calibrated on the last 21 days before each test month.</p>',
                    unsafe_allow_html=True)

# ----------------------------------------------------------------------------- sheet 4: alarms
elif sheet == SHEETS[3]:
    A = D["alarms"]
    sheet_head("Alarms", "can the plant be warned before silica goes off-spec?")
    note(f'{A["n_offspec_hours"]} of {A["n_test_hours"]:,} test hours were above 3.0 % silica, in {A["n_onsets"]} separate '
         'episodes. Every alarm is tuned to flag 10 % of in-spec hours, so they are compared fairly. Once silica is high, '
         'the lab history keeps the alarm on. But <b>no model sees an episode coming</b>: two to three hours ahead the best '
         'alarm catches about one start in five, only twice what an alarm firing at random would.')
    cA, cB = st.columns(2, gap="large")
    for col, metric, tag, title in [(cA, "recall_far10", "A", "Off-spec hours flagged"),
                                    (cB, "onset_recall_far10", "B", "Episode starts flagged in advance")]:
        with col:
            detail(tag, title)
            fig = go.Figure()
            for m in ["persistence", "lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]:
                d = AL[AL.model == m].sort_values("k")
                fig.add_trace(go.Scatter(x=d["k"], y=d[metric], mode="lines+markers", name=NAMES[m],
                                         line=dict(color=C[m], width=2, dash="dot" if m == "persistence" else "solid"),
                                         marker=dict(size=7, line=dict(color="#fff", width=2)),
                                         hovertemplate=NAMES[m] + "<br>+%{x} h: %{y:.0%}<extra></extra>"))
            fig.add_hline(y=0.10, line=dict(color=INK2, width=1, dash="dash"), annotation_text="random alarm",
                          annotation_position="bottom left", annotation_font_color=INK2)
            layout(fig, h=440, legend=dict(orientation="h", y=-0.28, x=0),
                   xaxis=dict(title="hours ahead", dtick=1), yaxis=dict(tickformat=".0%", range=[0, 0.8]))
            st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- sheet 5: drift
elif sheet == SHEETS[4]:
    Dr = D["drift"]
    sheet_head("Why sensors fail", "weak links that flip sign, in a plant that keeps moving")
    mx = pd.DataFrame(Dr["corr"]).abs().max().max()
    note(f'Inside one month, silica is only weakly related to any sensor (|r| ≤ {mx:.2f}), and every one of them changes '
         'the sign of that relationship at least once between months. Meanwhile the operating window moves: most variables '
         'have a PSI far above 0.25 against March–April. The steadiest signal, <b>more amina with more silica</b> (positive '
         'in six of seven months), is most likely operators adding collector when silica runs high: a reaction, not a cause.')
    core = D["meta"]["core_features"]
    cA, cB = st.columns(2, gap="large")
    Cm = pd.DataFrame(Dr["corr"]).T[core]
    months = [pd.Period(m).strftime("%b") for m in Cm.index]
    with cA:
        detail("A", "Correlation with silica, by month")
        fig = go.Figure(go.Heatmap(z=Cm.values.T, x=months, y=[LABELS[c] for c in core], zmin=-0.5, zmax=0.5,
                                   colorscale=[[0, "#b52a2b"], [0.25, "#ec8b8c"], [0.5, "#efefef"], [0.75, "#84b9f3"], [1, "#1757ac"]],
                                   text=np.round(Cm.values.T, 2), texttemplate="%{text:.2f}", textfont=dict(size=12),
                                   colorbar=dict(title="r", thickness=10, outlinewidth=0), xgap=2, ygap=2,
                                   hovertemplate="%{y}, %{x}: r = %{z:.2f}<extra></extra>"))
        layout(fig, h=440)
        st.plotly_chart(fig, width="stretch")
    with cB:
        detail("B", "Shift against March–April (PSI, capped at 3)")
        Pm = pd.DataFrame(Dr["psi_vs_mar_apr"]).T[core]
        fig = go.Figure(go.Heatmap(z=np.minimum(Pm.values.T, 3), x=[pd.Period(m).strftime("%b") for m in Pm.index],
                                   y=[LABELS[c] for c in core], zmin=0, zmax=3,
                                   colorscale=[[0, "#cce3fd"], [0.33, "#6aabf1"], [0.66, "#2370cd"], [1, "#0e3d7e"]],
                                   text=np.round(Pm.values.T, 1), texttemplate="%{text:.1f}", textfont=dict(size=12),
                                   colorbar=dict(title="PSI", thickness=10, outlinewidth=0), xgap=2, ygap=2,
                                   hovertemplate="%{y}, %{x}: PSI %{text}<extra></extra>"))
        layout(fig, h=440)
        st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- sheet 6: notes
else:
    sheet_head("General notes", "data, method and limits")
    st.markdown(f"""<div class="notes"><ol>
<li><b>Data.</b> <i>Quality Prediction in a Mining Process</i> (Kaggle, Eduardo Magalhães Oliveira, CC0): 737,453 rows of
20-second sensor readings from a reverse cationic flotation plant, March–September 2017, with hourly lab assays of iron and
silica in the concentrate.</li>
<li><b>Cleaning.</b> Removed 1,171 duplicate rows, 4 frozen hours, a 13-day gap in March, 310 hours whose silica was interpolated
and 375 hours that only repeat a held lab value (runs of three or more identical hourly results, up to 73 hours long).</li>
<li><b>Timing.</b> A lab result for hour <i>h</i> is assumed back one hour later. At the end of hour <i>h</i> the control room
knows the process data up to <i>h</i> and lab results up to <i>h</i> − 1. "+0 h" is the nowcast of hour <i>h</i>.</li>
<li><b>Validation.</b> Rolling origin: five test blocks (May, June, July, August, 1–10 September), each predicted by a model
trained only on earlier data, with a purge gap of 12 hours plus the horizon. Intervals are split-conformal, calibrated on the
last 21 days before each block.</li>
<li><b>Models.</b> Ridge regression on five lab-history features (newest result, 6 h and 24 h means, 3 h trend, age). Challengers
add nine process means (ridge) or all 119 hourly process features (gradient boosting); a process-only model is the classic soft sensor.</li>
<li><b>Instrument tags.</b> Faceplates on sheet 1 use ISA-style tags: AI 301 is the lab silica analysis, AY 301 and AY 302 are the
soft sensor's computed values, AAH 301 is the high-silica alarm.</li>
<li><b>Limits.</b> One plant, six months, anonymised data with no operating log. The lab delay and the 3.0 % spec are assumptions.
Alarm thresholds at a fixed false-alarm rate are set on the pooled test predictions, which flatters every model alike.
Correlations on sheet 5 are associations, not causes.</li>
<li><b>Source.</b> Code, notebooks, tests and the model registry: <a href="{REPO}" target="_blank">github.com/febrifaresi/flotation-soft-sensor</a>.</li>
</ol></div>""", unsafe_allow_html=True)
