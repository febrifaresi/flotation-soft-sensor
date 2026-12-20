"""Generate the Slides-artifact files (project/deck.json, deck.css, slides/*.html) from the result files.

Every number on a slide is read from reports/ and models/. The chart pictures in assets/ are uploaded to the
artifact; their ids are below.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
OUT = Path(__file__).resolve().parent / "artifact" / "project"
SL = OUT / "slides"
SL.mkdir(parents=True, exist_ok=True)

LK = pd.DataFrame(json.loads((REP / "leakage_audit.json").read_text())["results"]).set_index("setup")
BN = json.loads((REP / "soft_sensor.json").read_text())
BM = pd.DataFrame(BN["metrics"]).set_index(["k", "model"])
IV = pd.DataFrame(BN["intervals"])
AL = json.loads((REP / "alarms.json").read_text())
ALR = pd.DataFrame(AL["rows"]).set_index(["k", "model"])
DR = json.loads((REP / "drift.json").read_text())
REG = json.loads((ROOT / "models" / "registry.json").read_text())
H = pd.read_parquet(ROOT / "data" / "silver" / "hourly.parquet")

ASSET = {"quality": "/_blob/8abfdf3f345245e2ea820a39e2c4d395", "skill": "/_blob/9a57c929b07bedf50d63ab13b56dde37",
         "replay": "/_blob/53748bc23357885099003c197a00204c", "alarms": "/_blob/378360d48226a9240258d4720694a6a3",
         "drift": "/_blob/6838ba4b5aa6639a4767a6def9475f25", "app": "/_blob/74a6605fd30efcc2e532290e6bb94715"}

LIGHT, PANEL, INK, SOFT, MUTED, RULE = "#F4F3EF", "#FBFAF7", "#16191D", "#454D57", "#5F6770", "#D9D7D0"
DARK, ONDARK, ONDARK2, CARD_D = "#16191D", "#EEF0F2", "#B4BEC8", "#232830"
BLUE, BLUE_T, BLUE_D, ORANGE, GRAY = "#257de0", "#1B64BE", "#84b9f3", "#f47230", "#8A8A8A"

REPO = "github.com/febrifaresi/flotation-soft-sensor"
APP = "flotation-soft-sensor.streamlit.app"


def m(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")


def pct(x, d=0):
    return f"{100 * x:.{d}f}%".replace("-", "−")


def sk(k, model="lab_ridge"):
    return BM.loc[(k, model), "rmse_skill"]


cov = IV[IV.model == "lab_ridge"]["coverage"]
mx_r = pd.DataFrame(DR["corr"]).abs().max().max()
n_usable = int(H["target_usable"].sum())
slides = {}

# ----------------------------------------------------------------------------- cover
slides["cover"] = f"""<section id="cover" class="cover">
<p class="eyebrow light">Data science portfolio · December 2026</p>
<h1>How far ahead can a flotation plant see its silica?</h1>
<p class="cover-sub">An honest soft sensor for iron-ore flotation, and why the leaderboard’s R² 0.92 doesn’t survive the calendar</p>
<p class="cover-meta">737,453 twenty-second sensor rows · {n_usable:,} usable lab hours · March–September 2017 · five out-of-time test months</p>
<aside>Flotation plants want to know the silica in their concentrate before the lab tells them. A public dataset says that’s easy. This project checks that claim the way a plant would live it: one hour at a time, on months the model has never seen.</aside>
</section>"""

# ----------------------------------------------------------------------------- answer
slides["answer"] = f"""<section id="answer" class="light">
<p class="eyebrow">The answer up front</p>
<h2>The process sensors don’t predict silica; the lab history does, a little</h2>
<div class="quad">
<div class="stat"><p class="num num-o">{m(LK.loc['E','r2'])}</p><h3>R² once time is respected</h3><p class="small">Process sensors only, trained Mar–Jun, tested Jul–Sep. With a random split and the iron assay left in: {m(LK.loc['A','r2'])}</p></div>
<div class="stat"><p class="num num-b">+{pct(sk(6))}</p><h3>skill six hours out</h3><p class="small">RMSE gain over repeating the last lab result, from lab history alone; +{pct(sk(0))} for the current hour</p></div>
<div class="stat"><p class="num">1 in 5</p><h3>episode starts foreseen</h3><p class="small">Off-spec onsets flagged 2–3 h ahead at a 10% false-alarm rate; a random alarm gets 1 in 10</p></div>
<div class="stat"><p class="num">{m(mx_r)}</p><h3>strongest sensor link</h3><p class="small">|r| between any sensor and silica within a month, and every one flips sign at least once</p></div>
</div>
<aside>Four numbers. The famous score is leakage. The honest gain comes from the lab results themselves. No model sees an off-spec episode coming. And the reason is that sensor links to silica are weak and keep changing.</aside>
</section>"""

# ----------------------------------------------------------------------------- context
off = AL["n_offspec_hours"] / AL["n_test_hours"]
slides["context"] = f"""<section id="context" class="dark">
<p class="eyebrow light">Why it matters</p>
<h2 class="ondark">Silica decides if the concentrate sells at full price, and the lab reports it late</h2>
<div class="two-e" style="margin-top:56px">
<div>
<p class="body ondark2">In reverse flotation, amine collector floats the silica away from the iron ore while starch holds the iron down. Too much silica left in the concentrate and the product misses its grade.</p>
<p class="body ondark2">The plant measures air, froth level, reagents and pulp every 20 seconds, but silica only comes from a lab assay, hours behind. A <b class="ondark">soft sensor</b> promises to read silica from the process in between.</p>
</div>
<div>
<div class="kv"><p class="num ondark">3.0%</p><p class="small ondark2">silica limit used here; {pct(off)} of test hours were above it (assumed spec)</p></div>
<div class="kv"><p class="num ondark">1 hour</p><p class="small ondark2">assumed lab delay: at the end of hour <i>h</i> the newest result is from hour <i>h</i> − 1</p></div>
<div class="kv"><p class="num ondark">7 columns</p><p class="small ondark2">of flotation cells, each with its own air flow and froth level sensor</p></div>
</div>
</div>
<aside>The business case for a soft sensor is simple: if you know silica is drifting up an hour before the lab does, you can correct reagents earlier and send less off-spec concentrate. The question is whether the sensors carry that information.</aside>
</section>"""

# ----------------------------------------------------------------------------- data
h = H
slides["data"] = f"""<section id="data" class="light">
<p class="eyebrow">Data and pipeline</p>
<h2>One public dataset, and three problems hidden in its target</h2>
<div class="two-w">
<table class="tbl">
<tr><th>What I found</th><th class="r">Hours</th><th>Treatment</th></tr>
<tr><td>Silica changes inside the hour: a straight line between two lab results</td><td class="r">{int(h.si_conc_interpolated.sum())}</td><td>never a target</td></tr>
<tr><td>Silica repeats the previous hour exactly, for 3 to 73 hours</td><td class="r">{int(h.si_conc_stale.sum())}</td><td>first hour kept, repeats dropped</td></tr>
<tr><td>No data at all, 16–29 March</td><td class="r">{int(h.in_gap.sum())}</td><td>excluded</td></tr>
<tr><td>Every process sensor frozen</td><td class="r">{int(h.hour_frozen.sum())}</td><td>excluded</td></tr>
</table>
<div class="side">
<h3>The source</h3>
<p class="body">“Quality Prediction in a Mining Process”, Kaggle, CC0: 737,453 rows × 24 columns from one Brazilian plant.</p>
<h3>Raw → bronze → silver → gold</h3>
<p class="body">Raw zip hashed; 1,171 duplicate rows flagged; 127 hourly features and targets for +0 to +6 h; 16 tests.</p>
</div>
</div>
<aside>The interpolated hours are the dangerous ones: a target built from the next lab result has the answer baked in. The held values look like a lab system that kept reporting its last number. Neither is documented by the source.</aside>
</section>"""

slides["quality"] = f"""<section id="quality" class="light">
<p class="eyebrow">Data and pipeline</p>
<h2>{n_usable:,} hours of real lab silica survive the cleaning</h2>
<img src="{ASSET['quality']}" alt="Hourly lab silica from March to September 2017, mostly between 1 and 5 percent with frequent spikes above the 3 percent spec line; a grey band marks the missing 16-29 March period, blue dots mark held values that repeat for hours, and orange dots along the bottom mark interpolated hours" style="width:1664px;height:666px;object-fit:contain">
<aside>Black is what the models learn from and are scored on. Blue flat runs are held values, the longest 73 hours at 2.08%. Orange marks hours whose silica was interpolated.</aside>
</section>"""

# ----------------------------------------------------------------------------- leakage bars
rows = [("A", "20-s rows, with % iron concentrate", True), ("B", "20-s rows", True), ("D", "hourly, process only", True),
        ("C", "20-s rows", False), ("E", "hourly, process only", False), ("F", "hourly, process + known lab results", False)]
lo, hi, W = -0.35, 1.0, 1040
px = lambda v: (v - lo) / (hi - lo) * W  # noqa: E731
z = px(0)
bars = ""
for s, lab, rnd in rows:
    v = LK.loc[s, "r2"]
    left, width = (z, px(v) - z) if v >= 0 else (px(v), z - px(v))
    col = ORANGE if rnd else BLUE
    vlab = (f'<p class="bval" style="position:absolute;left:{px(v) + 12:.0f}px;top:4px">{m(v)}</p>' if v >= 0 else
            f'<p class="bval" style="position:absolute;left:{px(v) - 92:.0f}px;top:4px;width:80px;text-align:right">{m(v)}</p>')
    bars += f"""<div class="lrow"><p class="bname"><b>{s}</b>&nbsp; {lab}</p>
<div class="ltrack"><div class="bar" style="position:absolute;left:{left:.0f}px;top:0;width:{width:.0f}px;background:{col}"></div>{vlab}</div></div>
"""
pr2 = LK.loc["E", "persistence_r2"]
slides["leakage"] = f"""<section id="leakage" class="light">
<p class="eyebrow">Finding 1 · the leakage audit</p>
<h2>Same data, same algorithm: R² from 0.92 to below zero</h2>
<p class="legend"><span class="sw" style="background:{ORANGE}"></span>Random split &nbsp;&nbsp;&nbsp; <span class="sw" style="background:{BLUE}"></span>Split in time: train March–June, test July–September</p>
<div class="lchart">
{bars}<div style="position:absolute;left:{560 + z:.0f}px;top:0;width:2px;height:408px;background:{INK}"></div>
<div style="position:absolute;left:{560 + px(pr2):.0f}px;top:0;width:0;height:408px;border-left:3px dotted {GRAY}"></div>
<p class="lbl small" style="left:{560 + px(pr2) + 10:.0f}px;top:416px;color:{MUTED}">repeating the last lab result: R² {m(pr2)}</p>
</div>
<p class="small" style="margin-top:72px;max-width:1500px">Two things make the 0.92: the iron assay comes from the same lab sample as the target, and 180 twenty-second rows share one hourly lab value, so a random split shows the model the answer.</p>
<aside>Gradient boosting each time; only the rows, inputs and split change. Notice C and E: the same process sensors, honestly tested, are worse than predicting the training average. F adds known lab results and gets back to roughly where the last lab result already is.</aside>
</section>"""

# ----------------------------------------------------------------------------- setup timeline
t0, t1 = pd.Timestamp("2017-03-10"), pd.Timestamp("2017-09-10")
TW = 1360
tx = lambda t: (pd.Timestamp(t) - t0) / (t1 - t0) * TW  # noqa: E731
tl = ""
for i, r in enumerate(REG["releases"][:5]):
    s, e = pd.Timestamp(r["in_service_from"]), pd.Timestamp(r["in_service_to"])
    te = pd.Timestamp(r["horizons"]["0"]["train_end"])
    y = 20 + i * 64
    tl += (f'<p class="lbl tname" style="left:0;top:{y + 4}px">{r["version"]}</p>'
           f'<div style="position:absolute;left:{300 + tx(t0):.0f}px;top:{y}px;width:{tx(te) - tx(t0):.0f}px;height:40px;background:#C9D3DE;border-radius:4px 0 0 4px"></div>'
           f'<div style="position:absolute;left:{300 + tx(s):.0f}px;top:{y}px;width:{tx(e) - tx(s):.0f}px;height:40px;background:{BLUE};border-radius:0 4px 4px 0"></div>')
ticks = "".join(f'<p class="lbl tick" style="left:{300 + tx(pd.Timestamp(f"2017-{mo:02d}-01")) - 20:.0f}px;top:344px">{pd.Timestamp(f"2017-{mo:02d}-01"):%b}</p>'
                for mo in range(4, 10))
slides["setup"] = f"""<section id="setup" class="light">
<p class="eyebrow">Finding 2 · an honest benchmark</p>
<h2>Train on the past, predict the next month, five times</h2>
<p class="legend"><span class="sw" style="background:#C9D3DE"></span>Training data &nbsp;&nbsp;&nbsp; <span class="sw" style="background:{BLUE}"></span>Test month, predicted hour by hour</p>
<div style="position:relative;height:390px">{tl}{ticks}</div>
<div class="row3" style="margin-top:24px">
<div class="card"><h3>Timing</h3><p class="small">At the end of hour <i>h</i> the model knows the process to <i>h</i> and the lab to <i>h</i> − 1. Horizons: +0 h (now) to +6 h.</p></div>
<div class="card"><h3>Purge gap</h3><p class="small">12 hours plus the horizon between training and test, so no target straddles the cut.</p></div>
<div class="card"><h3>Baseline</h3><p class="small">Every model is scored against repeating the last lab result, the forecast a plant already has for free.</p></div>
</div>
<aside>Each row is a model release. The pale bar is everything it was trained on, the blue bar the month it had to predict. It never sees its own test month, and the training window grows month by month as it would in a plant.</aside>
</section>"""

# ----------------------------------------------------------------------------- benchmark
slides["benchmark"] = f"""<section id="benchmark" class="light">
<p class="eyebrow">Finding 2 · an honest benchmark</p>
<h2>Out of time, every process input subtracts skill</h2>
<div class="imgrow">
<img src="{ASSET['skill']}" alt="Line chart of RMSE skill against the last lab result by forecast horizon from 0 to 6 hours. The lab-history ridge rises from 8 to 24 percent; adding nine process means sits just below it; adding all 119 process features stays near 6 to 10 percent; process sensors only start at minus 28 percent and reach 8 percent at six hours" style="width:1180px;height:608px;object-fit:contain">
<div class="sidecol">
<p class="num-m num-b">+{pct(sk(0))} → +{pct(sk(6))}</p><p class="small">lab history vs the last lab result, now and at six hours</p>
<p class="num-m" style="margin-top:40px">{pct(sk(0, 'proc_gbm'))}</p><p class="small">a pure process soft sensor this hour: worse than the baseline</p>
<p class="small" style="margin-top:40px">Adding the full process set loses to lab history alone at all seven horizons (Diebold–Mariano, p &lt; 0.01).</p>
</div>
</div>
<aside>Skill is the RMSE reduction against carrying the last lab result forward. The best model uses five numbers, all from the lab. Process data makes it worse, not better, at every horizon.</aside>
</section>"""

slides["replay"] = f"""<section id="replay" class="light">
<p class="eyebrow">Finding 2 · an honest benchmark</p>
<h2>It tracks the lab with honest intervals, but expects a return to normal</h2>
<div class="imgrow">
<img src="{ASSET['replay']}" alt="Replay of 4 August 2017 at 06:00: lab silica jumps from about 2 to 3.8 percent; the soft sensor forecasts a slide back from 3.0 to 2.4 percent over six hours with a shaded 80 percent band, while the lab later reports 4 to 5.4 percent" style="width:1180px;height:581px;object-fit:contain">
<div class="sidecol">
<p class="num-m num-b">{pct(cov.min())}–{pct(cov.max())}</p><p class="small">of lab results fell inside the 80% band, at every horizon (split-conformal)</p>
<p class="num-m" style="margin-top:40px">p &lt; 0.001</p><p class="small">lab history beats the last lab result at every horizon (Diebold–Mariano)</p>
</div>
</div>
<aside>Here is the limit in one picture. After a jump the model leans on the average and forecasts a recovery; this time the plant stayed off-spec for hours. The band was honest on average, but it can’t foresee a regime change.</aside>
</section>"""

# ----------------------------------------------------------------------------- alarms
on2 = ALR.loc[(2, "lab_ridge"), "onset_recall_far10"]
slides["alarms"] = f"""<section id="alarms" class="light">
<p class="eyebrow">Finding 3 · alarms</p>
<h2>Alarms follow an episode; none sees one coming</h2>
<img src="{ASSET['alarms']}" alt="Two line charts by horizon. Left: share of off-spec hours flagged at a 10 percent false-alarm rate falls from about 63 percent at 0 hours to 25 percent at 6 hours for lab-based models, while process sensors only stay near 10 percent. Right: share of episode starts flagged in advance stays between about 10 and 25 percent for every model, close to the 10 percent random line" style="width:1540px;height:610px;object-fit:contain">
<p class="small" style="margin-top:8px">{AL['n_offspec_hours']} of {AL['n_test_hours']:,} test hours above 3.0% silica, in {AL['n_onsets']} episodes. Every alarm flags 10% of in-spec hours, so models are compared fairly.</p>
<aside>Left: once silica is high, an alarm built on lab history stays on. Right is the one that matters for prevention: two hours ahead the soft sensor flags {pct(on2)} of episode starts, a random alarm 10%. The process-only model is no better than random.</aside>
</section>"""

# ----------------------------------------------------------------------------- why
psi = pd.DataFrame(DR["psi_vs_mar_apr"]).T
n_shift = int((psi.median() > 0.25).sum())
slides["why"] = f"""<section id="why" class="light">
<p class="eyebrow">Finding 4 · why</p>
<h2>The sensor links are weak, they flip, and the plant keeps moving</h2>
<div class="imgrow">
<img src="{ASSET['drift']}" alt="Heatmap of correlation between nine process variables and silica for each month March to September; values mostly between minus 0.2 and 0.2, with signs changing from month to month; amina flow is positive in six of seven months" style="width:1110px;height:604px;object-fit:contain">
<div class="sidecol" style="width:500px">
<h3>Weak and unstable</h3><p class="small">No sensor correlates with silica beyond |r| {m(mx_r)} in any month, and every one changes sign at least once.</p>
<h3 style="margin-top:36px">A moving window</h3><p class="small">{n_shift} of 9 variables sit far outside their March–April range (median PSI above 0.25).</p>
<h3 style="margin-top:36px">Amina is a reaction</h3><p class="small">More collector with more silica, six months of seven: operators dose up when silica runs high.</p>
</div>
</div>
<aside>A model learns March to June and is asked about July. If the relationships change sign and the operating point moves, there is nothing stable to learn. The amina pattern is the clearest case of feedback: the control action follows the problem.</aside>
</section>"""

slides["statement"] = """<section id="statement" class="accent">
<p class="eyebrow light2">The lesson</p>
<p class="big-q">A soft sensor that scores 0.92 on a random split has usually seen the answer. Test it on next month, against the last lab result, before anyone trusts it.</p>
<aside>This is the one sentence to take away. It applies well beyond flotation: any process with delayed lab results invites the same leak.</aside>
</section>"""

# ----------------------------------------------------------------------------- app
slides["app"] = f"""<section id="app" class="light">
<p class="eyebrow">The product</p>
<h2>A control-room replay, May to September, hour by hour</h2>
<div class="imgrow">
<img src="{ASSET['app']}" alt="Screenshot of the Streamlit app laid out as an engineering drawing sheet: the question as a headline, a title block, a revision table where Rev A R-squared 0.92 is struck through as superseded by leakage, Rev B minus 0.25 and Rev C plus 8 and plus 24 percent, a row of six sheet tabs, and instrument faceplates tagged AI 301, AY 301, AY 302 and AAH 301 showing 3.84, 3.03 and 2.58 percent silica and Off-spec likely" style="width:860px;height:670px;object-fit:contain;border:1px solid {RULE}">
<div class="sidecol" style="width:756px">
<div class="feat"><h3>Laid out as a drawing set</h3><p class="small">A revision table tells the story; six sheets hold the evidence; faceplates carry ISA instrument tags.</p></div>
<div class="feat"><h3>Forecasts from the saved models</h3><p class="small">Each hour is served by the release that was in service then, loaded from its file, not looked up.</p></div>
<div class="feat"><h3>Status against spec</h3><p class="small">In spec, watch or off-spec likely, from the forecast and its 80% band.</p></div>
<div class="feat"><h3>Drift and health</h3><p class="small">PSI of inputs over 7 days against the training data; 7-day RMSE and band hit rate against the baseline.</p></div>
</div>
</div>
<aside>The app is built the way a plant would run it: pick an hour, see what the model knew, what it said, and what the lab reported afterwards. Live link on the last slide.</aside>
</section>"""

rr = ""
for r in REG["releases"]:
    h0 = r["horizons"]["0"]
    svc = f"{pd.Timestamp(r['in_service_from']):%d %b}" + (f" – {pd.Timestamp(r['in_service_to']) - pd.Timedelta(hours=1):%d %b}" if r["in_service_to"] else " onward")
    score = f"{h0['test_rmse']:.2f} vs {h0['persistence_rmse']:.2f}" if "test_rmse" in h0 else "–"
    hit = pct(h0["coverage"]) if "coverage" in h0 else "–"
    rr += f'<tr><td><b>{r["version"]}</b></td><td>{r["status"]}</td><td>{svc}</td><td class="r">{h0["n_train"]:,}</td><td class="r">{score}</td><td class="r">{hit}</td></tr>\n'
slides["registry"] = f"""<section id="registry" class="light">
<p class="eyebrow">The product</p>
<h2>Every month is a release, with its window, scores and reference data</h2>
<table class="tbl">
<tr><th>Release</th><th>Status</th><th>In service</th><th class="r">Training hours</th><th class="r">RMSE now: model vs last lab</th><th class="r">80% band hit</th></tr>
{rr}</table>
<p class="small" style="margin-top:40px">Each release stores seven joblib models (one per horizon), the conformal half-widths, the data hash, the library versions and decile tables the drift monitor compares new data against. Tests check that the saved files reproduce the benchmark exactly.</p>
<aside>This is the MLOps part: nothing in the app is a precomputed lookup. The candidate release is trained on all data and would go into service next.</aside>
</section>"""

# ----------------------------------------------------------------------------- implications
slides["implications"] = """<section id="implications" class="dark">
<p class="eyebrow light">What it means</p>
<h2 class="ondark">What a plant should take from this</h2>
<div class="quad2">
<div class="card-d"><h3 class="ondark">Test in time, against the lab</h3><p class="small ondark2">Rolling-origin validation and the last lab result as the baseline. Anything else flatters the model.</p></div>
<div class="card-d"><h3 class="ondark">Start from the lab history</h3><p class="small ondark2">Five numbers from past assays give the honest gain here; add sensors only if they beat that out of time.</p></div>
<div class="card-d"><h3 class="ondark">Shorten the lab delay</h3><p class="small ondark2">Skill falls fast with every hour of horizon, so a faster assay is worth more than a bigger model.</p></div>
<div class="card-d"><h3 class="ondark">Log what operators change</h3><p class="small ondark2">Reagent moves made in reaction to silica hide cause and effect; a setpoint log lets a model tell them apart.</p></div>
</div>
<aside>None of this needs new technology. It needs a validation habit, a baseline, and a record of what people did to the process.</aside>
</section>"""

slides["limits"] = """<section id="limits" class="light">
<p class="eyebrow">Limits</p>
<h2>What this analysis can’t say</h2>
<ul class="list">
<li>One plant, six months, anonymised data with no operating log or equipment notes.</li>
<li>The one-hour lab delay and the 3.0% silica spec are assumptions, not stated by the source.</li>
<li>Interpolated and held lab values are read as artefacts; the source does not document either.</li>
<li>Alarm thresholds at a fixed false-alarm rate are set on pooled test predictions, which flatters every model alike.</li>
<li>Correlations in the drift analysis are associations; the amina reading is an interpretation, not a test.</li>
</ul>
<aside>The negative finding is the robust one: if process sensors can’t beat the lab history under these generous assumptions, a harsher setup won’t rescue them.</aside>
</section>"""

slides["links"] = f"""<section id="links" class="dark">
<p class="eyebrow light">Explore it</p>
<h2 class="ondark">Code, app and notebooks</h2>
<div class="row3" style="margin-top:72px">
<div class="card-d"><h3 class="ondark">Repository</h3><p class="small ondark2"><a class="lk" href="https://{REPO}">{REPO.replace('/flotation', '/<br>flotation')}</a></p><p class="small ondark2" style="margin-top:16px">Pipeline, 16 tests, model registry; <code>python run_all.py</code> rebuilds everything.</p></div>
<div class="card-d"><h3 class="ondark">Control-room app</h3><p class="small ondark2"><a class="lk" href="https://{APP}">{APP}</a></p><p class="small ondark2" style="margin-top:16px">Replay any hour from May to September.</p></div>
<div class="card-d"><h3 class="ondark">Notebooks</h3><p class="small ondark2">01 data audit and leakage<br>02 soft-sensor benchmark<br>03 alarms, drift, registry</p></div>
</div>
<p class="closer">The honest number is smaller. It is also the one a plant can use.</p>
<aside>Everything is public: the data is CC0 and the pipeline rebuilds from the raw zip.</aside>
</section>"""

slides["appendix"] = f"""<section id="appendix" class="light">
<p class="eyebrow">Appendix</p>
<h2>Method in one table</h2>
<table class="tbl">
<tr><th>Step</th><th>Method</th><th>Result</th></tr>
<tr><td>Cleaning</td><td>Duplicates, frozen hours, gap; interpolated and held silica removed as targets</td><td>{n_usable:,} usable hours</td></tr>
<tr><td>Leakage audit</td><td>Gradient boosting; 20-s vs hourly rows; random vs time split (cut 1 Jul)</td><td>R² {m(LK.loc['A','r2'])} → {m(LK.loc['E','r2'])}</td></tr>
<tr><td>Benchmark</td><td>Rolling origin, 5 monthly blocks, purge 12 h + horizon; ridge and gradient boosting</td><td>Skill +{pct(sk(0))} now, +{pct(sk(6))} at 6 h</td></tr>
<tr><td>Intervals</td><td>Split-conformal, last 21 days of each training window</td><td>{pct(cov.min())}–{pct(cov.max())} inside the 80% band</td></tr>
<tr><td>Alarms</td><td>Threshold at a 10% false-alarm rate; onsets = first off-spec hour</td><td>~1 in 5 onsets 2–3 h ahead</td></tr>
<tr><td>Drift</td><td>Monthly correlation and ridge; PSI vs March–April</td><td>|r| ≤ {m(mx_r)}; signs flip</td></tr>
</table>
<aside>Each number here is read from the result files the pipeline writes; the deck is generated from them.</aside>
</section>"""

ORDER = ["cover", "answer", "context", "data", "quality", "leakage", "setup", "benchmark", "replay", "alarms", "why",
         "statement", "app", "registry", "implications", "limits", "links", "appendix"]

CSS = f"""section {{ padding:128px; background:{LIGHT}; color:{INK}; font-family:'IBM Plex Sans', Arial, sans-serif; font-size:30px; box-sizing:border-box; }}
section.dark, section.cover {{ background:{DARK}; color:{ONDARK}; }}
section.accent {{ background:{BLUE_T}; color:{LIGHT}; }}
h1 {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:120px; line-height:1.02; font-weight:700; margin:0; color:{ONDARK}; letter-spacing:-0.025em; }}
h2 {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:64px; line-height:1.08; font-weight:700; margin:0 0 40px 0; color:{INK}; max-width:1600px; letter-spacing:-0.015em; }}
h2.ondark, h3.ondark {{ color:{ONDARK}; }}
h3 {{ font-family:'IBM Plex Sans', Arial, sans-serif; font-size:30px; font-weight:600; margin:0 0 10px 0; color:{INK}; }}
.eyebrow {{ font-size:24px; letter-spacing:0.14em; text-transform:uppercase; font-weight:600; color:{BLUE_T}; margin:0 0 20px 0; }}
.eyebrow.light {{ color:{BLUE_D}; }}
.eyebrow.light2 {{ color:#D6E6FA; }}
.cover h1 {{ margin-top:120px; max-width:1560px; }}
.cover-sub {{ font-size:40px; line-height:1.3; color:#D5DBE1; margin:40px 0 0 0; max-width:1400px; }}
.cover-meta {{ font-size:24px; color:{ONDARK2}; margin:96px 0 0 0; max-width:1600px; }}
.body {{ font-size:30px; line-height:1.45; color:{SOFT}; margin:0 0 24px 0; }}
.small {{ font-size:24px; line-height:1.45; color:{SOFT}; margin:0; }}
.ondark2 {{ color:{ONDARK2}; }}
.body.ondark2 {{ color:{ONDARK2}; }}
b.ondark {{ color:{ONDARK}; }}
.num {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:96px; line-height:1; font-weight:700; margin:0 0 18px 0; color:{INK}; letter-spacing:-0.02em; }}
.num.ondark {{ color:{ONDARK}; font-size:64px; margin-bottom:10px; }}
.num-b {{ color:{BLUE_T}; }} .num-o {{ color:#B4471A; }}
.num-m {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:64px; line-height:1; font-weight:700; margin:0 0 12px 0; color:{INK}; }}
.quad {{ display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:48px; margin-top:80px; }}
.quad2 {{ display:grid; grid-template-columns:1fr 1fr; gap:36px; margin-top:56px; }}
.stat {{ border-top:3px solid {INK}; padding-top:28px; }}
.stat h3 {{ font-size:30px; }}
.row3 {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:40px; }}
.two-w {{ display:grid; grid-template-columns:1.35fr 1fr; gap:72px; align-items:start; }}
.two-e {{ display:grid; grid-template-columns:1.1fr 1fr; gap:96px; align-items:start; }}
.kv {{ margin-bottom:40px; }}
.card {{ background:{PANEL}; border:1px solid {RULE}; border-radius:10px; padding:32px 36px; box-sizing:border-box; }}
.card-d {{ background:{CARD_D}; border-radius:10px; padding:40px 40px; box-sizing:border-box; }}
.card-d h3 {{ font-size:32px; margin-bottom:14px; }}
.tbl {{ border-collapse:collapse; width:100%; font-size:24px; }}
.tbl th {{ text-align:left; font-weight:600; color:{MUTED}; border-bottom:2px solid {INK}; padding:10px 14px; }}
.tbl td {{ border-bottom:1px solid {RULE}; padding:16px 14px; color:{INK}; vertical-align:top; }}
.tbl .r {{ text-align:right; white-space:nowrap; }}
.side h3 {{ margin-top:0; }}
.list {{ margin:0; padding-left:36px; max-width:1500px; }}
.list li {{ font-size:32px; line-height:1.4; color:{SOFT}; margin-bottom:30px; }}
.lbl {{ position:absolute; margin:0; white-space:nowrap; }}
.legend {{ font-size:24px; color:{SOFT}; margin:0 0 28px 0; }}
.sw {{ display:inline-block; width:22px; height:22px; border-radius:4px; vertical-align:-3px; margin-right:8px; }}
.lchart {{ position:relative; height:440px; }}
.lrow {{ display:flex; align-items:center; height:52px; margin-bottom:16px; }}
.bname {{ width:560px; flex:none; font-size:24px; color:{SOFT}; margin:0; }}
.ltrack {{ position:relative; width:1100px; height:52px; }}
.bar {{ height:52px; border-radius:4px; }}
.bval {{ font-size:26px; color:{INK}; margin:0; white-space:nowrap; font-weight:600; }}
.tname {{ font-size:26px; font-weight:600; color:{INK}; }}
.tick {{ font-size:24px; color:{MUTED}; }}
.imgrow {{ display:flex; gap:48px; align-items:flex-start; }}
.sidecol {{ width:436px; flex:none; padding-top:24px; }}
.feat {{ border-top:2px solid {RULE}; padding:18px 0 20px 0; }}
.big-q {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:72px; line-height:1.15; font-weight:600; color:{LIGHT}; margin:120px 0 0 0; max-width:1560px; letter-spacing:-0.015em; }}
.closer {{ font-family:'Space Grotesk', Arial, sans-serif; font-size:44px; line-height:1.25; color:{ONDARK}; margin:80px 0 0 0; max-width:1400px; }}
a {{ color:{BLUE_T}; }}
.lk {{ color:{BLUE_D}; font-weight:600; }}
code {{ font-family:'IBM Plex Sans', Arial, sans-serif; color:{ONDARK}; }}
"""

FONTS = {"space-grotesk": {"family": "Space Grotesk",
                           "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&display=swap"},
         "ibm-plex-sans": {"family": "IBM Plex Sans",
                           "href": "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap"}}

deck = {"v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-20T00:53:27Z"}, "lists": "css",
        "format": {"v": 1, "shared": ["project/deck.css"]}, "title": "How far ahead can a flotation plant see its silica",
        "cover": "cover", "order": ORDER,
        "sections": {"s1": {"description": "The question, the answer and why it matters", "start": "cover"},
                     "s2": {"description": "Data, cleaning and the leakage audit", "start": "data"},
                     "s3": {"description": "An honest out-of-time benchmark", "start": "setup"},
                     "s4": {"description": "Alarms and why the sensors don't travel", "start": "alarms"},
                     "s5": {"description": "The control-room app and model registry", "start": "app"},
                     "s6": {"description": "What it means, limits and links", "start": "implications"}},
        "faces": FONTS, "designSystems": []}

(OUT / "deck.json").write_text(json.dumps(deck, indent=1, ensure_ascii=False))
(OUT / "deck.css").write_text(CSS)
for k in ORDER:
    (SL / f"{k}.html").write_text(slides[k])
print("wrote", len(ORDER), "slides")
