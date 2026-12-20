"""Static figures for the README, notebooks and deck (reports/figures)."""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import FIGURES, GOLD, MODELS, REPORTS, SILVER, SPEC_SILICA  # noqa: E402
from soft_sensor import CORE, load  # noqa: E402

INK, MUTED, RULE = "#191919", "#5E5E5E", "#E2E1DC"
C = {"lab_ridge": "#257de0", "lab_core_ridge": "#f47230", "lab_proc_gbm": "#00b894", "proc_gbm": "#f2a600",
     "persistence": "#8A8A8A"}
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
NAMES = {"persistence": "Last lab result", "lab_ridge": "Soft sensor (lab history)",
         "lab_core_ridge": "+ 9 process means", "lab_proc_gbm": "+ all 119 process features (GBM)",
         "proc_gbm": "Process sensors only (GBM)"}
LABELS = {"amina_mean": "Amina flow", "starch_mean": "Starch flow", "pulp_ph_mean": "Pulp pH",
          "pulp_density_mean": "Pulp density", "pulp_flow_mean": "Pulp flow", "air_mean_all": "Air flow",
          "level_mean_all": "Column level", "si_feed": "% Silica feed", "fe_feed": "% Iron feed"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": RULE, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": RULE,
                     "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12.5, "axes.titlelocation": "left",
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})


def _save(fig, name):
    fig.savefig(FIGURES / name, facecolor="white")
    plt.close(fig)


def data_quality():
    h = pd.read_parquet(SILVER / "hourly.parquet")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ok = h[h.target_usable]
    ax.plot(h["hour"], h["si_conc"].where(h["target_usable"]), color=INK, lw=0.7, label="lab result used")
    for flag, col, lab in [("si_conc_interpolated", C["lab_core_ridge"], "interpolated between lab results"),
                           ("si_conc_stale", C["lab_ridge"], "same value held for 3+ hours")]:
        d = h[h[flag]]
        vals = d["si_conc"] if flag == "si_conc_stale" else h.set_index("hour")["si_conc"].reindex(d["hour"]).values
        ax.scatter(d["hour"], vals if flag == "si_conc_stale" else np.full(len(d), 0.45), s=6, color=col, label=f"{lab} ({len(d)} h)")
    gap = h[h.in_gap]
    ax.axvspan(gap["hour"].min(), gap["hour"].max(), color=RULE, alpha=0.9, lw=0)
    ax.text(gap["hour"].min(), 5.6, f" no data ({len(gap)} h)", color=MUTED, fontsize=9, va="top")
    ax.axhline(SPEC_SILICA, color=CRIT, lw=1, ls="--")
    ax.text(gap["hour"].min(), SPEC_SILICA + 0.08, " spec 3.0 %", color=CRIT, fontsize=9)
    ax.text(gap["hour"].max(), 0.6, " interpolated hours, marked at the bottom", color=C["lab_core_ridge"], fontsize=8.5)
    ax.set_ylim(0, 6)
    ax.set_ylabel("% silica in concentrate")
    ax.set_title(f"Hourly lab silica, Mar–Sep 2017: {len(ok):,} usable hours after cleaning")
    ax.legend(loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.12), markerscale=2)
    _save(fig, "fig1_data_quality.png")


def leakage():
    L = pd.DataFrame(json.loads((REPORTS / "leakage_audit.json").read_text())["results"])
    L["random"] = L["description"].str.contains("random")
    L["lab"] = L["setup"] + "  " + L["description"].str.replace(", random split", "").str.replace(", split in time", "")
    L = pd.concat([L[L.random], L[~L.random]])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(L))[::-1]
    cols = [C["lab_core_ridge"] if r else C["lab_ridge"] for r in L["random"]]
    ax.barh(y, L["r2"], color=cols, height=0.62)
    for yi, v in zip(y, L["r2"]):
        ax.text(v + (0.015 if v >= 0 else -0.015), yi, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", color=INK, fontsize=10)
    pr2 = L["persistence_r2"].dropna().iloc[0]
    ax.axvline(pr2, color=C["persistence"], ls=":", lw=2)
    ax.text(pr2 + 0.01, y.min() - 0.55, f"last lab result, R² {pr2:.2f}", color=MUTED, fontsize=9, va="top")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, L["lab"])
    ax.set_xlim(-0.42, 1.05)
    ax.set_xlabel("R² on held-out rows")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], marker="s", color=C["lab_core_ridge"], label="random split")
    ax.scatter([], [], marker="s", color=C["lab_ridge"], label="split in time (train Mar–Jun, test Jul–Sep)")
    ax.legend(loc="upper center", fontsize=9, ncol=2, bbox_to_anchor=(0.4, -0.2))
    ax.set_title("Same data, same algorithm: R² 0.92 with leakage, below zero without")
    _save(fig, "fig2_leakage_audit.png")


def skill():
    B = pd.DataFrame(json.loads((REPORTS / "soft_sensor.json").read_text())["metrics"])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axhline(0, color=C["persistence"], ls=":", lw=2)
    ax.text(6.05, 0.01, "last lab result", color=MUTED, fontsize=9, ha="right", va="bottom")
    for m in ["lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]:
        d = B[B.model == m].sort_values("k")
        ax.plot(d["k"], d["rmse_skill"], color=C[m], lw=2, marker="o", ms=5, mec="white", mew=1.2, label=NAMES[m])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("hours ahead (0 = this hour, lab result not yet back)")
    ax.set_ylabel("RMSE skill vs last lab result")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Out of time, process sensors subtract skill at every horizon")
    _save(fig, "fig3_skill_by_horizon.png")


def replay(t=pd.Timestamp("2017-08-04 06:00")):
    X = load().set_index("hour")
    reg = json.loads((MODELS / "registry.json").read_text())
    rel = [r for r in reg["releases"] if pd.Timestamp(r["in_service_from"]) <= t][-1]["version"]
    fc = []
    for k in range(7):
        m = joblib.load(MODELS / rel / f"h{k}.joblib")
        x = X.loc[[t], m["features"]].fillna(pd.Series(m["fill"]))
        fc.append((t + pd.Timedelta(hours=k), float(m["pipeline"].predict(x)[0]), m["q"]))
    fc = pd.DataFrame(fc, columns=["target", "p", "q"])
    past = X.loc[t - pd.Timedelta(hours=30): t - pd.Timedelta(hours=1), "y_0"]
    fut = X["y_0"].reindex(fc["target"])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axhspan(SPEC_SILICA, 6.2, color=CRIT, alpha=0.05, lw=0)
    ax.axhline(SPEC_SILICA, color=CRIT, ls="--", lw=1)
    ax.plot(past.index, past.values, color=INK, lw=1.8, marker="o", ms=4, label="lab result, known")
    ax.fill_between(fc["target"], (fc.p - fc.q).clip(lower=0), fc.p + fc.q, color=C["lab_ridge"], alpha=0.15, lw=0, label="80 % band")
    ax.plot(fc["target"], fc["p"], color=C["lab_ridge"], lw=2.2, marker="o", ms=5, mec="white", label=f"soft sensor ({rel})")
    ax.plot(fc["target"], [X.loc[t, "si_last"]] * 7, color=C["persistence"], ls=":", lw=2, label="last lab result carried forward")
    ax.scatter(fut.index, fut.values, marker="D", s=34, facecolor="white", edgecolor=INK, lw=1.5, zorder=5, label="what the lab reported")
    ax.axvline(t, color=MUTED, lw=1)
    ax.text(t, 6.1, " now", color=MUTED, fontsize=9, va="top")
    ax.set_ylim(0.8, 6.2)
    ax.set_ylabel("% silica in concentrate")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b\n%H:00"))
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    ax.set_title(f"Replay, {t:%d %b %Y %H:00}: the model expects a return to normal; the plant stays off-spec")
    _save(fig, "fig4_replay_example.png")


def alarms():
    A = json.loads((REPORTS / "alarms.json").read_text())
    R = pd.DataFrame(A["rows"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, met, ttl in [(axes[0], "recall_far10", "Off-spec hours flagged"),
                         (axes[1], "onset_recall_far10", f"Episode starts flagged in advance ({A['n_onsets']} episodes)")]:
        for m in ["persistence", "lab_ridge", "lab_core_ridge", "lab_proc_gbm", "proc_gbm"]:
            d = R[R.model == m].sort_values("k")
            ax.plot(d["k"], d[met], color=C[m], lw=2, ls=":" if m == "persistence" else "-", marker="o", ms=4, mec="white", label=NAMES[m])
        ax.axhline(0.10, color=MUTED, ls="--", lw=1)
        ax.text(0, 0.085, "random alarm", color=MUTED, fontsize=9, va="top")
        ax.set_title(ttl, fontsize=11.5)
        ax.set_xlabel("hours ahead")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axes[0].set_ylim(0, 0.75)
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Alarms at a fixed 10 % false-alarm rate: they track an episode, they don't foresee one",
                 x=0.01, ha="left", fontweight="bold", fontsize=12.5, y=1.03)
    _save(fig, "fig5_alarms.png")


def drift():
    Dr = json.loads((REPORTS / "drift.json").read_text())
    Cm = pd.DataFrame(Dr["corr"]).T[CORE]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#b52a2b", "#ec8b8c", "#efefef", "#84b9f3", "#1757ac"])
    im = ax.imshow(Cm.values.T, cmap=cmap, vmin=-0.5, vmax=0.5, aspect="auto")
    for i in range(Cm.shape[1]):
        for j in range(Cm.shape[0]):
            v = Cm.values[j, i]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > 0.3 else INK)
    ax.set_xticks(range(len(Cm)), [pd.Period(m).strftime("%b") for m in Cm.index])
    ax.set_yticks(range(len(CORE)), [LABELS[c] for c in CORE])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="correlation with silica")
    ax.set_title("Weak, and the sign keeps flipping: sensor–silica correlation by month")
    _save(fig, "fig6_drift_correlation.png")


def build():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for f in [data_quality, leakage, skill, replay, alarms, drift]:
        f()
    print("figures:", sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    build()
