"""Figures and LaTeX tables for the paper, computed from results/*.json + *.csv only."""
import json, glob, csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = os.path.dirname(os.path.abspath(__file__))
R = []
for p in glob.glob(f"{RES}/*.json"):
    s = json.load(open(p)); c = s["config"]; c["_s"] = s; R.append(c)

def sel(**kw): return [c for c in R if all(c.get(k) == v for k, v in kw.items())]
def vals(rs, key="best_test_loss"): return {r["seed"]: r["_s"][key] for r in rs}

C = {"fedit": "#257de0", "ffa": "#f47230", "merge": "#00b894", "fedex": "#7a7a7a"}
MK = {"fedit": "o", "ffa": "s", "merge": "^", "fedex": "D"}
LBL = {"fedit": "FedIT (factor averaging)", "ffa": "FFA-LoRA", "merge": "Dense merge", "fedex": "FedEx-LoRA"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.linewidth": 0.6,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
                     "savefig.bbox": "tight", "savefig.dpi": 300})

DG = dict(task="dolly", split="group", k=4, H=50, rank=16, model_name="gpt2", down_rank=0)
AD = dict(task="agnews", split="dirichlet", alpha=0.1, k=4, H=50, rank=16, down_rank=0)
NL = {"fedit": 0.5, "ffa": 0.7, "merge": 0.5}

def delta(base, agg, nlr):
    a = vals(sel(mode="diloco", agg=agg, outer_momentum=0.0, **base))
    n = vals(sel(mode="diloco", agg=agg, outer_momentum=0.9, outer_lr=nlr, **base))
    sd = sorted(set(a) & set(n)); d = np.array([n[s] - a[s] for s in sd])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return d.mean(), se, len(d)

def nlr_for(base, agg):
    # AG News Dirichlet FFA-LoRA at the core point: the tuned lr (0.5) has 3 seeds, 0.7 only one
    if base.get("task") == "agnews" and agg == "ffa" and base.get("H") == 50 and base.get("k") == 4 and base.get("rank") == 16:
        return 0.5
    return NL[agg]

# ---------------- Fig. 2: momentum effect vs sync interval H -----------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
Hs = [10, 25, 50, 100, 250]
for ax, (title, base) in zip(axes, [("Dolly-15k, category split", DG), ("AG News, Dirichlet $\\alpha$=0.1", AD)]):
    for agg in ["fedit", "ffa", "merge"]:
        m, e = [], []
        for H in Hs:
            b = dict(base, H=H); d, se, _ = delta(b, agg, nlr_for(b, agg)); m.append(d); e.append(0 if np.isnan(se) else se)
        ax.errorbar(Hs, m, yerr=e, color=C[agg], marker=MK[agg], ms=4.5, capsize=2, label=LBL[agg],
                    mec="white", mew=0.6)
    ax.axhline(0, color="#444", lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_xticks(Hs); ax.set_xticklabels(Hs); ax.minorticks_off()
    ax.set_xlabel("Inner steps between synchronizations, $H$"); ax.set_title(title, fontsize=8)
    ax.grid(True, axis="y")
axes[0].set_ylabel("$\\Delta$ test loss (Nesterov $-$ averaging)\n< 0: momentum helps")
axes[0].legend(frameon=False, loc="upper left")
fig.savefig(f"{OUT}/figures/fig_interval.pdf"); plt.close(fig)

# ---------------- Fig. 3: rank and number of workers (Dolly) -----------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
for ax, (var, xs, xl) in zip(axes, [("rank", [4, 16, 64], "LoRA rank $r$"), ("k", [2, 4, 8], "Number of workers $k$")]):
    w = 0.25
    for i, agg in enumerate(["fedit", "ffa", "merge"]):
        m, e = [], []
        for x in xs:
            b = dict(DG); b[var] = x
            if var == "rank": b["lora_alpha"] = 2.0 * x
            d, se, _ = delta(b, agg, NL[agg]); m.append(d); e.append(0 if np.isnan(se) else se)
        pos = np.arange(len(xs)) + (i - 1) * w
        ax.bar(pos, m, width=w - 0.03, color=C[agg], label=LBL[agg], yerr=e, capsize=1.5,
               error_kw=dict(lw=0.6), edgecolor="white", linewidth=0.6)
    ax.axhline(0, color="#444", lw=0.7); ax.set_axisbelow(True)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs); ax.set_xlabel(xl); ax.grid(True, axis="y")
axes[0].set_ylabel("$\\Delta$ test loss (Nesterov $-$ averaging)\n< 0: momentum helps")
axes[1].legend(frameon=False, loc="upper right")
fig.savefig(f"{OUT}/figures/fig_rank_workers.pdf"); plt.close(fig)

# ---------------- Fig. 4: validation curves showing accelerated over-fitting -----------------
def curve(**kw):
    r = sel(**kw)
    assert r, kw
    rows = list(csv.DictReader(open(f"{RES}/{r[0]['_s']['name']}.csv")))
    return np.array([int(x["step"]) for x in rows]), np.array([float(x["val_loss"]) for x in rows])
fig, ax = plt.subplots(figsize=(3.4, 2.3))
base = dict(task="dolly", split="iid", k=4, H=50, rank=16, model_name="gpt2", seed=0, mode="diloco", agg="fedit", down_rank=0)
for lab, kw, col, ls in [("Averaging", dict(outer_momentum=0.0), "#257de0", "-"),
                          ("Nesterov, $\\eta$=0.5", dict(outer_momentum=0.9, outer_lr=0.5), "#f47230", "-"),
                          ("Nesterov, $\\eta$=1.0", dict(outer_momentum=0.9, outer_lr=1.0), "#00b894", "--")]:
    x, y = curve(**base, **kw); ax.plot(x[1:], y[1:], color=col, ls=ls, label=lab)
    i = np.argmin(y); ax.plot(x[i], y[i], marker="o", ms=4, color=col, mec="white", mew=0.6)
ax.set_xlabel("Inner steps per worker"); ax.set_ylabel("Validation loss"); ax.grid(True, axis="y")
ax.legend(frameon=False); ax.set_ylim(2.505, 2.56)
fig.savefig(f"{OUT}/figures/fig_curves.pdf"); plt.close(fig)

# ---------------- Fig. 5: aggregation error vs H -----------------
def mean_err(cfg):
    rows = list(csv.DictReader(open(f"{RES}/{cfg['_s']['name']}.csv")))
    e = [float(x["agg_err_upd"]) for x in rows if x.get("agg_err_upd")]
    return np.mean(e)
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for title, base, col, mk in [("Dolly-15k, category split", DG, "#257de0", "o"), ("AG News, Dirichlet $\\alpha$=0.1", AD, "#f47230", "s")]:
    ys = []
    for H in Hs:
        rs = sel(mode="diloco", agg="fedit", outer_momentum=0.0, **dict(base, H=H)); ys.append(100 * np.mean([mean_err(r) for r in rs]))
    ax.plot(Hs, ys, color=col, marker=mk, ms=4.5, mec="white", mew=0.6, label=title)
ax.set_xscale("log"); ax.set_xticks(Hs); ax.set_xticklabels(Hs); ax.minorticks_off()
ax.set_xlabel("Inner steps between synchronizations, $H$"); ax.set_ylabel("Factor-averaging error (%)")
ax.grid(True, axis="y"); ax.legend(frameon=False)
fig.savefig(f"{OUT}/figures/fig_agg_error.pdf"); plt.close(fig)

# ---------------- Fig. 6: communication vs quality (Dolly category split) -----------------
def point(**kw):
    rs = sel(**kw); assert rs, kw
    loss = np.mean([r["_s"]["best_test_loss"] for r in rs]); s = rs[0]["_s"]
    return (s["comm_up"] + s["comm_down"]) * 2 / 1e6, loss, len(rs)
D = dict(task="dolly", split="group", k=4, rank=16, model_name="gpt2", mode="diloco")
pts = [
    ("FedIT, averaging, $H$=50", point(**D, H=50, agg="fedit", outer_momentum=0.0, down_rank=0), "fedit"),
    ("FedIT, Nesterov, $H$=50", point(**D, H=50, agg="fedit", outer_momentum=0.9, outer_lr=0.5, down_rank=0), "fedit"),
    ("FedIT, Nesterov, $H$=10", point(**D, H=10, agg="fedit", outer_momentum=0.9, outer_lr=0.5, down_rank=0), "fedit"),
    ("FFA-LoRA, Nesterov", point(**D, H=50, agg="ffa", outer_momentum=0.9, outer_lr=0.7, down_rank=0), "ffa"),
    ("FedEx-LoRA, averaging", point(**D, H=50, agg="fedex", outer_momentum=0.0, down_rank=0), "fedex"),
    ("Merge, Nesterov", point(**D, H=50, agg="merge", outer_momentum=0.9, outer_lr=0.5, down_rank=0), "merge"),
    ("Merge, Nesterov, $r_d$=64", point(**D, H=50, agg="merge", outer_momentum=0.9, outer_lr=0.5, down_rank=64), "merge"),
]
full = point(task="dolly", split="group", mode="diloco", agg="full", outer_momentum=0.0)
sync = sel(mode="sync", task="dolly", model_name="gpt2"); sync_loss = np.mean([r["_s"]["best_test_loss"] for r in sync])
sync_mb = (sync[0]["_s"]["comm_up"] + sync[0]["_s"]["comm_down"]) * 2 / 1e6
local = np.mean([r["_s"]["best_test_loss"] for r in sel(mode="local", task="dolly", model_name="gpt2")])
fig, ax = plt.subplots(figsize=(7.0, 2.8))
offs = {"FedIT, averaging, $H$=50": (7, 2), "FedIT, Nesterov, $H$=50": (7, -7), "FedIT, Nesterov, $H$=10": (7, -3),
        "FFA-LoRA, Nesterov": (0, -11), "FedEx-LoRA, averaging": (7, -3), "Merge, Nesterov": (7, -3), "Merge, Nesterov, $r_d$=64": (7, -3)}
for lab, (x, y, n), agg in pts:
    ax.plot(x, y, marker=MK[agg], color=C[agg], ms=6, mec="white", mew=0.7, ls="none")
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=offs[lab], fontsize=6.5, color="#333",
                ha="center" if offs[lab][0] == 0 else ("right" if offs[lab][0] < 0 else "left"))
ax.plot(full[0], full[1], marker="*", color="#6a4ce2", ms=9, mec="white", mew=0.6, ls="none")
ax.annotate("Full fine-tuning DiLoCo, averaging", full[:2], textcoords="offset points", xytext=(7, -3), fontsize=6.5, ha="left", color="#333")
ax.plot(sync_mb, sync_loss, marker="P", color="#191919", ms=7, mec="white", mew=0.6, ls="none")
ax.annotate("Every-step sync (LoRA)", (sync_mb, sync_loss), textcoords="offset points", xytext=(-7, 4), fontsize=6.5, ha="right", color="#333")
ax.axhline(local, color="#888", ls=":", lw=0.8); ax.text(60, local + 0.0007, "single worker, no communication", fontsize=6.5, color="#666")
ax.set_xscale("log"); ax.set_xlabel("Total communication per worker over training (MB, bfloat16, up + down)")
ax.set_ylabel("Test loss"); ax.grid(True, axis="y"); ax.set_xlim(50, 4e4); ax.set_ylim(top=2.634)
fig.savefig(f"{OUT}/figures/fig_comm.pdf"); plt.close(fig)

# ======================== TABLES ========================
def pm(v): return f"{np.mean(v):.4f}" + (f" $\\pm$ {np.std(v, ddof=1):.4f}" if len(v) > 1 else "")
def ci(d):
    if len(d) < 2: return "--"
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=np.mean(d), scale=stats.sem(d))
    sig = (lo < 0 and hi < 0) or (lo > 0 and hi > 0)
    s = f"{np.mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]"
    return f"\\textbf{{{s}}}" if sig else s
TUNED = {("dolly", "iid"): {"fedit": .5, "ffa": 1.0, "fedex": .5, "merge": .5}, ("dolly", "group"): {"fedit": .5, "ffa": .7, "fedex": .5, "merge": .5},
         ("agnews", "iid"): {"fedit": .5, "ffa": .7, "fedex": .5, "merge": .5}, ("agnews", "dirichlet"): {"fedit": .5, "ffa": .5, "fedex": .7, "merge": .5}}
SET = [("dolly", "iid", "Dolly-15k, i.i.d."), ("dolly", "group", "Dolly-15k, by category"),
       ("agnews", "iid", "AG News, i.i.d."), ("agnews", "dirichlet", "AG News, Dirichlet $\\alpha{=}0.1$")]
lines = []
main_rows = {}
for t, sp, name in SET:
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{name}}}}}\\\\")
    for agg in ["fedit", "fedex", "ffa", "merge"]:
        b = dict(task=t, split=sp, k=4, H=50, rank=16, mode="diloco", agg=agg, down_rank=0)
        if t == "dolly": b["model_name"] = "gpt2"
        if sp == "dirichlet": b["alpha"] = 0.1
        a = vals(sel(outer_momentum=0.0, **b)); lr = TUNED[(t, sp)][agg]; n = vals(sel(outer_momentum=0.9, outer_lr=lr, **b))
        sd = sorted(set(a) & set(n)); d = np.array([n[s] - a[s] for s in sd])
        main_rows[(t, sp, agg)] = (np.mean([a[s] for s in sd]), np.mean([n[s] for s in sd]), d)
        lines.append(f"\\quad {LBL[agg]} & {pm([a[s] for s in sd])} & {lr} & {pm([n[s] for s in sd])} & {ci(d)}\\\\")
    for mode, nm in [("sync", "Every-step sync"), ("local", "Single worker")]:
        kw = dict(task=t, mode=mode) if t == "agnews" else dict(task=t, mode=mode, model_name="gpt2")
        v = [r["_s"]["best_test_loss"] for r in sel(**kw)]
        lines.append(f"\\quad \\textit{{{nm} (reference)}} & {pm(v)} & & & \\\\")
    lines.append("\\midrule")
open(f"{OUT}/tab_main.tex", "w").write("\n".join(lines[:-1]) + "\n")

# accuracy table (AG News)
lines = []
for t, sp, name in SET[2:]:
    for agg in ["fedit", "fedex", "ffa", "merge"]:
        b = dict(task=t, split=sp, k=4, H=50, rank=16, mode="diloco", agg=agg, down_rank=0)
        if sp == "dirichlet": b["alpha"] = 0.1
        a = vals(sel(outer_momentum=0.0, **b), "best_test_acc"); n = vals(sel(outer_momentum=0.9, outer_lr=TUNED[(t, sp)][agg], **b), "best_test_acc")
        lines.append(f"{name if agg=='fedit' else ''} & {LBL[agg]} & {100*np.mean(list(a.values())):.1f} $\\pm$ {100*np.std(list(a.values()),ddof=1):.1f} & {100*np.mean(list(n.values())):.1f} $\\pm$ {100*np.std(list(n.values()),ddof=1):.1f}\\\\")
    for mode, nm in [("sync", "Every-step sync"), ("local", "Single worker")]:
        v = [100 * r["_s"]["best_test_acc"] for r in sel(task="agnews", mode=mode)]
        if sp == "iid": lines.append(f" & \\textit{{{nm}}} & {np.mean(v):.1f} $\\pm$ {np.std(v,ddof=1):.1f} & \\\\")
    lines.append("\\midrule")
open(f"{OUT}/tab_acc.tex", "w").write("\n".join(lines[:-1]) + "\n")

# scale + full FT table
lines = []
for agg in ["fedit", "ffa", "merge"]:
    b = dict(task="dolly", split="group", model_name="HuggingFaceTB/SmolLM2-360M", mode="diloco", agg=agg)
    a = vals(sel(outer_momentum=0.0, **b)); n = vals(sel(outer_momentum=0.9, outer_lr=NL[agg], **b)); sd = sorted(set(a) & set(n))
    lines.append(f"SmolLM2-360M & {LBL[agg]} & {pm([a[s] for s in sd])} & {pm([n[s] for s in sd])}\\\\")
v = [r["_s"]["best_test_loss"] for r in sel(mode="sync", model_name="HuggingFaceTB/SmolLM2-360M")]
lines.append(f"SmolLM2-360M & \\textit{{Every-step sync}} & {pm(v)} & \\\\ \\midrule")
for t, sp, name in SET:
    b = dict(task=t, split=sp, mode="diloco", agg="full")
    if sp == "dirichlet": b["alpha"] = 0.1
    a = [r["_s"]["best_test_loss"] for r in sel(outer_momentum=0.0, **b)]; n = [r["_s"]["best_test_loss"] for r in sel(outer_momentum=0.9, **b)]
    lines.append(f"GPT-2, full fine-tuning & {name} & {pm(a)} & {pm(n)}\\\\")
open(f"{OUT}/tab_scale_full.tex", "w").write("\n".join(lines) + "\n")

# downlink table
lines = []
for name, b in [("Dolly-15k, by category", dict(task="dolly", split="group", model_name="gpt2")), ("AG News, Dirichlet $\\alpha{=}0.1$", dict(task="agnews", split="dirichlet", alpha=0.1))]:
    for dr in [0, 256, 64, 16]:
        rs = sel(mode="diloco", agg="merge", outer_momentum=0.9, outer_lr=0.5, down_rank=dr, k=4, H=50, rank=16, **b)
        v = [r["_s"]["best_test_loss"] for r in rs]; down = rs[0]["_s"]["comm_down"] * 2 / 1e6
        lines.append(f"{name if dr==0 else ''} & {'dense' if dr==0 else dr} & {down:,.0f} & {pm(v)} & {len(v)}\\\\")
    lines.append("\\midrule")
open(f"{OUT}/tab_downlink.tex", "w").write("\n".join(lines[:-1]) + "\n")

# communication table
lines = []
for agg, nm in [("fedit", "FedIT"), ("ffa", "FFA-LoRA"), ("fedex", "FedEx-LoRA"), ("merge", "Dense merge"), ("full", "Full fine-tuning")]:
    b = dict(task="dolly", split="group", mode="diloco", agg=agg, outer_momentum=0.0)
    if agg != "full": b.update(k=4, H=50, rank=16, model_name="gpt2", down_rank=0)
    s = sel(**b)[0]["_s"]
    per_round_up = s["comm_up"] / s["comm_rounds"] * 2 / 1e6; per_round_dn = s["comm_down"] / s["comm_rounds"] * 2 / 1e6
    lines.append(f"{nm} & {s['trainable_params']/1e6:.2f} & {per_round_up:.2f} & {per_round_dn:.2f} & {s['comm_up']*2/1e6:,.0f} & {s['comm_down']*2/1e6:,.0f}\\\\")
s = sel(mode="sync", task="dolly", model_name="gpt2")[0]["_s"]
lines.append(f"\\textit{{Every-step sync}} & {s['trainable_params']/1e6:.2f} & {s['comm_up']/s['comm_rounds']*2/1e6:.2f} & {s['comm_down']/s['comm_rounds']*2/1e6:.2f} & {s['comm_up']*2/1e6:,.0f} & {s['comm_down']*2/1e6:,.0f}\\\\")
open(f"{OUT}/tab_comm.tex", "w").write("\n".join(lines) + "\n")

# numbers quoted in the text
N = {}
for t, sp, _ in SET:
    for agg in ["fedit", "fedex", "ffa", "merge"]:
        a, n, d = main_rows[(t, sp, agg)]; N[f"{t}-{sp}-{agg}"] = dict(avg=round(a, 4), nest=round(n, 4), d=round(float(np.mean(d)), 4))
json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1)
print("ok", len(R), "runs")
