# figure and stats for hidden_state.py
import itertools, json
import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

new, old = [json.load(open(f))["residues"] for f in ("hidden_state.json", "hidden_state_biased.json")]
is_t, is_c = (lambda r: bool(r["true"])), (lambda r: r["n_deposited"] == 1)
rng = np.random.default_rng(0)


def auc(t, c):
    return np.mean((t[:, None] > c) + 0.5 * (t[:, None] == c))


def dist(r, a, b):
    P = [360, 180 if r == "PHE" else 360]
    return max(abs((x - y + p / 2) % p - p / 2) for x, y, p in zip(a, b, P))


sets = [
    ("circular\n(deleted, not\nre-refined)", old, "scan"),
    ("re-refined,\nfixed scan", new, "scan"),
    ("re-refined,\ntwo-state fit", new, "polish"),
]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw=dict(width_ratios=[1, 1.25]))
for i, (nm, R, m) in enumerate(sets):
    t, c = [np.array([r[m]["gain"] for r in R if f(r)]) for f in (is_t, is_c)]
    bs = [auc(rng.choice(t, len(t)), rng.choice(c, len(c))) for _ in range(4000)]
    print(
        f"{nm!r}: AUC {auc(t, c):.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]  above all controls {(t > c.max()).sum()}/{len(t)}  above all but one {(t > np.sort(c)[-2]).sum()}/{len(t)}  n_ctrl {len(c)}"
    )
    for v, dx, col, lab in (
        (c, -0.15, "#8a8f98", "control (no hidden state)"),
        (t, 0.15, "#c2410c", "true hidden state"),
    ):
        ax[0].scatter(
            i + dx + rng.uniform(-0.06, 0.06, len(v)),
            np.maximum(v, 0.3),
            s=16,
            color=col,
            alpha=0.8,
            lw=0,
            label=lab if i == 0 else None,
        )
ax[0].set_yscale("log")
ax[0].set_xticks(range(3), [s[0] for s in sets], fontsize=8)
ax[0].set_ylabel("log-likelihood gain (floored at 0.3)")
ax[0].legend(fontsize=7, loc="upper right")
ax[0].set_title("Removing the leak removes most of the signal", fontsize=9)

top = sorted([r for r in new if is_t(r) or is_c(r)], key=lambda r: -r["polish"]["gain"])[:16]
for i, r in enumerate(top):
    p = r["polish"]
    good = is_t(r) and p["err"] < 40
    ax[1].barh(i, p["gain"], color="#c2410c" if good else "#f3b08c" if is_t(r) else "#8a8f98")
    ax[1].text(p["gain"] + 0.5, i, f"{p['err']:.0f}° off" if is_t(r) else "control", va="center", fontsize=7)
ax[1].set_yticks(range(len(top)), [f"{r['res'].title()}{r['num']}" for r in top], fontsize=8)
ax[1].invert_yaxis()
ax[1].set_xlim(0, 45)
ax[1].set_xlabel("log-likelihood gain, two states vs one")
ax[1].set_title("Top 16 residues (dark = right orientation)", fontsize=9)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("hidden_state.png", dpi=200)

T = [r for r in new if is_t(r)]
chance = []
for r in T:
    g = [
        c
        for c in itertools.product(*[range(-180, 180, 10)] * len(r["chiA"]))
        if dist(r["res"], c, r["chiA"]) > 40
    ]
    chance.append(np.mean([dist(r["res"], c, r["true"][0]["chi"]) < 40 for c in g]))
print(
    f"orientation within 40 deg: grad {sum(r['grad']['err'] < 40 for r in T)}, multi {sum(r['multi']['err'] < 40 for r in T)}, scan {sum(r['scan']['err'] < 40 for r in T)}, two-state {sum(r['polish']['err'] < 40 for r in T)} of {len(T)}; random guess expects {sum(chance):.1f}"
)
P = np.array([1.0])
for p in chance:
    P = np.convolve(P, [1 - p, p])
for k in (7, 8):
    print(f"P(random >= {k}) = {P[k:].sum():.1e}")
