import sys, json, glob, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROT = sys.argv[1] if len(sys.argv) > 1 else "1UBQ"
files = [json.load(open(f)) for f in sorted(glob.glob(f"results_{PROT}_*.json"))]
d, R = files[0], [o for f in files for o in f["results"]]
arms = ["data", "geom", "data+geom", "anneal"]
sig = sorted({o["sigma"] for o in R})
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for arm, c in zip(arms, ["#c0392b", "#7f8c8d", "#2c7fb8", "#27ae60"]):
    for k, (key, a) in enumerate([("ca", ax[0]), ("rfree", ax[1])]):
        v = np.array([[o[key] for o in R if o["arm"] == arm and o["sigma"] == s] for s in sig])
        a.errorbar(
            sig,
            v.mean(1),
            yerr=[v.mean(1) - v.min(1), v.max(1) - v.mean(1)],
            marker="o",
            ms=4,
            capsize=2,
            color=c,
            label={"geom": "geom only (control)"}.get(arm, arm),
        )
ax[0].plot(sig, sig, "k--", lw=0.8, label="no change")
ax[0].set(xlabel="initial all-atom RMSD (Å)", ylabel="final Cα RMSD to deposited (Å)")
ax[1].axhline(d["reference"]["rfree"], color="k", ls="--", lw=0.8, label="deposited model")
ax[1].set(xlabel="initial all-atom RMSD (Å)", ylabel="R_free")
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("recovery.png" if PROT == "1UBQ" else f"recovery_{PROT}.png", dpi=200)

for s in sig:
    print(
        s,
        "  ".join(
            f"{arm}: ca={np.mean([o['ca'] for o in R if o['arm']==arm and o['sigma']==s]):.2f} "
            f"Rf={np.mean([o['rfree'] for o in R if o['arm']==arm and o['sigma']==s]):.3f}"
            for arm in arms
        ),
    )
