# convert 3K0N intensities to amplitudes and write the starting models
import numpy as np, gemmi, reciprocalspaceship as rs, torch
from loguru import logger
from SFC_Torch import SFcalculator

logger.remove()
b = gemmi.cif.read("data/3K0N-sf.cif")[0]
t = b.find("_refln.", ["index_h", "index_k", "index_l", "intensity_meas", "intensity_sigma", "status"])
rows = [
    (int(r[0]), int(r[1]), int(r[2]), float(r[3]), float(r[4]), r[5])
    for r in t
    if r[5] in "of" and r[3] not in "?." and r[4] not in "?."
]
h, k, l, I, sig, st = zip(*rows)
s = gemmi.read_structure("data/3K0N.pdb")
ds = rs.DataSet(
    dict(H=h, K=k, L=l, I=I, SIGI=sig, FreeR_flag=[0 if x == "f" else 1 for x in st]),
    cell=s.cell,
    spacegroup=s.spacegroup_hm,
).set_index(["H", "K", "L"])
ds = ds.astype({"I": "J", "SIGI": "Q", "FreeR_flag": "I"})
ds = ds[ds.SIGI > 0]
print("reflections", len(ds), "free", int((ds.FreeR_flag == 0).sum()), "negative I", int((ds.I < 0).sum()))
ds = rs.algorithms.scale_merged_intensities(ds, "I", "SIGI")  # French-Wilson
ds = ds.rename(columns={"FW-F": "FP", "FW-SIGF": "SIGFP"})[["FP", "SIGFP", "FreeR_flag"]]
ds.infer_mtz_dtypes().astype({"FP": "F", "SIGFP": "Q"}).write_mtz("data/3K0N.mtz")


def write(name, water, alts, hydrogens=True):
    m = s.clone()
    if not water:
        m.remove_ligands_and_waters()
    if not alts:
        m.remove_alternative_conformations()
        for c in m[0].all():
            c.atom.occ = 1.0
    if not hydrogens:
        m.remove_hydrogens()
    m.remove_empty_chains()
    m.write_pdb(f"data/3K0N_{name}.pdb")


write("full", True, True)
write("protein", False, True)
write("single", False, False)
write("model", False, False, False)
for n in ["full", "protein", "single", "model"]:
    f = SFcalculator(
        f"data/3K0N_{n}.pdb",
        "data/3K0N.mtz",
        expcolumns=["FP", "SIGFP"],
        freeflag="FreeR_flag",
        testset_value=0,
        n_bins=10,
    )
    f.inspect_data()
    with torch.no_grad():
        f.calc_fprotein()
        f.calc_fsolvent()
    f.init_scales(requires_grad=False)
    ini = (f.r_work.item(), f.r_free.item())
    f.get_scales_lbfgs(verbose=False)
    print(
        f"{n:8s} atoms={f.n_atoms} dmin={f.dmin:.2f} closed-form Rw/Rf={ini[0]:.3f}/{ini[1]:.3f}  LBFGS={float(f.r_work):.3f}/{float(f.r_free):.3f}"
    )
