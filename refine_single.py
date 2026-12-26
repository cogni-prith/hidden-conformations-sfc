# re-refine the single conformer model after deleting the alternates
import math
import gemmi, numpy as np, torch
from loguru import logger
from torch.utils.checkpoint import checkpoint
from SFC_Torch import SFcalculator

logger.remove()
torch.manual_seed(0)
STEPS, DEV = 300, "cuda"
s = gemmi.read_structure("data/3K0N_single_water.pdb")
for c in s[0].all():
    c.atom.b_iso = 20.0
    c.atom.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
s.write_pdb("data/3K0N_start.pdb")
sfc = SFcalculator(
    "data/3K0N_start.pdb",
    "data/3K0N.mtz",
    expcolumns=["FP", "SIGFP"],
    freeflag="FreeR_flag",
    testset_value=0,
    n_bins=10,
    device=torch.device("cpu"),
)
sfc.inspect_data()
x0 = sfc.atom_pos_orth.detach().to(DEV)
prot = torch.tensor([c.residue.name != "HOH" for c in s[0].all()], device=DEV)
D = torch.cdist(x0, x0)
eye = torch.eye(len(x0), dtype=torch.bool, device=DEV)
pp = prot[:, None] & prot[None]
bond = (D < 1.9) & ~eye & pp
ang = ((bond.float() @ bond.float()) > 0) & ~bond & ~eye
pairs = torch.nonzero(torch.triu(bond | ang))
dref = D[pairs[:, 0], pairs[:, 1]]
bp = torch.nonzero(torch.triu(bond))
idx = torch.as_tensor(sfc.asu2HKL_index)
f = sfc.fullsf_tensor[:, idx].detach().to(DEV)
occ = sfc.atom_occ.detach().to(DEV)
H = torch.tensor(sfc.HKL_array, dtype=torch.float32, device=DEV)
s2 = torch.tensor(sfc.dr2HKL_array, dtype=torch.float32, device=DEV)
RG, TG, o2f = [t.to(DEV) for t in (sfc.R_G_tensor_stack, sfc.T_G_tensor_stack, sfc.orth2frac_tensor)]
Hr, Ht = torch.einsum("rx,oxy->ory", H, RG), torch.einsum("rx,ox->or", H, TG)
Fo = sfc.Fo.to(DEV)
work = torch.tensor(~sfc.free_flag & ~sfc.Outlier, device=DEV)
bins = torch.as_tensor(sfc.bins, device=DEV).long()


def chunk(x, B, f, q):
    dw = f * q[:, None] * torch.exp(-B[:, None] * s2 / 4)
    fx = x @ o2f.T
    re = im = 0
    for o in range(len(RG)):
        ph = 2 * math.pi * (fx @ Hr[o].T + Ht[o])
        re = re + (dw * torch.cos(ph)).sum(0)
        im = im + (dw * torch.sin(ph)).sum(0)
    return re, im


def fprot(x, B):  # checkpointing, otherwise runs out of GPU memory
    re = im = 0
    for i in torch.arange(len(x), device=DEV).split(96):
        a, b = checkpoint(chunk, x[i], B[i], f[i], occ[i], use_reentrant=False)
        re = re + a
        im = im + b
    return torch.complex(re, im)


def scales(x, B):
    with torch.no_grad():
        sfc.calc_fprotein(atoms_position_tensor=x.detach().cpu(), atoms_biso_tensor=B.detach().cpu())
        sfc.calc_fsolvent()
    sfc.init_scales(requires_grad=False)
    ini, r0 = (sfc.kmasks, sfc.kisos, sfc.uanisos), float(sfc.r_work)
    sfc.get_scales_lbfgs(verbose=False)
    if not float(sfc.r_work) <= r0:
        sfc.kmasks, sfc.kisos, sfc.uanisos = ini
    with torch.no_grad():
        Ft = sfc.calc_ftotal()
        km = torch.stack([k.detach() for k in sfc.kmasks])[bins.cpu()] * sfc.Fmask_HKL
        rw, rf = [float(v) for v in sfc.get_rfactors(Ft)]
        return (Ft / (sfc.Fprotein_HKL + km)).real.to(DEV), km.to(DEV), rw, rf


if __name__ == "__main__":
    x = (x0 + torch.randn_like(x0) * 0.2 / 3**0.5).requires_grad_(True)
    B = torch.full((len(x0),), 20.0, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([dict(params=[x], lr=0.01), dict(params=[B], lr=0.5)])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for t in range(STEPS):
        if t % 50 == 0:
            K, km, rw, rf = scales(x, B)
            print(
                t,
                f"Rw {rw:.3f} Rf {rf:.3f} rmsd {(x-x0).norm(dim=1).pow(2).mean().sqrt().item():.3f}",
                flush=True,
            )
            with torch.no_grad():
                r2 = (Fo - K * (fprot(x, B) + km).abs()) ** 2
                var = torch.stack([r2[(bins == b) & work].mean() for b in range(sfc.n_bins)])[bins]
        r2 = (Fo - K * (fprot(x, B) + km).abs()) ** 2
        d = (x[pairs[:, 0]] - x[pairs[:, 1]]).norm(dim=1)
        loss = (
            0.5 * (r2 / var)[work].sum()
            + 0.5 * ((d - dref) / 0.03).pow(2).sum()
            + 0.5 * ((B[bp[:, 0]] - B[bp[:, 1]]) / 4).pow(2).sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        with torch.no_grad():
            B.clamp_(3, 120)
    K, km, rw, rf = scales(x, B)
    print(
        f"final Rw {rw:.3f} Rf {rf:.3f} rmsd {(x-x0).norm(dim=1).pow(2).mean().sqrt().item():.3f} geom {(d-dref).pow(2).mean().sqrt().item():.3f}"
    )
    for c, p, b in zip(s[0].all(), x.tolist(), B.tolist()):
        c.atom.pos = gemmi.Position(*p)
        c.atom.b_iso = b
    s.write_pdb("data/3K0N_refined_single.pdb")
