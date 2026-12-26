# add noise to the coordinates and refine back, with and without the data
# usage: recover.py [sigmas] [n_seeds] [arms] [protein]
import sys, json, time, itertools
import numpy as np, torch
from loguru import logger
from SFC_Torch import SFcalculator

logger.remove()
torch.backends.cuda.matmul.allow_tf32 = False
PROT = sys.argv[4] if len(sys.argv) > 4 else "1UBQ"
PDB = {"1UBQ": "data/1UBQ_protein.pdb", "3K0N": "data/3K0N_model.pdb"}[PROT]
MTZ = f"data/{PROT}.mtz"
STEPS, LR, W_GEOM, RESCALE_EVERY = 400, 0.03, 10.0, 50

sfc = SFcalculator(PDB, MTZ, expcolumns=["FP", "SIGFP"], freeflag="FreeR_flag", testset_value=0, n_bins=8)
sfc.inspect_data()
dev = sfc.device
x0 = sfc.atom_pos_orth.detach().clone()
names = sfc.cra_name
ca = torch.tensor([n.endswith("-CA") for n in names], device=dev)
Fo = sfc.Fo
work = torch.tensor(~sfc.free_flag & ~sfc.Outlier, device=dev)
free = torch.tensor(sfc.free_flag & ~sfc.Outlier, device=dev)
d_hkl = torch.tensor(sfc.dHKL, device=dev)

# bond and angle targets come from the deposited model
D0 = torch.cdist(x0, x0)
bond = (D0 < 1.9) & ~torch.eye(len(x0), dtype=torch.bool, device=dev)
ang = ((bond.float() @ bond.float()) > 0) & ~bond & ~torch.eye(len(x0), dtype=torch.bool, device=dev)
pairs = torch.nonzero(torch.triu(bond | ang), as_tuple=False)
d_ref = D0[pairs[:, 0], pairs[:, 1]]


def fmodel(x):
    sfc.calc_fprotein(atoms_position_tensor=x)
    sfc.calc_fsolvent()
    return sfc.calc_ftotal()


def refit_scales(x):
    with torch.no_grad():
        sfc.calc_fprotein(atoms_position_tensor=x)
        sfc.calc_fsolvent()
    # LBFGS sometimes gives NaN, keep the initial scales in that case
    sfc.init_scales(requires_grad=False)
    r_init, init = float(sfc.r_work), (sfc.kmasks, sfc.kisos, sfc.uanisos)
    sfc.get_scales_lbfgs(ls_steps=3, r_steps=3, verbose=False)
    if not np.isfinite(float(sfc.r_work)) or float(sfc.r_work) > r_init:
        sfc.kmasks, sfc.kisos, sfc.uanisos = init


def r(Fc, m):
    return (torch.sum(torch.abs(Fo[m] - Fc.abs()[m])) / torch.sum(Fo[m])).item()


def rmsd(x, mask=None):
    d = (x - x0) if mask is None else (x - x0)[mask]
    return d.pow(2).sum(-1).mean().sqrt().item()


def geom_rms(x):
    d = (x[pairs[:, 0]] - x[pairs[:, 1]]).norm(dim=-1)
    return (d - d_ref).pow(2).mean()


def run(sigma, arm, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = (x0 + torch.randn(x0.shape, generator=g, device=dev) * sigma / 3**0.5).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    start = dict(rmsd=rmsd(x.detach()), ca=rmsd(x.detach(), ca))
    traj = []
    for t in range(STEPS):
        if t % RESCALE_EVERY == 0:
            refit_scales(x.detach())
        if arm == "anneal":  # start at 6 A and add resolution
            f = min(1.0, t / (0.6 * STEPS))
            dcut = 1 / (1 / 6.0 + f * (1 / sfc.dmin - 1 / 6.0))
            m = work & (d_hkl >= dcut)
        else:
            m = work
        Fc = fmodel(x)
        loss = (Fo[m] - Fc.abs()[m]).pow(2).mean() / Fo[m].pow(2).mean()
        if arm == "geom":  # control, no data
            loss = 0 * loss
        if arm != "data":
            loss = loss + W_GEOM * geom_rms(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if t % 20 == 0 or t == STEPS - 1:
            traj.append([t, rmsd(x.detach()), r(Fc.detach(), work), r(Fc.detach(), free)])
    refit_scales(x.detach())
    with torch.no_grad():
        Fc = fmodel(x.detach())
        out = dict(
            sigma=sigma,
            arm=arm,
            seed=seed,
            start=start,
            rmsd=rmsd(x.detach()),
            ca=rmsd(x.detach(), ca),
            rwork=r(Fc, work),
            rfree=r(Fc, free),
            geom=geom_rms(x.detach()).sqrt().item(),
            traj=traj,
        )
    return out


if __name__ == "__main__":
    refit_scales(x0)
    with torch.no_grad():
        F_ref = fmodel(x0)
    ref = dict(rwork=r(F_ref, work), rfree=r(F_ref, free))
    print("reference", ref, flush=True)

    sigmas = (
        [float(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0.3, 0.6, 1.0, 1.5, 2.0, 3.0]
    )
    seeds = range(int(sys.argv[2])) if len(sys.argv) > 2 else range(3)
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else ["data", "data+geom", "anneal", "geom"]
    results = []
    for sigma, arm, seed in itertools.product(sigmas, arms, seeds):
        t0 = time.time()
        o = run(sigma, arm, seed)
        results.append(o)
        print(
            f"sigma={sigma:.1f} {arm:10s} seed={seed} start={o['start']['rmsd']:.2f} -> "
            f"rmsd={o['rmsd']:.2f} ca={o['ca']:.2f} Rw={o['rwork']:.3f} Rf={o['rfree']:.3f} "
            f"geom={o['geom']:.3f} ({time.time()-t0:.0f}s)",
            flush=True,
        )
        json.dump(dict(reference=ref, results=results), open(f"results_{PROT}_{'_'.join(arms)}.json", "w"))
