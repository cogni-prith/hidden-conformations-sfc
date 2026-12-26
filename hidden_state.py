# delete the alternate conformations of 3K0N and try to find them again from the data
import itertools, json, math, sys
import gemmi, numpy as np, torch
from loguru import logger
from SFC_Torch import SFcalculator
from SFC_Torch.Fmodel import F_protein

logger.remove()
torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "data/3K0N_single_water.pdb"
OUT = sys.argv[2] if len(sys.argv) > 2 else "hidden_state.json"
CHI = {
    "SER": [("CB", "OG", ["OG"])],
    "CYS": [("CB", "SG", ["SG"])],
    "THR": [("CB", "OG1", ["OG1", "CG2"])],
    "VAL": [("CB", "CG1", ["CG1", "CG2"])],
    "ILE": [("CB", "CG1", ["CG1", "CG2", "CD1"]), ("CG1", "CD1", ["CD1"])],
    "LEU": [("CB", "CG", ["CG", "CD1", "CD2"]), ("CG", "CD1", ["CD1", "CD2"])],
    "PHE": [
        ("CB", "CG", ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"]),
        ("CG", "CD1", ["CD1", "CD2", "CE1", "CE2", "CZ"]),
    ],
}
FAR = 40.0  # degrees


def dihedral(at, r, i):
    c = CHI[r][i]
    names = ["N", "CA", "CB", c[1]] if i == 0 else ["CA", "CB", c[0], c[1]]
    return math.degrees(gemmi.calculate_dihedral(*[at[n] for n in names]))


def dist(r, a, b):  # Phe chi2 is symmetric under 180
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        p = 180 if (r == "PHE" and i == 1) else 360
        out.append(abs((x - y + p / 2) % p - p / 2))
    return max(out)


# deposited states, only used for evaluation
key = {}
for res in gemmi.read_structure("data/3K0N.pdb")[0][0]:
    if res.name not in CHI:
        continue
    alts = sorted({a.altloc for a in res if a.altloc != "\0"}) or ["\0"]
    st = []
    for L in alts:
        at = {a.name: a for a in res if a.altloc in (L, "\0")}
        pos = {n: a.pos for n, a in at.items()}
        st.append(
            dict(
                chi=[dihedral(pos, res.name, i) for i in range(len(CHI[res.name]))],
                q=at[CHI[res.name][0][1]].occ,
            )
        )
    key[res.seqid.num] = st

if len(sys.argv) <= 1:
    s = gemmi.read_structure("data/3K0N.pdb")
    s.remove_alternative_conformations()
    s.remove_hydrogens()
    for c in s[0].all():
        if c.residue.name != "HOH":
            c.atom.occ = 1.0
    s.write_pdb(MODEL)
sfc = SFcalculator(
    MODEL,
    "data/3K0N.mtz",
    expcolumns=["FP", "SIGFP"],
    freeflag="FreeR_flag",
    testset_value=0,
    n_bins=10,
    device=torch.device("cpu"),
)
sfc.inspect_data()
with torch.no_grad():
    sfc.calc_fprotein()
    sfc.calc_fsolvent()
sfc.init_scales(requires_grad=False)
ini, r0 = (sfc.kmasks, sfc.kisos, sfc.uanisos), float(sfc.r_work)
sfc.get_scales_lbfgs(verbose=False)
if not float(sfc.r_work) <= r0:
    sfc.kmasks, sfc.kisos, sfc.uanisos = ini
with torch.no_grad():
    Ftot = sfc.calc_ftotal()
    rw, rf = [float(x) for x in sfc.get_rfactors(Ftot)]
    km = torch.stack([k.detach() for k in sfc.kmasks])[torch.as_tensor(sfc.bins).long()]
    Fin = sfc.Fprotein_HKL + km * sfc.Fmask_HKL
    K = (Ftot / Fin).real
print(f"single-conformer model: {sfc.n_atoms} atoms, Rwork {rw:.3f} Rfree {rf:.3f}", flush=True)

idx = torch.as_tensor(sfc.asu2HKL_index)
H = torch.tensor(sfc.HKL_array, dtype=torch.float32, device=DEV)
s2 = torch.tensor(sfc.dr2HKL_array, dtype=torch.float32, device=DEV)
RG, TG, o2f = sfc.R_G_tensor_stack.to(DEV), sfc.T_G_tensor_stack.to(DEV), sfc.orth2frac_tensor.to(DEV)
Hrot = torch.einsum("rx,oxy->ory", H, RG)
Ht = torch.einsum("rx,ox->or", H, TG)
Fo, K, Fin = sfc.Fo.to(DEV), K.to(DEV), Fin.to(DEV)
ok = ~sfc.Outlier
work, free = [torch.tensor(m & ok, device=DEV) for m in (~sfc.free_flag, sfc.free_flag)]
# residual variance per resolution bin
bins = torch.as_tensor(sfc.bins, device=DEV).long()
res2 = (Fo - K * Fin.abs()) ** 2
var = torch.stack([res2[(bins == b) & work].mean() for b in range(sfc.n_bins)])[bins]


def fcalc(xyz, f, B):
    fx = xyz @ o2f.T
    dw = f * torch.exp(-B[:, None] * s2 / 4)
    out = 0
    for o in range(len(RG)):
        ph = 2 * math.pi * (torch.einsum("cax,rx->car", fx, Hrot[o]) + Ht[o])
        out = out + torch.complex((dw * torch.cos(ph)).sum(1), (dw * torch.sin(ph)).sum(1))
    return out


def fcalc_b(xyz, f, B):  # separate B for each copy
    fx, dw, out = xyz @ o2f.T, f * torch.exp(-B[..., None] * s2 / 4), 0
    for o in range(len(RG)):
        ph = 2 * math.pi * (torch.einsum("cax,rx->car", fx, Hrot[o]) + Ht[o])
        out = out + torch.complex((dw * torch.cos(ph)).sum(1), (dw * torch.sin(ph)).sum(1))
    return out


def rotate(x, p, q, ang):  # rotate x about the axis p->q
    k = (q - p) / (q - p).norm(dim=-1, keepdim=True)
    k, v = k[:, None], x - p[:, None]
    c, s_ = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    return (
        p[:, None]
        + v * c
        + torch.cross(k.expand_as(v), v, dim=-1) * s_
        + k * (k * v).sum(-1, keepdim=True) * (1 - c)
    )


atoms = {}
# SFC numbers residues from 0, so get the PDB numbers from gemmi
for i, (c, n) in enumerate(zip(gemmi.read_structure(MODEL)[0].all(), sfc.cra_name, strict=True)):
    assert (c.residue.name, c.atom.name) == tuple(n.split("-")[2:4])
    if c.residue.name in CHI:
        atoms.setdefault((c.residue.seqid.num, c.residue.name), {})[c.atom.name] = i


class Side:
    def __init__(self, num, rn):
        self.rn, self.at, self.side = rn, atoms[(num, rn)], CHI[rn][0][2]
        i = [self.at[n] for n in self.side]
        self.x = sfc.atom_pos_orth[i].detach().to(DEV)
        self.B = sfc.atom_b_iso[i].detach().to(DEV)
        self.f = sfc.fullsf_tensor[i][:, idx].detach().to(DEV)
        self.p = {n: sfc.atom_pos_orth[self.at[n]].detach().to(DEV) for n in ("CA", "CB")}
        pos = {n: gemmi.Position(*sfc.atom_pos_orth[j].tolist()) for n, j in self.at.items()}
        self.chiA = [dihedral(pos, rn, k) for k in range(len(CHI[rn]))]
        with torch.no_grad():
            self.FA = F_protein(
                sfc.HKL_array,
                sfc.dr2HKL_array,
                sfc.fullsf_tensor[i][:, idx],
                sfc.R_G_tensor_stack,
                sfc.T_G_tensor_stack,
                sfc.orth2frac_tensor,
                sfc.atom_pos_frac[i],
                sfc.atom_b_iso[i],
                sfc.atom_aniso_uw[i],
                sfc.atom_occ[i],
            ).to(DEV)

    def build(self, chi):
        d = torch.deg2rad(chi - torch.tensor(self.chiA, device=DEV))
        C = len(chi)
        x = self.x.expand(C, -1, -1)
        for k in reversed(range(len(self.chiA))):  # outer torsion first
            mv = [self.side.index(n) for n in CHI[self.rn][k][2]]
            p, q = (
                (self.p["CA"], self.p["CB"])
                if k == 0
                else (self.p["CB"], self.x[self.side.index(CHI[self.rn][k][0])])
            )
            r = rotate(x[:, mv], p.expand(C, 3), q.expand(C, 3), d[:, k])
            x = x.clone()
            x[:, mv] = r
        return x

    def gain(self, chi, q, m):  # log-likelihood gain
        Fn = fcalc(self.build(chi), self.f, self.B)
        F = K * (Fin + q[:, None] * (Fn - self.FA)).abs()
        return 0.5 * (((res2 - (Fo - F) ** 2) / var)[:, m]).sum(-1)


QS = torch.linspace(0.05, 0.6, 12, device=DEV)


def vacancy(S, m):  # only lower the occupancy of A
    F = K * (Fin - QS[:, None] * S.FA).abs()
    return (0.5 * (((res2 - (Fo - F) ** 2) / var)[:, m]).sum(-1)).max().item()


def scan(S, step=10):
    axes = [torch.arange(-180, 180, step)] + [
        torch.arange(-90, 90, step) if S.rn == "PHE" else torch.arange(-180, 180, step)
    ] * (len(S.chiA) - 1)
    g = torch.cartesian_prod(*axes).float().reshape(-1, len(S.chiA)).to(DEV)
    keep = torch.tensor([dist(S.rn, c, S.chiA) > FAR for c in g.tolist()], device=DEV)
    g, best = g[keep], (-1e9, None, None)
    with torch.no_grad():
        for c in g.split(16):
            D = fcalc(S.build(c), S.f, S.B) - S.FA
            for q in QS:
                r = (Fo - K * (Fin + q * D).abs()) ** 2
                v, i = (0.5 * ((res2 - r) / var)[:, work].sum(-1)).max(0)
                if v.item() > best[0]:
                    best = (v.item(), c[i].tolist(), q.item())
    return best


def polish(S, starts, steps=150):
    # refine both states locally, compare to one state with the same freedom
    def fit(two):
        C = len(starts) if two else 1
        z = lambda *k: torch.zeros(C, *k, device=DEV, requires_grad=True)
        sA, sB, bA, bB, dA = z(1, 3), z(1, 3), z(1), z(1), z(len(S.chiA))
        chi = torch.tensor(starts if two else [S.chiA], dtype=torch.float32, device=DEV, requires_grad=True)
        lq = torch.full((C,), math.log(0.3 / 0.7), device=DEV, requires_grad=True)
        A0 = torch.tensor(S.chiA, device=DEV)
        opt = torch.optim.Adam(
            [
                dict(params=[sA, sB], lr=0.01),
                dict(params=[bA, bB, lq], lr=0.05),
                dict(params=[chi, dA], lr=1.5),
            ]
        )

        def F():
            f = lambda c, sh, b: fcalc_b(S.build(c) + sh, S.f, S.B * torch.exp(b))
            q = torch.sigmoid(lq)[:, None] if two else 0.0
            return K * (Fin - S.FA + (1 - q) * f(A0 + dA, sA, bA) + (q * f(chi, sB, bB) if two else 0)).abs()

        def pen():
            return 0.5 * (
                ((sA**2).sum((1, 2)) + (sB**2).sum((1, 2))) / 0.3**2
                + ((bA**2) + (bB**2)).sum(1) / 0.7**2
                + ((dA / 15) ** 2).sum(1)
            )

        LL = lambda m: 0.5 * ((res2 - (Fo - F()) ** 2) / var)[:, m].sum(-1)
        for _ in range(steps):
            opt.zero_grad()
            (pen() - LL(work)).sum().backward()
            opt.step()
        with torch.no_grad():
            return (LL(work) - pen()).tolist(), LL(free).tolist(), chi.tolist(), torch.sigmoid(lq).tolist()

    (g1,), (f1,), _, _ = fit(False)
    c = [
        dict(gain=g - g1, free_gain=f - f1, chi=ch, q=q)
        for g, f, ch, q in zip(*fit(True))
        if dist(S.rn, ch, S.chiA) > FAR
    ]
    return max(c, key=lambda r: r["gain"]) if c else dict(gain=0.0, free_gain=0.0, chi=S.chiA, q=0.0)


def descend(S, starts, steps=150):
    chi = torch.tensor(starts, dtype=torch.float32, device=DEV, requires_grad=True)
    lq = torch.full((len(starts),), math.log(0.2 / 0.8), device=DEV, requires_grad=True)
    opt = torch.optim.Adam([dict(params=[chi], lr=3.0), dict(params=[lq], lr=0.05)])
    for _ in range(steps):
        opt.zero_grad()
        (-S.gain(chi, torch.sigmoid(lq), work).sum()).backward()
        opt.step()
    with torch.no_grad():
        q = torch.sigmoid(lq)
        return [
            dict(chi=c, q=qq, gain=g)
            for c, qq, g in zip(chi.tolist(), q.tolist(), S.gain(chi, q, work).tolist())
        ]


if __name__ == "__main__":
    S = Side(99, "SER")  # quick check against the library
    lib = F_protein(
        sfc.HKL_array,
        sfc.dr2HKL_array,
        sfc.fullsf_tensor[[S.at["OG"]]][:, idx],
        sfc.R_G_tensor_stack,
        sfc.T_G_tensor_stack,
        sfc.orth2frac_tensor,
        sfc.atom_pos_frac[[S.at["OG"]]],
        sfc.atom_b_iso[[S.at["OG"]]],
        torch.zeros(1, 3, 3),
        sfc.atom_occ[[S.at["OG"]]],
    ).to(DEV)
    mine = fcalc(S.build(torch.tensor([S.chiA], device=DEV)), S.f, S.B)[0]
    assert (mine - lib).abs().max() < 1e-2 * lib.abs().max(), (mine - lib).abs().max()
    P = Side(113, "PHE")
    t = [-54.0, -41.0]
    xb = P.build(torch.tensor([t], device=DEV))[0].cpu()
    pos = {n: gemmi.Position(*xb[i].tolist()) for i, n in enumerate(P.side)}
    pos |= {n: gemmi.Position(*sfc.atom_pos_orth[P.at[n]].tolist()) for n in ("N", "CA", "CB")}
    assert max(abs(dihedral(pos, "PHE", i) - t[i]) for i in (0, 1)) < 0.5

    out = []
    for num, rn in sorted(atoms):
        if not set(CHI[rn][0][2]) <= set(atoms[(num, rn)]):
            continue
        S, st = Side(num, rn), key[num]
        other = [k for k in st if dist(rn, k["chi"], S.chiA) > FAR]
        g, chi, q = scan(S)
        c, qq = torch.tensor([chi], device=DEV), torch.tensor([q], device=DEV)
        with torch.no_grad():
            gf = S.gain(c, qq, free).item()
        rec = dict(
            num=num,
            res=rn,
            chiA=S.chiA,
            true=other,
            n_deposited=len(st),
            vacancy=vacancy(S, work),
            scan=dict(gain=g, free_gain=gf, chi=chi, q=q),
        )
        n = len(S.chiA)
        rot = [
            list(x)
            for x in itertools.product(
                (-60.0, 60.0, 180.0),
                *([(-60.0, 0.0, 60.0)] if rn == "PHE" else [(-60.0, 60.0, 180.0)]) * (n - 1),
            )
        ]
        far = [r for r in rot if dist(rn, r, S.chiA) > FAR] + [chi]
        rec["polish"] = polish(S, far)
        if other:
            rec["polish"]["err"] = dist(rn, rec["polish"]["chi"], other[0]["chi"])
            rec["scan"]["err"] = dist(rn, chi, other[0]["chi"])
            loc = [[a + d for a, d in zip(S.chiA, ds)] for ds in itertools.product((-20.0, 20.0), repeat=n)]
            for nm, starts in (("grad", loc), ("multi", rot)):
                ds_ = descend(S, starts)
                b = max([d for d in ds_ if dist(rn, d["chi"], S.chiA) > FAR] or ds_, key=lambda r: r["gain"])
                b["err"] = dist(rn, b["chi"], other[0]["chi"])
                rec[nm] = b
        out.append(rec)
        print(
            f"{rn}{num:<4d} {'TRUE ' if other else ('minor' if len(st) > 1 else 'ctrl ')} gain={g:7.1f} vac={rec['vacancy']:6.1f} free={gf:6.1f} q={q:.2f} chi={[round(x) for x in chi]}"
            + f" || polish {rec['polish']['gain']:6.1f} free={rec['polish']['free_gain']:5.1f} q={rec['polish']['q']:.2f}"
            + (f" err={rec['polish']['err']:.0f}" if other else "")
            + (
                f" | deposited {[round(x) for x in other[0]['chi']]} q={other[0]['q']:.2f} err scan={rec['scan']['err']:.0f} grad={rec['grad']['err']:.0f} multi={rec['multi']['err']:.0f}"
                if other
                else ""
            ),
            flush=True,
        )
    json.dump(dict(rwork=rw, rfree=rf, residues=out), open(OUT, "w"))
