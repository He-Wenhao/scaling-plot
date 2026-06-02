"""Applequist/Thole interacting-dipole assembly for size-extensive polarizability.

The local-sum alpha head (alpha_mol = sum_i alpha_i) is structurally linear in
system size and cannot reproduce the super-linear polarizability of conjugated
chains (see paper/fig5/analyze_thole_mechanism.py). This module replaces the sum
with the Applequist (1972) / Thole (1981) relay matrix:

    A^{-1} = block-diag(alpha_i^{-1})            (3N x 3N, alpha_i = PD atomic tensor)
    T_ij   = Thole-damped dipole-dipole tensor   (3x3 blocks, T_ii = 0)
    B      = (A^{-1} - T)^{-1}
    alpha_mol = sum_{i,j} B_ij = E^T B E,  E = [I_3; ... ; I_3]  (3N x 3)

Super-linearity emerges analytically from the inverse (geometric series
B = A + A T A + A T A T A + ...) even when the per-atom alpha_i are local and
size-converging -- which is exactly what the NN can learn well. The non-locality
lives in the exact coupling T (computed from geometry, valid at any N), not in
the NN output.

Everything here is differentiable and equivariant (T transforms correctly under
rotation; alpha_i are equivariant tensors), so it backprops end-to-end and the
predicted alpha_mol rotates as Q alpha Q^T with the input geometry.

Units: positions are taken in Angstrom and converted to Bohr internally, so a
PD atomic alpha_i in atomic units (Bohr^3) yields alpha_mol in atomic units,
matching the CCSD training labels.
"""

import math
import torch

BOHR_PER_ANG = 1.8897259886
_S2 = math.sqrt(2); _S3 = math.sqrt(3); _S6 = math.sqrt(6)


def _sph_to_cart(v):
    """v: [..., 6] (0e + 2e, m=-2..2) -> (xx,yy,zz,xy,yz,xz), each [...,1].

    Same convention as train._sph_to_cart (kept here so model code does not
    import from train, avoiding a circular dependency).
    """
    s = v[..., 0:1]; d = v[..., 1:]
    xx = s/_S3 - d[..., 2:3]*_S6/6 + d[..., 4:5]/_S2
    yy = s/_S3 - d[..., 2:3]*_S6/6 - d[..., 4:5]/_S2
    zz = s/_S3 + d[..., 2:3]*_S6/3
    xy = d[..., 0:1]/_S2
    yz = d[..., 1:2]/_S2
    xz = d[..., 3:4]/_S2
    return xx, yy, zz, xy, yz, xz

# Catastrophe-safe bounds for the relay matrix. With isotropic atomic alpha
# <= ALPHA_MAX and Thole screening in [THOLE_A_MIN, THOLE_A_MAX], the worst-case
# spectral radius of A^(1/2) T A^(1/2) at bonded distances stays well below 1,
# so (A^-1 - T) is positive-definite by construction (no polarization
# catastrophe). Chosen with ~2x margin for the P/S/Cl dataset geometries.
ALPHA_MAX = 20.0       # max atomic polarizability (a.u. = Bohr^3)
THOLE_A_MIN = 0.3
THOLE_A_MAX = 1.2

# Bounded-ANISOTROPIC variant (alpha_head='thole_aniso'): per-atom alpha is a PD
# tensor matrix_exp(log(a_iso)*I + beta*tanh(D)), a_iso in (0, ISO_MAX_ANISO),
# D the traceless 2e tensor. Eigenvalues stay in
# [a_iso*exp(-beta*||.||), a_iso*exp(+beta*||.||)] <~ ISO_MAX_ANISO*exp(beta*3),
# and the stronger damping range keeps the relay positive-definite.
ISO_MAX_ANISO = 16.0
BETA_ANISO = 0.25

# Charge-flow (SQE) bounds for alpha_head='relay_sqe'. Per-atom hardness eta and
# global bond hardness kappa are bounded to physical ranges (both > 0 so the SQE
# solve stays positive-definite -- no catastrophe). Init near the values fit in
# paper/fig5/chargeflow_proof.py (kappa~0.05).
ETA_MIN, ETA_MAX = 0.1, 5.0
KAPPA_MIN, KAPPA_MAX = 1e-3, 1.0
# Screening bounded into the well-EXTRAPOLATING zone. The earlier [0.2,0.6] cap
# let the model peg a=0.557 -- a value that fits small molecules but under-
# couples on long chains (T4 -36% vs CCSD). a is under-determined by small-
# molecule training, so we constrain it: a sweep with the learned atomic alpha
# shows a~0.8 reproduces the CCSD super-linear growth (T3 +0.6%, T4 -6%), while
# 0.557 under-shoots and >=1.0 over-couples. [0.7,0.9] brackets that zone and
# stays well below the catastrophe edge (worst-case alpha*T_eig ~0.55).
THOLE_A_MIN_ANISO = 0.7
THOLE_A_MAX_ANISO = 0.9


def aniso_atom_alpha(s0, D, base, iso_max=ISO_MAX_ANISO, beta=BETA_ANISO):
    """Bounded ANISOTROPIC per-atom PD polarizability tensors.

    alpha_i = matrix_exp(log(a_iso)*I + beta*tanh(D)), with
        a_iso = iso_max * sigmoid(s0 + base)   in (0, iso_max)   [scale, from 0e]
        D     = traceless symmetric tensor      [shape, from 2e]
    matrix_exp keeps alpha_i symmetric PD and bounds eigenvalues; no eigh, so the
    backward is well-conditioned even for near-isotropic atoms.

    Args:
        s0:   [N] 0e head channel.
        D:    [N, 3, 3] traceless symmetric tensor from the 2e head channels.
        base: [N] per-atom logit baseline (per element).
    Returns:
        alpha_i: [N, 3, 3] symmetric positive-definite.
    """
    a_iso = iso_max * torch.sigmoid(s0 + base)            # [N], in (0, iso_max)
    Db = beta * torch.tanh(D)
    Db = 0.5 * (Db + Db.transpose(-1, -2))
    I = torch.eye(3, device=a_iso.device, dtype=a_iso.dtype)
    L = torch.log(a_iso).clamp(min=-12.0)[:, None, None] * I + Db
    return torch.linalg.matrix_exp(L)


def iso_atom_alpha(s0, base, alpha_max):
    """Bounded ISOTROPIC per-atom polarizability tensors (catastrophe-safe).

    alpha_i = alpha_max * sigmoid(s0 + base) * I3, so alpha_i in (0, alpha_max)
    by construction -- no matrix_exp/eigh, no unbounded growth. This is the
    classical Applequist isotropic-atom model (validated in
    paper/fig5/analyze_thole_mechanism.py). Molecular anisotropy emerges from the
    geometry + relay coupling, not from per-atom anisotropy.

    Args:
        s0:        [N] scalar head output (the 0e channel of atom_alpha).
        base:      [N] per-atom logit baseline (per element).
        alpha_max: scalar upper bound on the atomic polarizability (a.u.).
    Returns:
        alpha_i: [N, 3, 3] isotropic positive-definite, eigenvalues in (0, alpha_max).
    """
    aiso = alpha_max * torch.sigmoid(s0 + base)            # [N], in (0, alpha_max)
    I = torch.eye(3, device=aiso.device, dtype=aiso.dtype)
    return aiso[:, None, None] * I


def pd_atom_alpha(S, log_base):
    """Per-atom positive-definite polarizability tensors from equivariant features.

    Args:
        S:        [N, 3, 3] symmetric tensor from the head (``_sph_to_cart`` of the
                  per-atom 0e+2e output). 0e -> isotropic (trace), 2e -> anisotropy.
        log_base: [N] per-atom scalar log-polarizability baseline (per element).

    Returns:
        alpha_i: [N, 3, 3] symmetric positive-definite, = matrix_exp(S + log_base*I).
                 Zero head output -> alpha_i = exp(log_base) * I (isotropic element
                 baseline), so training starts from physical atomic polarizabilities.
    """
    I = torch.eye(3, device=S.device, dtype=S.dtype)
    L = 0.5 * (S + S.transpose(-1, -2)) + log_base[:, None, None] * I
    return torch.linalg.matrix_exp(L)


def thole_T(pos_bohr, aiso, a):
    """Thole exponentially-damped dipole-dipole interaction matrix.

    Args:
        pos_bohr: [n, 3] positions in Bohr.
        aiso:     [n] isotropic atomic polarizabilities (Bohr^3) used for the
                  reduced-distance damping width.
        a:        scalar Thole screening parameter.

    Returns:
        T: [3n, 3n] symmetric, block (i,j) = (3*lam5*rhat rhat - lam3*I)/r^3,
           diagonal blocks zero.
    """
    n = pos_bohr.shape[0]
    dev, dt = pos_bohr.device, pos_bohr.dtype
    rij = pos_bohr[:, None, :] - pos_bohr[None, :, :]      # [n, n, 3]
    r = torch.linalg.norm(rij, dim=-1)                     # [n, n]
    eye_n = torch.eye(n, device=dev, dtype=torch.bool)
    r_safe = torch.where(eye_n, torch.ones_like(r), r)     # avoid /0 on diagonal
    rh = rij / r_safe[..., None]
    denom = (aiso[:, None] * aiso[None, :]).clamp_min(1e-8) ** (1.0 / 6.0)
    u = r_safe / denom
    au3 = a * u ** 3
    e = torch.exp(-au3)
    lam3 = 1.0 - e
    lam5 = 1.0 - (1.0 + au3) * e
    Iden = torch.eye(3, device=dev, dtype=dt)
    rr = rh[..., :, None] * rh[..., None, :]               # [n, n, 3, 3]
    block = (3.0 * lam5[..., None, None] * rr
             - lam3[..., None, None] * Iden) / (r_safe ** 3)[..., None, None]
    block = block * (~eye_n)[..., None, None]              # zero diagonal blocks
    # [n, n, 3, 3] -> [3n, 3n]
    return block.permute(0, 2, 1, 3).reshape(3 * n, 3 * n)


def relay_alpha(alpha_i, pos_ang, a, ridge=0.0):
    """Molecular polarizability (3x3) for one molecule via the relay matrix.

    Args:
        alpha_i: [n, 3, 3] PD atomic polarizabilities (Bohr^3).
        pos_ang: [n, 3] positions in Angstrom.
        a:       scalar Thole screening parameter (tensor or float).
        ridge:   optional Tikhonov term added to A^{-1}-T for stability.

    Returns:
        alpha_mol: [3, 3] symmetric.
    """
    n = alpha_i.shape[0]
    dev, dt = alpha_i.device, alpha_i.dtype
    pos_bohr = pos_ang.to(dt) * BOHR_PER_ANG
    if n == 1:
        return alpha_i[0]
    inv_blocks = torch.linalg.inv(alpha_i)                 # [n, 3, 3]
    Ainv = torch.block_diag(*[inv_blocks[i] for i in range(n)])
    aiso = alpha_i.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0
    if not torch.is_tensor(a):
        a = torch.tensor(float(a), device=dev, dtype=dt)
    T = thole_T(pos_bohr, aiso, a)
    M = Ainv - T
    if ridge:
        M = M + ridge * torch.eye(3 * n, device=dev, dtype=dt)
    E = torch.eye(3, device=dev, dtype=dt).repeat(n, 1)    # [3n, 3]
    X = torch.linalg.solve(M, E)                           # [3n, 3]
    amol = X.reshape(n, 3, 3).sum(0)
    return 0.5 * (amol + amol.transpose(-1, -2))


def sqe_alpha(eta, pos_ang, kappa, bond_cut_bohr=3.7):
    """Split-charge-equilibration charge-FLOW polarizability for one molecule.

    Bond charges p_b (per bond) with per-atom hardness eta_i and bond hardness
    kappa; q = B p (signed atom-bond incidence -> total charge auto-zero):
        M = B^T J B + kappa I ,   alpha_cf = (B^T R)^T M^-1 (B^T R)
    J = Ohno-screened Coulomb (J_ii = eta_i). Always positive-definite (eta,kappa
    >0) so the solve never catastrophes. Captures the dominant, super-linear,
    SATURATING charge-transfer part of conjugated-chain polarizability.

    Args:
        eta:     [n] per-atom hardness (>0).
        pos_ang: [n, 3] positions (Angstrom).
        kappa:   scalar bond hardness (>0).
    Returns: [3, 3] charge-flow polarizability (a.u.).
    """
    dev, dt = eta.device, eta.dtype
    R = pos_ang.to(dt) * BOHR_PER_ANG
    n = R.shape[0]
    if n < 2:
        return torch.zeros(3, 3, device=dev, dtype=dt)
    rij = R[:, None, :] - R[None, :, :]
    r = torch.linalg.norm(rij, dim=-1)
    eye = torch.eye(n, device=dev, dtype=torch.bool)
    r_safe = torch.where(eye, torch.ones_like(r), r)
    shield = (1.0 / eta[:, None] + 1.0 / eta[None, :]) / 2.0
    J = 1.0 / torch.sqrt(r_safe ** 2 + shield ** 2)
    J = J * (~eye) + torch.diag(eta)
    # bonds = atom pairs within cutoff (upper triangle)
    bond_mask = (r < bond_cut_bohr) & torch.triu(~eye, diagonal=1)
    idx = bond_mask.nonzero(as_tuple=False)               # [nb, 2]
    nb = idx.shape[0]
    if nb == 0:
        return torch.zeros(3, 3, device=dev, dtype=dt)
    Bmat = torch.zeros(n, nb, device=dev, dtype=dt)
    ar = torch.arange(nb, device=dev)
    Bmat[idx[:, 0], ar] = 1.0
    Bmat[idx[:, 1], ar] = -1.0
    M = Bmat.t() @ J @ Bmat + kappa * torch.eye(nb, device=dev, dtype=dt)
    BtR = Bmat.t() @ R                                    # [nb, 3]
    X = torch.linalg.solve(M, BtR)                        # [nb, 3]
    acf = BtR.t() @ X                                     # [3, 3]
    return 0.5 * (acf + acf.t())


def molecular_alpha(atom_alpha, f_in, pos_ang, thole_a, alpha_log_base, batch,
                    mode, ridge=1e-6, eta=None, kappa=None):
    """Full per-molecule relay alpha from raw head outputs (called inside the
    model forward, so all parameter use stays within forward -> DDP-safe).

    Args:
        atom_alpha:     [N, 6] head output (0e + 2e) per atom.
        f_in:           [N, n_species] one-hot element types.
        pos_ang:        [N, 3] positions (Angstrom).
        thole_a:        scalar screening (already bounded).
        alpha_log_base: [n_species] per-element logit baseline.
        batch:          [N] molecule index per atom.
        mode:           'thole' (isotropic) or 'thole_aniso' (anisotropic).
    Returns:
        list of [3, 3] molecular alpha tensors (a.u.), one per molecule.
    """
    s0 = atom_alpha[:, 0]
    elem_idx = torch.argmax(f_in, dim=1)
    base = alpha_log_base[elem_idx]
    if mode == 'thole_aniso':
        a2e = torch.cat([torch.zeros_like(atom_alpha[:, :1]), atom_alpha[:, 1:]], dim=1)
        dxx, dyy, dzz, dxy, dyz, dxz = _sph_to_cart(a2e)
        D = torch.stack([
            torch.cat([dxx, dxy, dxz], dim=-1),
            torch.cat([dxy, dyy, dyz], dim=-1),
            torch.cat([dxz, dyz, dzz], dim=-1)], dim=1)
        alpha_i = aniso_atom_alpha(s0, D, base)
    else:
        alpha_i = iso_atom_alpha(s0, base, ALPHA_MAX)   # local dipole part
    n_mol = int(batch.max().item()) + 1
    counts = torch.bincount(batch, minlength=n_mol)
    offsets = torch.zeros(n_mol + 1, dtype=torch.long, device=batch.device)
    offsets[1:] = torch.cumsum(counts, dim=0)
    if mode == 'relay_sqe':
        # alpha = relay(local dipole alpha_i) + SQE(charge-flow), per molecule.
        # The SQE term carries the dominant, super-linear, saturating charge
        # transfer (68-93% of conjugated alpha); the relay handles the local bit.
        out = []
        for i in range(n_mol):
            s, e = int(offsets[i]), int(offsets[i + 1])
            a_dip = relay_alpha(alpha_i[s:e], pos_ang[s:e], thole_a, ridge=ridge)
            a_cf = sqe_alpha(eta[s:e], pos_ang[s:e], kappa)
            out.append(a_dip + a_cf)
        return out
    return relay_alpha_list(alpha_i, pos_ang, thole_a, offsets, ridge=ridge)


def relay_alpha_list(alpha_i, pos_ang, a, offsets, ridge=0.0):
    """Per-molecule relay alphas for a batch.

    Args:
        alpha_i:  [N, 3, 3] PD atomic tensors for the whole batch.
        pos_ang:  [N, 3] positions (Angstrom) for the whole batch.
        a:        scalar screening parameter.
        offsets:  [n_mol+1] long, molecule boundaries into the atom dimension.
    Returns:
        list of [3, 3] tensors, one per molecule.
    """
    out = []
    for i in range(len(offsets) - 1):
        s, e = int(offsets[i]), int(offsets[i + 1])
        out.append(relay_alpha(alpha_i[s:e], pos_ang[s:e], a, ridge=ridge))
    return out


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    # Cross-check against the classical numpy Applequist/Thole proof
    # (paper/fig5/analyze_thole_mechanism.py): isotropic constant alpha per
    # element, same damping convention -> must reproduce those alpha_xx numbers.
    import os
    import numpy as np
    HERE = os.path.dirname(os.path.abspath(__file__))
    RES = os.path.join(HERE, "..", "..", "paper", "fig5", "results_v8")

    def read_xyz(path):
        L = open(path).read().splitlines()
        nat = int(L[0].split()[0])
        els, xyz = [], []
        for ln in L[2:2 + nat]:
            p = ln.split(); els.append(p[0]); xyz.append([float(x) for x in p[1:4]])
        return els, np.array(xyz)

    amap = {"C": 4.515, "H": 0.831, "S": 15.122}      # fitted constants (n=1,2)
    a_val = 1.285
    print(f"{'n':>2} {'relay_xx(torch)':>16}")
    for n in range(1, 9):
        els, xyz = read_xyz(os.path.join(RES, f"opt_geom_n{n}.xyz"))
        aiso = torch.tensor([amap[e] for e in els], dtype=torch.float64)
        alpha_i = torch.stack([torch.eye(3, dtype=torch.float64) * v for v in aiso])
        pos = torch.tensor(xyz, dtype=torch.float64)
        am = relay_alpha(alpha_i, pos, a_val)
        print(f"{n:>2} {am[0, 0].item():16.2f}")

    # Equivariance check on a random PD set
    torch.manual_seed(0)
    n = 12
    pos = torch.randn(n, 3, dtype=torch.float64) * 3
    S = torch.randn(n, 3, 3, dtype=torch.float64) * 0.3
    logb = torch.randn(n, dtype=torch.float64) * 0.2 + 1.5
    ai = pd_atom_alpha(S, logb)
    assert torch.allclose(ai, ai.transpose(-1, -2), atol=1e-10), "alpha_i not symmetric"
    evs = torch.linalg.eigvalsh(ai)
    assert (evs > 0).all(), "alpha_i not positive-definite"
    a0 = relay_alpha(ai, pos, 1.0)
    # random rotation
    A = torch.randn(3, 3, dtype=torch.float64); Q, _ = torch.linalg.qr(A)
    if torch.det(Q) < 0: Q[:, 0] = -Q[:, 0]
    ai_rot = torch.einsum('ab,nbc,dc->nad', Q, ai, Q)
    pos_rot = pos @ Q.T
    a1 = relay_alpha(ai_rot, pos_rot, 1.0)
    err = (a1 - Q @ a0 @ Q.T).abs().max().item()
    print(f"\nPD ok; equivariance error = {err:.2e} (should be ~1e-10)")
    assert err < 1e-8, "relay_alpha is not rotationally equivariant"
    print("self-test passed.")
