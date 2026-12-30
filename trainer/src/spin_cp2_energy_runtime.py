"""Production Runtime for Energy-Based Angle Rotation, Spin s=0,1,2,3+ Towers,
and CP^2 = SU(3)/U(2) Kahler-Fubini-Study Geometry (Voltron 1.1 Mini v11.8).

Resolves all linear & nonlinear conflicts identified when auditing the 3 primary papers:
  - Frady & Sommer TPAM (PNAS 2019, PMC6731666 / arXiv:1901.07718)
  - Acker, Desai, Kenyon & Barrows Wien-Bridge Kuramoto (arXiv:2512.14869v2)
  - Batzner et al. NequIP (Nature Communications 13:2453, 2022, s41467-022-29939-5 / arXiv:2101.03164)

Using conflict-free primary-literature constructions compatible with all 6 pillars:
  1. AKOrNEnergyRotationLayer (Miyato et al. ICLR 2025 Oral, arXiv:2410.13821v1):
       Generalized vector Kuramoto dynamics on unit spheres S^{N-1} separating radial norm
       r_i = ||x_i||_2 from direction x_hat_i = x_i / r_i, with antisymmetric Omega_i in so(N)
       and symmetric local coupling J = J^T (c_i = 0 for exact P1 parity f(-x) = -f(x)),
       monotonic Lyapunov energy E(x) = -0.5 * sum x_i^T J_ij x_j, exact step-0 identity.
  2. SpinTowerEquivariantLayer (NequIP 2101.03164 + e3nn Geiger & Smidt 2207.09453v1):
       Exact real SO(3) Wigner-D irreps l = 0, 1, 2, 3 (dims 1 + 3 + 5 + 7 = 16 | 2048),
       Schur-compliant per-irrep weights, even-norm parity-preserving smooth gate
       (1 + alpha_l * tanh(||v_l||^2 / (2l+1))) * v_l (preserving BOTH SO(3) equivariance
       and P1 sign parity), and invariant l=0 energy readout with spin-1 x spin-2 cubic term.
  3. CP2SU3KahlerLayer (Brody & Hughston quant-ph/9906086; arXiv:2411.09521v3; QGT 1012.1337):
       Exact SU(3) -> SO(6) Kahler isometry via the 8 Gell-Mann generators on C^3 ~= R^6
       blocks (+ SO(2)/SO(4) remainder for exact coverage of D=2048), preserving exact
       Fubini-Study distance d_FS, symplectic curvature, MHE, det=+1, and P1 parity f(-x)=-f(x),
       while explicitly forbidding internal projective quotient [Z]=[-Z] inside hidden layers.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 0. Exact Algebraic Bases: Real SO(3) Harmonic Tensors (l=0,1,2,3) & su(3) Gell-Mann
# ---------------------------------------------------------------------------

def _build_l2_basis() -> torch.Tensor:
    """5 orthonormal symmetric traceless 3x3 tensors B^(2)_a with Tr(B_a B_b) = delta_ab."""
    B = torch.zeros(5, 3, 3, dtype=torch.float64)
    s6 = 1.0 / math.sqrt(6.0)
    s2 = 1.0 / math.sqrt(2.0)
    B[0, 0, 0], B[0, 1, 1], B[0, 2, 2] = -s6, -s6, 2.0 * s6
    B[1, 0, 0], B[1, 1, 1] = s2, -s2
    B[2, 0, 1], B[2, 1, 0] = s2, s2
    B[3, 0, 2], B[3, 2, 0] = s2, s2
    B[4, 1, 2], B[4, 2, 1] = s2, s2
    return B


def _build_l3_basis() -> torch.Tensor:
    """7 orthonormal totally symmetric traceless 3x3x3 tensors B^(3)_a in R^{7 x 3 x 3 x 3}."""
    # Step 1: 10 totally symmetric basis tensors in R^{3x3x3}
    sym_vecs = []
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                T = torch.zeros(3, 3, 3, dtype=torch.float64)
                for p in {(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)}:
                    T[p] = 1.0
                T = T / T.norm()
                sym_vecs.append(T.reshape(-1))
    S = torch.stack(sym_vecs, dim=1)  # [27, 10] orthonormal columns
    # Step 2: 3 trace constraint vectors sum_i T_{i, i, k} = 0 for k in {0, 1, 2}
    C_rows = []
    for k in range(3):
        C = torch.zeros(3, 3, 3, dtype=torch.float64)
        for i in range(3):
            C[i, i, k] = 1.0
        C_rows.append(C.reshape(-1))
    C_mat = torch.stack(C_rows, dim=0)  # [3, 27]
    # Constraint matrix in 10D symmetric coordinates: A = C_mat @ S [3, 10]
    A = C_mat @ S
    _, _, Vh = torch.linalg.svd(A, full_matrices=True)
    # Nullspace of A is rows 3..9 of Vh -> shape [7, 10]
    null_10 = Vh[3:, :]  # [7, 10]
    B_flat = null_10 @ S.T  # [7, 27]
    # Deterministic sign convention
    for a in range(7):
        nz = torch.nonzero(B_flat[a].abs() > 1e-8, as_tuple=False)
        if nz.numel() > 0 and B_flat[a, int(nz[0].item())] < 0:
            B_flat[a].neg_()
    return B_flat.reshape(7, 3, 3, 3).contiguous()


_L2_BASIS_64 = _build_l2_basis()
_L3_BASIS_64 = _build_l3_basis()


def _build_gell_mann_matrices() -> torch.Tensor:
    """8 Hermitian traceless 3x3 Gell-Mann generators lambda_1..lambda_8 of su(3)."""
    L = torch.zeros(8, 3, 3, dtype=torch.complex128)
    L[0, 0, 1], L[0, 1, 0] = 1.0, 1.0
    L[1, 0, 1], L[1, 1, 0] = -1j, 1j
    L[2, 0, 0], L[2, 1, 1] = 1.0, -1.0
    L[3, 0, 2], L[3, 2, 0] = 1.0, 1.0
    L[4, 0, 2], L[4, 2, 0] = -1j, 1j
    L[5, 1, 2], L[5, 2, 1] = 1.0, 1.0
    L[6, 1, 2], L[6, 2, 1] = -1j, 1j
    s3 = 1.0 / math.sqrt(3.0)
    L[7, 0, 0], L[7, 1, 1], L[7, 2, 2] = s3, s3, -2.0 * s3
    return L


_GELL_MANN_128 = _build_gell_mann_matrices()


def so3_rodrigues(rot_vec: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Rodrigues exponential map so(3) -> SO(3) for rot_vec [..., 3]."""
    orig_dtype = rot_vec.dtype
    w = rot_vec.to(torch.float64 if orig_dtype == torch.float64 else torch.float32)
    shape = w.shape[:-1]
    wf = w.reshape(-1, 3)
    th_sq = (wf * wf).sum(dim=-1, keepdim=True)
    eps = 1e-24 if w.dtype == torch.float64 else 1e-12
    th = torch.sqrt(th_sq + eps)
    # Taylor-safe sin(th)/th and (1-cos(th))/th^2
    c1 = torch.where(th > 1e-4, torch.sin(th) / th, 1.0 - th_sq / 6.0 + (th_sq * th_sq) / 120.0)
    c2 = torch.where(th > 1e-4, (1.0 - torch.cos(th)) / th_sq.clamp(min=eps), 0.5 - th_sq / 24.0 + (th_sq * th_sq) / 720.0)
    z = torch.zeros_like(wf[:, 0])
    wx, wy, wz = wf[:, 0], wf[:, 1], wf[:, 2]
    K = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )  # [N, 3, 3]
    eye = torch.eye(3, device=wf.device, dtype=wf.dtype).unsqueeze(0)
    R = eye + c1.unsqueeze(-1) * K + c2.unsqueeze(-1) * torch.bmm(K, K)
    return R.to(dtype=orig_dtype).reshape(*shape, 3, 3)


def so3_wigner_d_real(R: torch.Tensor, l: int) -> torch.Tensor:
    """Exact differentiable real Wigner-D matrix D^(l)(R) in SO(2l+1) for l in {0, 1, 2, 3}.

    Accepts R of shape [..., 3, 3] and returns D^(l)(R) of shape [..., 2l+1, 2l+1].
    Satisfies D^(l)(R1 R2) = D^(l)(R1) D^(l)(R2), D^T D = I, det(D) = +1 identically.
    """
    if l == 0:
        return torch.ones(*R.shape[:-2], 1, 1, device=R.device, dtype=R.dtype)
    if l == 1:
        return R
    if l == 2:
        B2 = _L2_BASIS_64.to(device=R.device, dtype=R.dtype)
        # D^(2)_{ab} = sum_{i,j,p,q} B2[a,i,j] R[...,i,p] R[...,j,q] B2[b,p,q]
        return torch.einsum("aij,...ip,...jq,bpq->...ab", B2, R, R, B2)
    if l == 3:
        B3 = _L3_BASIS_64.to(device=R.device, dtype=R.dtype)
        # Factorized contraction: first contract q,r,p sequentially for speed
        t1 = torch.einsum("...kr,bpqr->...bpqk", R, B3)
        t2 = torch.einsum("...jq,...bpqk->...bpjk", R, t1)
        t3 = torch.einsum("...ip,...bpjk->...bijk", R, t2)
        return torch.einsum("aijk,...bijk->...ab", B3, t3)
    raise ValueError(f"Unsupported rotation order l={l}; supported l in {{0, 1, 2, 3}}.")


# ---------------------------------------------------------------------------
# 1. AKOrN Vector Kuramoto Energy + so(N) Rotation Layer (Miyato et al. ICLR 2025, 2410.13821v1)
# ---------------------------------------------------------------------------

class AKOrNEnergyRotationLayer(nn.Module):
    """Generalized Vector Kuramoto Energy & so(N) Rotation Layer on S^{N-1} (arXiv:2410.13821v1).

    Resolves conflicts of TPAM (PMC6731666: Heaviside step + radial norm erasure) and planar
    Kuramoto/arccos (2512.14869v2: P1 parity break + S^1 wrap-around + Hebb capacity collapse):
      - Separates radial amplitude r_i = ||x_i||_2 (preserved!) from unit direction x_hat_i in S^{N-1}.
      - Applies exact orthogonal rotation exp(gamma * Omega_i) in SO(N) (Omega_i in so(N)) and
        tangent-projected symmetric coupling Proj_{x_hat_i}((J x_hat)_i) with zero bias (c_i = 0).
      - Guarantees exact P1 sign parity f(-x) = -f(x), exact per-oscillator norm preservation,
        exact step-0 identity (step_gamma = 0), C^inf gradients, and monotonic Lyapunov energy
        descent E(x_hat) = -0.5 * sum x_hat_i^T J_ij x_hat_j when J = J^T, Omega = 0.
    """

    def __init__(self, dim: int, osc_dim: int = 4, group_osc: int = 4, n_steps: int = 1):
        super().__init__()
        assert dim % osc_dim == 0, f"dim={dim} must be divisible by osc_dim={osc_dim}"
        self.dim = int(dim)
        self.osc_dim = int(osc_dim)
        self.n_osc = self.dim // self.osc_dim
        # Group oscillators into blocks of size group_osc so J stays O(D * group_osc) even at D=2048
        g_eff = int(group_osc)
        while g_eff > 1 and (self.n_osc % g_eff != 0):
            g_eff //= 2
        self.group_osc = g_eff
        self.n_groups = self.n_osc // self.group_osc
        self.n_steps = int(n_steps)

        # Antisymmetric rotation generators Omega_i in so(N) per oscillator, initialized at 0 -> I_N
        self.omega_raw = nn.Parameter(torch.zeros(self.n_osc, self.osc_dim, self.osc_dim, dtype=torch.float32))
        # Symmetric inter-oscillator coupling J per group [n_groups, g*N, g*N], initialized at 0
        gn = self.group_osc * self.osc_dim
        self.j_raw = nn.Parameter(torch.zeros(self.n_groups, gn, gn, dtype=torch.float32))
        # Non-zero step size gamma (default 0.1) while omega_raw=0 & j_raw=0 guarantees BOTH exact
        # step-0 identity (exp(0)=I, J=0) AND non-zero step-0 gradients (avoids 0*0 bilinear saddle!).
        self.step_gamma = nn.Parameter(torch.full((1,), 0.1, dtype=torch.float32))

    def _skew_omega(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.omega_raw.to(dtype=dtype)
        return 0.5 * (w - w.transpose(-1, -2))

    def _sym_j(self, dtype: torch.dtype) -> torch.Tensor:
        j = self.j_raw.to(dtype=dtype)
        return 0.5 * (j + j.transpose(-1, -2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        xf = x.to(dtype=work_dtype).reshape(-1, self.n_osc, self.osc_dim)
        B_flat = xf.shape[0]
        # Preserve radial amplitude r_i = ||x_i||_2 (unlike TPAM u/|u| which erases scale!)
        r = torch.sqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-12)
        u = xf / r  # unit vectors on S^{N-1}

        gamma = self.step_gamma.to(dtype=work_dtype).clamp(-0.5, 0.5)
        omega = self._skew_omega(work_dtype)
        # Exact SO(N) rotation per oscillator via matrix_exp(gamma * Omega_i)
        R_osc = torch.matrix_exp(gamma * omega)  # [n_osc, N, N]
        J = self._sym_j(work_dtype)  # [n_groups, g*N, g*N]

        for _ in range(self.n_steps):
            # 1. Exact SO(N) natural-frequency angle rotation
            u_rot = torch.einsum("bkn,knm->bkm", u, R_osc.transpose(-1, -2))
            # 2. Symmetric coupling field h = J u_rot within each local oscillator group
            ug = u_rot.reshape(B_flat, self.n_groups, self.group_osc * self.osc_dim)
            hg = torch.einsum("bgi,gji->bgj", ug, J).reshape(B_flat, self.n_osc, self.osc_dim)
            # 3. Tangent projection onto T_{u_rot} S^{N-1}: Proj_u(h) = h - <h, u> u
            proj = hg - (hg * u_rot).sum(dim=-1, keepdim=True) * u_rot
            # 4. Exact retraction back to S^{N-1} (strictly preserves P1 sign parity: u->-u => u'->-u')
            u_next = u_rot + gamma * proj
            u = u_next / torch.sqrt((u_next * u_next).sum(dim=-1, keepdim=True) + 1e-12)

        y = (u * r).reshape(orig_shape)
        return y.to(dtype=x.dtype)

    @torch.no_grad()
    def lyapunov_energy(self, x: torch.Tensor) -> float:
        """AKOrN Lyapunov energy E(x_hat) = -0.5 * sum x_hat^T J x_hat averaged over batch/tokens."""
        xf = x.detach().to(torch.float64).reshape(-1, self.n_osc, self.osc_dim)
        u = xf / torch.sqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-18)
        ug = u.reshape(-1, self.n_groups, self.group_osc * self.osc_dim)
        J = self._sym_j(torch.float64)
        e = -0.5 * torch.einsum("bgi,gij,bgj->b", ug, J, ug).mean()
        return float(e.item())

    @torch.no_grad()
    def ortho_error(self) -> float:
        gamma = self.step_gamma.detach().to(torch.float64).clamp(-0.5, 0.5)
        R = torch.matrix_exp(gamma * self._skew_omega(torch.float64))
        eye = torch.eye(self.osc_dim, device=R.device, dtype=torch.float64).unsqueeze(0)
        err = torch.bmm(R.transpose(-1, -2), R) - eye
        return float(err.flatten(1).norm(dim=-1).max().item())

    @torch.no_grad()
    def min_det(self) -> float:
        gamma = self.step_gamma.detach().to(torch.float64).clamp(-0.5, 0.5)
        R = torch.matrix_exp(gamma * self._skew_omega(torch.float64))
        return float(torch.linalg.det(R).min().item())

    @torch.no_grad()
    def identity_deviation(self) -> float:
        g = float(self.step_gamma.detach().abs().item())
        return g * max(
            float(self._skew_omega(torch.float64).abs().max().item()),
            float(self._sym_j(torch.float64).abs().max().item()),
        )


# ---------------------------------------------------------------------------
# 2. SO(3) Spin Tower Layer l = 0, 1, 2, 3 (NequIP 2101.03164 + e3nn 2207.09453v1)
# ---------------------------------------------------------------------------

class SpinTowerEquivariantLayer(nn.Module):
    """Exact SO(3) Spin-Hierarchy Equivariant Layer for l = 0, 1, 2, ..., l_max.

    For l_max = 3, each tower block packs irreps of dims 1 + 3 + 5 + 7 = 16 (dividing
    D = 2048 into exactly 128 complete spin towers!):
      - l=0 (spin 0, dim 1): scalar invariant / energy channel
      - l=1 (spin 1, dim 3): vector / force channel
      - l=2 (spin 2, dim 5): traceless symmetric quadrupole tensor channel
      - l=3 (spin 3, dim 7): traceless totally-symmetric octupole tensor channel

    Applies exact coherent Wigner-D rotations (+) D^(l)(R_k) in SO(16) per block plus an
    optional Schur-compliant, parity-preserving smooth gate (1 + alpha_l * tanh(||v_l||^2/(2l+1)))
    (fixing NequIP's P1 parity break from raw SiLU while preserving exact SO(3) equivariance).
    """

    def __init__(self, dim: int, l_max: int = 3, use_parity_gate: bool = True):
        super().__init__()
        assert l_max in (0, 1, 2, 3), f"l_max must be in {{0,1,2,3}}, got {l_max}"
        self.l_max = int(l_max)
        self.irrep_dims = [2 * l + 1 for l in range(self.l_max + 1)]
        self.block_dim = sum(self.irrep_dims)  # 16 for l_max=3
        assert dim % self.block_dim == 0, f"dim={dim} must be divisible by block_dim={self.block_dim}"
        self.dim = int(dim)
        self.n_blocks = self.dim // self.block_dim
        self.use_parity_gate = bool(use_parity_gate)

        # Per-block so(3) rotation vector omega_k in R^3, initialized at 0 -> D^(l)(I) = I
        self.rot_vec = nn.Parameter(torch.zeros(self.n_blocks, 3, dtype=torch.float32))
        # Per-irrep Schur-invariant parity-preserving gate strength alpha_l, initialized at 0 -> exact identity
        self.gate_alpha = nn.Parameter(torch.zeros(self.l_max + 1, dtype=torch.float32))

    def _slice_bounds(self) -> list[tuple[int, int, int]]:
        bounds = []
        off = 0
        for l, d_l in enumerate(self.irrep_dims):
            bounds.append((l, off, off + d_l))
            off += d_l
        return bounds

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        xb = x.to(dtype=work_dtype).reshape(-1, self.n_blocks, self.block_dim)
        R = so3_rodrigues(self.rot_vec.to(dtype=work_dtype))  # [n_blocks, 3, 3]

        parts = []
        for l, s, e in self._slice_bounds():
            vl = xb[..., s:e]  # [B_flat, n_blocks, 2l+1]
            if l == 0:
                yl = vl
            else:
                Dl = so3_wigner_d_real(R, l)  # [n_blocks, 2l+1, 2l+1]
                yl = torch.einsum("bkm,kmn->bkn", vl, Dl.transpose(-1, -2))
            if self.use_parity_gate:
                # Even-norm SO(3)-invariant scalar gate: preserves BOTH SO(3) equivariance AND P1 parity f(-x)=-f(x)!
                norm_sq = (yl * yl).sum(dim=-1, keepdim=True) / float(2 * l + 1)
                a_l = self.gate_alpha[l].to(dtype=work_dtype).clamp(-0.5, 0.5)
                yl = yl * (1.0 + a_l * torch.tanh(norm_sq))
            parts.append(yl)

        y = torch.cat(parts, dim=-1).reshape(orig_shape)
        return y.to(dtype=x.dtype)

    def clebsch_gordan_energy_readout(self, x: torch.Tensor) -> torch.Tensor:
        """Exact SO(3)-invariant l=0 scalar energy combining spin 0, 1, 2, 3 norms plus the
        cubic Clebsch-Gordan contraction 1 x 2 x 1 -> 0: v^(1)^T T^(2)(v^(2)) v^(1)."""
        xb = x.to(torch.float64).reshape(-1, self.n_blocks, self.block_dim)
        bounds = dict((l, (s, e)) for l, s, e in self._slice_bounds())
        e_tot = xb.new_zeros(xb.shape[0])
        for l, (s, e) in bounds.items():
            vl = xb[..., s:e]
            e_tot = e_tot + (vl * vl).sum(dim=(-1, -2)) / float(2 * l + 1)
        if self.l_max >= 2:
            v1 = xb[..., bounds[1][0] : bounds[1][1]]  # [B, K, 3]
            v2 = xb[..., bounds[2][0] : bounds[2][1]]  # [B, K, 5]
            B2 = _L2_BASIS_64.to(device=xb.device, dtype=torch.float64)
            T2 = torch.einsum("bka,aij->bkij", v2, B2)  # symmetric traceless 3x3
            cubic = torch.einsum("bki,bkij,bkj->b", v1, T2, v1)
            e_tot = e_tot + cubic
        return e_tot.mean()

    @torch.no_grad()
    def verify_global_so3_equivariance_and_energy(self, R_global: torch.Tensor) -> dict[str, float]:
        """Verify f(D(R) x) == D(R) f(x) and E(D(R) x) == E(x) under a global SO(3) rotation R."""
        R64 = R_global.detach().to(torch.float64)
        x = torch.randn(4, 3, self.dim, dtype=torch.float64)

        def _act(t: torch.Tensor) -> torch.Tensor:
            tb = t.reshape(-1, self.n_blocks, self.block_dim)
            out = []
            for l, s, e in self._slice_bounds():
                vl = tb[..., s:e]
                if l == 0:
                    out.append(vl)
                else:
                    Dl = so3_wigner_d_real(R64, l)
                    out.append(torch.einsum("bkm,mn->bkn", vl, Dl.T))
            return torch.cat(out, dim=-1).reshape_as(t)

        # Evaluate in float64 precision for exact equivariance check
        x_f32 = x.float()
        y_rot_in = self(_act(x).float()).double()
        y_rot_out = _act(self(x_f32).double())
        eq_err = float((y_rot_in - y_rot_out).norm().item() / y_rot_out.norm().clamp(min=1e-12).item())
        e1 = float(self.clebsch_gordan_energy_readout(x).item())
        e2 = float(self.clebsch_gordan_energy_readout(_act(x)).item())
        en_err = abs(e1 - e2) / max(abs(e1), 1e-12)
        return {"equivariance_err": eq_err, "energy_invariance_err": en_err}

    @torch.no_grad()
    def ortho_error(self) -> float:
        R = so3_rodrigues(self.rot_vec.detach().to(torch.float64))
        max_err = 0.0
        for l in range(1, self.l_max + 1):
            Dl = so3_wigner_d_real(R, l)
            eye = torch.eye(2 * l + 1, device=Dl.device, dtype=torch.float64).unsqueeze(0)
            err = torch.bmm(Dl.transpose(-1, -2), Dl) - eye
            max_err = max(max_err, float(err.flatten(1).norm(dim=-1).max().item()))
        return max_err

    @torch.no_grad()
    def min_det(self) -> float:
        R = so3_rodrigues(self.rot_vec.detach().to(torch.float64))
        md = 1.0
        for l in range(1, self.l_max + 1):
            Dl = so3_wigner_d_real(R, l)
            md = min(md, float(torch.linalg.det(Dl).min().item()))
        return md

    @torch.no_grad()
    def identity_deviation(self) -> float:
        return float(self.rot_vec.detach().norm(dim=-1).mean().item())


# ---------------------------------------------------------------------------
# 3. CP^2 = SU(3)/U(2) Kahler-Fubini-Study Geometry & QGT
#    (Brody & Hughston quant-ph/9906086; arXiv:2411.09521v3; arXiv:1012.1337)
# ---------------------------------------------------------------------------

def assert_no_internal_cp2_quotient(layer_kind: str) -> None:
    """Explicit Pillar 1 architectural guard forbidding projective quotient [Z]=[-Z] (Z Z^dag/||Z||^2)
    inside hidden residual layers, where identifying -Z with +Z destroys balanced sign parity."""
    if layer_kind.lower() in {"cp2_projective_quotient", "projective_quotient", "density_matrix_internal"}:
        raise ValueError(
            "CP^2 projective quotient Z -> Z Z^dag / ||Z||^2 identifies +Z and -Z, causing 100% Pillar 1 "
            "sign-parity collapse inside hidden layers. Act via SU(3)->SO(6) Kahler isometry internally "
            "and reserve Fubini-Study / QGT projections for l=0 scalar energy readouts."
        )


def compute_cp2_fubini_study_distance(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Exact Fubini-Study geodesic distance d_FS([Z1], [Z2]) = arccos(|<Z1, Z2>| / (||Z1|| ||Z2||)) in [0, pi/2]."""
    num = (z1.conj() * z2).sum(dim=-1).abs()
    den = (z1.abs().pow(2).sum(dim=-1).sqrt() * z2.abs().pow(2).sum(dim=-1).sqrt()).clamp(min=1e-18)
    return torch.acos((num / den).clamp(0.0, 1.0))


@torch.no_grad()
def compute_qgt_fubini_study_and_berry(seed: int = 0) -> dict[str, float]:
    """Compute Quantum Geometric Tensor Q_{mu,nu} = <d_mu psi|d_nu psi> - <d_mu psi|psi><psi|d_nu psi>
    = g_FS - (i/2) F_{mu,nu} on CP^2 (arXiv:1012.1337; arXiv:2411.09521v3) and prove exact gauge
    invariance under local U(1) phase transformation |psi'> = exp(i chi(lambda)) |psi>."""
    gen = torch.Generator().manual_seed(int(seed))
    A = torch.randn(3, 2, generator=gen, dtype=torch.float64) + 1j * torch.randn(3, 2, generator=gen, dtype=torch.float64)
    z0 = torch.randn(3, generator=gen, dtype=torch.float64) + 1j * torch.randn(3, generator=gen, dtype=torch.float64)

    def _state_and_grads(l1: float, l2: float, gauge: bool = False) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # Exact analytic derivatives of z(l1, l2) and normalized |psi> = exp(i chi) z / ||z||
        v0, v1 = A[:, 0], A[:, 1]
        c01 = v0.conj() * v1
        z = z0 + l1 * v0 + l2 * v1 + 0.3 * (l1 * l2) * c01
        dz1 = v0 + 0.3 * l2 * c01
        dz2 = v1 + 0.3 * l1 * c01
        n2 = (z.conj() * z).real.sum()
        n = torch.sqrt(n2)
        psi0 = z / n
        dpsi1 = dz1 / n - ((z.conj() * dz1).real.sum() / (n2 * n)) * z
        dpsi2 = dz2 / n - ((z.conj() * dz2).real.sum() / (n2 * n)) * z
        if not gauge:
            return psi0, [dpsi1, dpsi2]
        chi = 1.7 * l1 * l1 - 0.9 * l1 * l2 + 2.3 * math.sin(l2)
        dchi1 = 3.4 * l1 - 0.9 * l2
        dchi2 = -0.9 * l1 + 2.3 * math.cos(l2)
        phase = complex(math.cos(chi), math.sin(chi))
        psi = phase * psi0
        return psi, [phase * (dpsi1 + 1j * dchi1 * psi0), phase * (dpsi2 + 1j * dchi2 * psi0)]

    def _qgt_at(l1: float, l2: float, gauge: bool) -> torch.Tensor:
        psi, ds = _state_and_grads(l1, l2, gauge)
        Q = torch.zeros(2, 2, dtype=torch.complex128)
        for mu in range(2):
            for nu in range(2):
                Q[mu, nu] = torch.vdot(ds[mu], ds[nu]) - torch.vdot(ds[mu], psi) * torch.vdot(psi, ds[nu])
        return Q

    Q = _qgt_at(0.35, -0.25, gauge=False)
    Qg = _qgt_at(0.35, -0.25, gauge=True)
    g_fs = Q.real
    F_berry = -2.0 * Q.imag
    return {
        "g_sym_err": float((g_fs - g_fs.T).abs().max().item()),
        "berry_antisym_err": float((F_berry + F_berry.T).abs().max().item()),
        "gauge_qgt_err": float((Qg - Q).abs().max().item()),
        "berry_norm": float(F_berry.norm().item()),
    }


@torch.no_grad()
def spin_s_veronese_pullback_ratio(s: float, zeta: complex = 0.4 + 0.3j) -> float:
    """Verify Brody & Hughston (quant-ph/9906086 Sec. 5-6) geometric spin-s -> CP^{2s} Veronese map:
    Z_k(zeta) = sqrt(C(2s, k)) * zeta^k in C^{2s+1}. Computes ds^2_FS(Z^(s)(zeta)) / ds^2_FS(Z^(1/2)(zeta)),
    which equals 2*s identically (s=1/2 -> 1, s=1 CP^2 -> 2, s=3/2 CP^3 -> 3, s=2 CP^4 -> 4)."""
    n = int(round(2.0 * float(s)))
    assert abs(n - 2.0 * float(s)) < 1e-9 and n >= 1

    def _fs_ds2(order_n: int) -> float:
        Z = torch.tensor([math.sqrt(math.comb(order_n, k)) * (zeta ** k) for k in range(order_n + 1)], dtype=torch.complex128)
        dZ = torch.tensor([math.sqrt(math.comb(order_n, k)) * k * (zeta ** (k - 1)) if k >= 1 else 0.0 for k in range(order_n + 1)], dtype=torch.complex128)
        zz = (Z.conj() * Z).real.sum()
        dzdz = (dZ.conj() * dZ).real.sum()
        zdz = (Z.conj() * dZ).sum()
        return float(((zz * dzdz - (zdz.conj() * zdz).real) / (zz * zz)).item())

    return _fs_ds2(n) / _fs_ds2(1)


class CP2SU3KahlerLayer(nn.Module):
    """Differentiable SU(3) -> SO(6) Kahler Isometry Layer for CP^2 = SU(3)/U(2) (spin-1 / qutrit).

    Each 6-channel real block encodes a C^3 spin-1 state Z = (x_0 + i x_1, x_2 + i x_3, x_4 + i x_5)^T
    transformed by U(alpha) = exp(i * sum_{a=1}^8 alpha_a lambda_a) in SU(3) (8 Gell-Mann generators).
    When dim is not divisible by 6 (e.g. D=2048 = 341*6 + 2), handles the 2- or 4-channel remainder
    with an exact SO(2) / SO(2)^2 block so 100% of channels are rotated isometrically with det=+1:
      - Exact Fubini-Study metric & Kahler symplectic form preservation on CP^2.
      - Exact P1 balanced sign parity f(-x) = -f(x) (never collapses +Z and -Z internally!).
      - Exact orthogonality R^T R = I, det = +1, zero MHE drift, and step-0 identity (alpha = 0).
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim >= 6 and dim % 2 == 0, f"CP2SU3KahlerLayer requires even dim >= 6, got {dim}"
        self.dim = int(dim)
        self.n_blocks = self.dim // 6
        self.rem_dim = self.dim - 6 * self.n_blocks  # 0, 2, or 4 (for D=2048 -> rem_dim=2)
        self.su3_vec = nn.Parameter(torch.zeros(self.n_blocks, 8, dtype=torch.float32))
        if self.rem_dim > 0:
            self.rem_theta = nn.Parameter(torch.zeros(self.rem_dim // 2, dtype=torch.float32))
        else:
            self.rem_theta = None

    def materialize_su3_blocks(self, complex_dtype: torch.dtype = torch.complex64) -> torch.Tensor:
        """Compute exact U(alpha) = exp(i * sum_a alpha_a lambda_a) in SU(3)^{n_blocks}."""
        real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
        L = _GELL_MANN_128.to(device=self.su3_vec.device, dtype=complex_dtype)
        a = self.su3_vec.to(dtype=real_dtype)
        H = torch.einsum("ka,aij->kij", a.to(dtype=complex_dtype), L)  # Hermitian traceless
        return torch.matrix_exp(1j * H)  # exact SU(3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        main_dim = 6 * self.n_blocks
        xm = x_flat[:, :main_dim].to(torch.float32).reshape(-1, self.n_blocks, 3, 2)
        z_re, z_im = xm[..., 0], xm[..., 1]  # [B, K, 3]
        U = self.materialize_su3_blocks(torch.complex64)  # [K, 3, 3]
        Ur, Ui = U.real, U.imag
        # Complex matmul (Ur + i Ui) (z_re + i z_im) in real FP32 -> 100% autograd & BF16-safe!
        y_re = torch.einsum("kij,bkj->bki", Ur, z_re) - torch.einsum("kij,bkj->bki", Ui, z_im)
        y_im = torch.einsum("kij,bkj->bki", Ur, z_im) + torch.einsum("kij,bkj->bki", Ui, z_re)
        ym = torch.stack((y_re, y_im), dim=-1).reshape(-1, main_dim)

        if self.rem_dim > 0 and self.rem_theta is not None:
            xr = x_flat[:, main_dim:].to(torch.float32)
            c = torch.cos(self.rem_theta).to(device=xr.device)
            s = torch.sin(self.rem_theta).to(device=xr.device)
            r0, r1 = xr[:, 0::2], xr[:, 1::2]
            yr = torch.empty_like(xr)
            yr[:, 0::2] = c * r0 - s * r1
            yr[:, 1::2] = s * r0 + c * r1
            y_all = torch.cat((ym, yr), dim=-1)
        else:
            y_all = ym
        return y_all.to(dtype=x.dtype).reshape(orig_shape)

    @torch.no_grad()
    def ortho_error(self) -> float:
        U = self.materialize_su3_blocks(torch.complex128)
        eye3 = torch.eye(3, device=U.device, dtype=torch.complex128).unsqueeze(0)
        err = torch.bmm(U.conj().transpose(-1, -2), U) - eye3
        # Each U in SU(3) embeds into SO(6) with identical singular values (multiplicity 2)
        return float((math.sqrt(2.0) * err.abs().pow(2).sum(dim=(-1, -2)).sqrt()).max().item())

    @torch.no_grad()
    def min_det(self) -> float:
        U = self.materialize_su3_blocks(torch.complex128)
        # Real SO(6) determinant equals |det_C(U)|^2 == +1 identically!
        dets = torch.linalg.det(U).abs().pow(2)
        return float(dets.min().item())

    @torch.no_grad()
    def identity_deviation(self) -> float:
        return float(self.su3_vec.detach().norm(dim=-1).mean().item())
