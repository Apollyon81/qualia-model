"""Plan v5 Geometric Core: Unified Ternary + SO(d)/Givens Rotations + Stiefel-Muon + Cellular Sheaf.

Fixes five documented gaps from Plan v4 while preserving strict coherence across all five pillars
(Balanced 2-Trit Ternary, SO(d)/Givens Angle Rotations, Variational Free Energy & Hyperspherical
Energy & Hardware NVML Energy, On-Policy Learning, and Category Theory / Cellular Sheaves):

1. Exact Closed-Form Stiefel-Muon (`StiefelMuonSO`, arXiv:2608.06218 Algorithm 1 "Skewon"):
   Replaces Euclidean AdamW + clamped Cayley-Neumann (||Q|| <= 0.45) with exact spectral-norm LMO
   on the tangent space T_R SO(b) and orientation-preserving Cayley retraction onto SO(b).
2. Post-Hadamard Shared-Frame QOFT with Sibling H_2048 Caching (`SharedGaugeQOFTLayer`):
   Eliminates redundant H_2048 calls across sibling projections (w1/w3 and q/k/v) and applies a
   shared SO(64) or Butterfly Givens (arXiv:2509.09679) gauge restriction map on frozen M6 2-trit
   weights — strictly preserving Hyperspherical Energy while cutting inference FLOPs and mJ/tok.
3. Butterfly Givens Orthogonal Rotation (`ButterflyGivensBlock`, arXiv:2509.09679):
   O(d log b) learnable SO(2) Givens angles (det = +1 by construction, 21x fewer params than SO(64)).
4. Active Sheaf Coboundary & Hybrid On-Policy Variational Free-Energy Loss (arXiv:2609.26708 OPD,
   arXiv:2511.11092 Sheaf Cohomology of PC, arXiv:2603.00824 Gauge Theory of Superposition):
   Combines Pure Forward KL (teacher/WikiText prefixes) + Symmetric/Reverse-weighted Free-Energy KL
   on TRUE student on-policy trajectories + intermediate-layer sheaf coboundary alignment.
5. Orientation-Preserving Kabsch SO(k) Sheaf Audit (Kabsch 1976/1978, arXiv:2603.00824,
   arXiv:2604.07632, arXiv:2610.17117):
   Fixes the raw O(64) SVD reflection bug (artificial ~0.25 jumps), adds singular-value conditioning
   (sigma_min), proxy shearing D_shear (O2), and 2-step triangle holonomy defect D_hol (O3).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.formal_rigor_v117 import (
    build_simplicial_sheaf_laplacian_2hop,
    compute_sgd_noise_anisotropy,
    estimate_true_fisher_diag_1sample,
    estimate_true_fisher_diag_from_hidden,
    nash_mtl_combine,
    pcgrad_combine,
    so_matrix_log,
)
from src.phase_holonomy_runtime import (
    GaugeInvariantVectorOAMMonitor,
    HolonomicSU2GaugeLayer,
    OrthogonalOAMModeBank,
    PhaseInterferenceIOBridge,
)
from src.spin_cp2_energy_runtime import (
    AKOrNEnergyRotationLayer,
    CP2SU3KahlerLayer,
    SpinTowerEquivariantLayer,
)
from src.rotations_ternary import apply_block_hadamard, apply_block_orthogonal
from src.voltron_model import Lfm3Layer, apply_rope, make_causal_attn_mask


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form Stiefel-Muon ("Skewon", arXiv:2608.06218 Algorithm 1)
# ---------------------------------------------------------------------------

def _polar_sign_skew(
    N: torch.Tensor,
    method: str = "svd",
    ns_steps: int = 5,
    eps: float = 1e-7,
    eps_rel: float = 1e-5,
) -> torch.Tensor:
    """Compute smooth, scale-invariant matrix polar factor of batched skew-symmetric N [..., b, b].

    Because N^T = -N, its exact polar factor U V^T is also skew-symmetric (up to floating point
    noise, which we remove with 0.5*(Y - Y^T)).

    Uses C^infty Tikhonov spectral filtering S / sqrt(S^2 + (eps_rel * s_max)^2) instead of a
    discontinuous singular-value hard threshold or a scale-dependent norm gate, ensuring exact
    scale invariance polar(c * N) == polar(N) for c > 0 and ||Y||_2 <= 1.
    """
    orig_shape = N.shape
    b = orig_shape[-1]
    N_flat = N.reshape(-1, b, b).float()

    # Handle exact-zero blocks cleanly without amplifying numerical noise
    norms = N_flat.flatten(1).norm(dim=-1)  # [K]
    active = norms > eps
    out = torch.zeros_like(N_flat)
    if not active.any():
        return out.reshape(orig_shape)

    Na = N_flat[active]
    if method == "svd":
        U, S, Vh = torch.linalg.svd(Na, full_matrices=False)
        # Smooth, scale-invariant Tikhonov polar factor: sigma_i / sqrt(sigma_i^2 + (eps_rel * sigma_max)^2)
        s_max = S[:, :1].clamp(min=eps)
        reg = eps_rel * s_max
        filt = S / torch.sqrt(S * S + reg * reg)
        Y = torch.bmm(U * filt.unsqueeze(1), Vh)
    else:
        # 5-step Newton-Schulz Polar Express / Muon coefficients
        a, b_c, c = 3.4445, -4.7750, 2.0315
        X = Na / (Na.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=eps))
        for _ in range(ns_steps):
            A = torch.bmm(X, X.transpose(-1, -2))
            B = b_c * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
        Y = X

    # Enforce strict skew-symmetry
    Y = 0.5 * (Y - Y.transpose(-1, -2))
    out[active] = Y
    return out.reshape(orig_shape)


def cayley_retract_so(R: torch.Tensor, Y: torch.Tensor, step_size: float) -> torch.Tensor:
    """Exact orientation-preserving Cayley retraction on SO(b) in float64 (immune to GPU TF32 drift):
        R_next = (I - (eta/2) Y)^{-1} (I + (eta/2) Y) R
    For any skew-symmetric Y (Y^T = -Y), det((I - cY)^{-1}(I + cY)) = +1 identically.
    """
    orig_shape = R.shape
    b = orig_shape[-1]
    Rf = R.reshape(-1, b, b).double()
    Yf = Y.reshape(-1, b, b).double()
    half_eta_Y = (0.5 * step_size) * Yf
    I = torch.eye(b, device=Rf.device, dtype=torch.float64).unsqueeze(0)
    step_rot = torch.linalg.solve(I - half_eta_Y, I + half_eta_Y)
    R_next = torch.bmm(step_rot, Rf)
    return R_next.to(dtype=R.dtype).reshape(orig_shape)


@torch.no_grad()
def reorthogonalize_so(R: torch.Tensor) -> torch.Tensor:
    """Project batched matrices [..., b, b] cleanly onto SO(b) via Kabsch SVD in float64 (det = +1)."""
    orig_shape = R.shape
    b = orig_shape[-1]
    Rf = R.reshape(-1, b, b).double()
    U, _, Vh = torch.linalg.svd(Rf, full_matrices=False)
    Q = torch.bmm(U, Vh)
    dets = torch.linalg.det(Q)
    neg = dets < 0
    if neg.any():
        U_fix = U[neg].clone()
        U_fix[:, :, -1] *= -1.0
        Q[neg] = torch.bmm(U_fix, Vh[neg])
    return Q.to(dtype=R.dtype).reshape(orig_shape)


class StiefelMuonSO(torch.optim.Optimizer):
    """Exact Closed-Form Stiefel-Muon Optimizer on SO(b)^K (arXiv:2608.06218 Algorithm 1).

    For each parameter R of shape [..., b, b] constrained to SO(b):
      1. Momentum accumulation: M_t = beta * M_{t-1} + grad_R
      2. Skew Riemannian projection: N_t = skew(M_t R_t^T) + wd * skew(R_t)
         (Note: +wd * skew(R_t) is the exact Riemannian gradient of geodesic pull 0.5*||R - I||_F^2)
      3. Closed-form spectral-norm LMO: Y_t = -skew(msign(N_t))
      4. Orientation-preserving Cayley retraction: R_{t+1} = Cayley(lr * Y_t) R_t in SO(b)
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 2e-3,
        momentum: float = 0.85,
        weight_decay: float = 5e-2,
        polar_method: str = "svd",
        reortho_every: int = 8,
        lie_momentum: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            polar_method=polar_method,
            reortho_every=reortho_every,
            lie_momentum=lie_momentum,
        )
        super().__init__(params, defaults)
        self._step_count = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            wd = float(group["weight_decay"])
            pmethod = group["polar_method"]
            reortho_every = int(group["reortho_every"])
            lie_momentum = bool(group["lie_momentum"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                R = p.detach().float()
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(R)
                M = state["momentum_buffer"]

                if lie_momentum:
                    # Intrinsic Lie-algebra momentum in so(b) (left-invariant parallel transport on SO(b)):
                    # Omega_t = skew(g_t R_t^T),  M_t = beta * M_{t-1} + Omega_t in so(b)
                    gRt = torch.matmul(g, R.transpose(-1, -2))
                    omega = 0.5 * (gRt - gRt.transpose(-1, -2))
                    M.mul_(beta).add_(omega)
                    N = M.clone()
                else:
                    M.mul_(beta).add_(g)
                    # Skew Riemannian gradient N_t = 0.5 * (M R^T - R M^T)
                    MRt = torch.matmul(M, R.transpose(-1, -2))
                    N = 0.5 * (MRt - MRt.transpose(-1, -2))

                # Geodesic weight decay pulling R toward identity I (zero-distortion M6 prior)
                if wd > 0.0:
                    skew_R = 0.5 * (R - R.transpose(-1, -2))
                    N = N + wd * skew_R

                # Closed-form Skewon direction Y_t = -skew(msign(N_t))
                Y = -_polar_sign_skew(N, method=pmethod)

                # Cayley retraction on SO(b)
                R_new = cayley_retract_so(R, Y, step_size=lr)
                if reortho_every > 0 and (self._step_count % reortho_every == 0):
                    R_new = reorthogonalize_so(R_new)

                p.copy_(R_new.to(dtype=p.dtype))
        return loss


# ---------------------------------------------------------------------------
# 2. Orthogonal Gauge Modules: Direct SO(b) Block & Butterfly Givens O(d log b)
# ---------------------------------------------------------------------------

class BlockSOFrame(nn.Module):
    """Batched SO(b) block-diagonal orthogonal gauge frame R in SO(b)^{d/b}, optimized directly
    on the manifold by StiefelMuonSO (initialized at exact identity I_b).
    """

    def __init__(self, dim: int, block_size: int = 64):
        super().__init__()
        assert dim % block_size == 0, f"dim={dim} must be divisible by block_size={block_size}"
        self.dim = dim
        self.block_size = block_size
        self.n_blocks = dim // block_size
        eye = torch.eye(block_size, dtype=torch.float32).unsqueeze(0).repeat(self.n_blocks, 1, 1)
        self.R = nn.Parameter(eye)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xb = x.reshape(-1, self.n_blocks, self.block_size)
        # Apply R^T per block: x_rot[t, k, j] = sum_i xb[t, k, i] * R[k, i, j]
        # Using batched matmul over blocks is much faster than einsum on Tensor Cores!
        # xb_k: [K, T, b], R: [K, b, b] -> [K, T, b] -> [T, K, b]
        R_cast = self.R.to(dtype=x.dtype)
        out = torch.bmm(xb.transpose(0, 1), R_cast).transpose(0, 1)
        return out.reshape(orig_shape)

    @torch.no_grad()
    def ortho_error(self) -> float:
        Rf = self.R.double()
        eye = torch.eye(self.block_size, device=Rf.device, dtype=torch.float64).unsqueeze(0)
        err = torch.bmm(Rf.transpose(-1, -2), Rf) - eye
        return float(err.flatten(1).norm(dim=-1).max().item())

    @torch.no_grad()
    def min_det(self) -> float:
        return float(torch.linalg.det(self.R.double()).min().item())

    @torch.no_grad()
    def identity_deviation(self) -> float:
        Rf = self.R.float()
        eye = torch.eye(self.block_size, device=Rf.device, dtype=torch.float32).unsqueeze(0)
        return float((Rf - eye).flatten(1).norm(dim=-1).mean().item() / math.sqrt(self.block_size))


class ButterflyGivensFrame(nn.Module):
    """ButterflyQuant-style O(d log b) Learnable Givens Orthogonal Rotation (arXiv:2509.09679).

    Applies log2(b) sparse butterfly stages of exact 2x2 SO(2) Givens rotations:
        [x_i', x_j'] = [c*x_i - s*x_j, s*x_i + c*x_j]
    Strictly in SO(b)^{d/b} (det = +1, ||R^T R - I|| = 0) by construction, with 21x fewer
    parameters than dense SO(64) blocks (only 6 * (d/2) angles for b=64).
    """

    def __init__(self, dim: int, block_size: int = 64, n_factors: int = 1):
        super().__init__()
        assert dim % block_size == 0
        assert (block_size & (block_size - 1)) == 0, "block_size must be a power of 2"
        assert int(n_factors) >= 1, f"n_factors must be >= 1, got {n_factors}"
        self.dim = dim
        self.block_size = block_size
        self.n_blocks = dim // block_size
        self.n_stages = int(math.log2(block_size))
        self.n_factors = int(n_factors)
        # Keep exact [n_stages, n_blocks, b//2] shape when n_factors==1 for 100% checkpoint compatibility;
        # BOFT multi-factor (Liu et al., arXiv:2311.06243) stacks n_factors * n_stages sequential stages.
        self.thetas = nn.Parameter(
            torch.zeros(self.n_factors * self.n_stages, self.n_blocks, block_size // 2, dtype=torch.float32)
        )
        self.register_buffer("_cached_R", None, persistent=False)

    @torch.no_grad()
    def materialize_for_inference(self, dtype: torch.dtype = torch.bfloat16) -> None:
        """Collapse all log2(b) Givens stages into one exact [K, b, b] SO(b) GPU buffer for fast single-bmm decode."""
        self._cached_R = None
        R_mat = self.materialize_R().detach().to(device=self.thetas.device, dtype=dtype).contiguous()
        self.register_buffer("_cached_R", R_mat, persistent=False)

    def clear_inference_cache(self) -> None:
        self._cached_R = None

    def _apply_stages(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        y = x.reshape(-1, self.n_blocks, self.block_size)
        T_flat = y.shape[0]
        n_factors = getattr(self, "n_factors", 1)
        for fac in range(n_factors):
            for s in range(self.n_stages):
                stride = 1 << s
                n_groups = self.block_size // (2 * stride)
                # Reshape into [T, K, n_groups, 2, stride]
                yg = y.reshape(T_flat, self.n_blocks, n_groups, 2, stride)
                a = yg[:, :, :, 0, :]
                b = yg[:, :, :, 1, :]
                th_idx = fac * self.n_stages + s
                th = self.thetas[th_idx].reshape(1, self.n_blocks, n_groups, stride).to(device=x.device, dtype=x.dtype)
                c = torch.cos(th)
                sn = torch.sin(th)
                a_new = c * a - sn * b
                b_new = sn * a + c * b
                y = torch.stack([a_new, b_new], dim=3).reshape(T_flat, self.n_blocks, self.block_size)
        return y.reshape(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if (not self.training) and (self._cached_R is not None):
            xb = x.reshape(-1, self.n_blocks, self.block_size)
            R_cast = self._cached_R if (self._cached_R.device == x.device and self._cached_R.dtype == x.dtype) else self._cached_R.to(device=x.device, dtype=x.dtype)
            out = torch.bmm(xb.transpose(0, 1), R_cast).transpose(0, 1)
            return out.reshape(orig_shape)
        return self._apply_stages(x)

    @torch.no_grad()
    def materialize_R(self) -> torch.Tensor:
        """Materialize exact [n_blocks, b, b] FP32 orthogonal matrices directly from self.thetas
        (bypassing any low-precision _cached_R inference buffer).
        """
        dev = self.thetas.device
        eye = torch.eye(self.block_size, device=dev, dtype=torch.float32)
        # Apply to standard basis vectors per block: input [b, n_blocks, b]
        basis = eye.unsqueeze(1).expand(self.block_size, self.n_blocks, self.block_size).reshape(self.block_size, self.dim)
        out = self._apply_stages(basis).reshape(self.block_size, self.n_blocks, self.block_size)
        return out.transpose(0, 1).contiguous()  # [n_blocks, b, b]

    @torch.no_grad()
    def ortho_error(self) -> float:
        R = self.materialize_R()
        eye = torch.eye(self.block_size, device=R.device, dtype=torch.float32).unsqueeze(0)
        err = torch.bmm(R.transpose(-1, -2), R) - eye
        return float(err.flatten(1).norm(dim=-1).max().item())

    @torch.no_grad()
    def min_det(self) -> float:
        return float(torch.linalg.det(self.materialize_R()).min().item())

    @torch.no_grad()
    def identity_deviation(self) -> float:
        return float(self.thetas.detach().abs().mean().item())


# ---------------------------------------------------------------------------
# 3. Post-Hadamard Cached Sibling Wrapper around Frozen M6 Lfm3Layer
# ---------------------------------------------------------------------------

def _ternary_linear_no_hadamard(mod: BalancedTernary2TritLinear, xr: torch.Tensor) -> torch.Tensor:
    """Execute BalancedTernary2TritLinear assuming H_hadamard was already applied to xr!"""
    if mod.block_Q is not None:
        xr = apply_block_orthogonal(xr, mod.block_Q, transpose=False)
    if xr.numel() == mod.in_features:
        y = mod._tmac_gemv_single(xr.reshape(-1), xr.dtype)
        return y.view(*xr.shape[:-1], mod.out_features)
    w = mod.dequantize(xr.dtype)
    return F.linear(xr, w)


class PositiveOutputScale(nn.Module):
    """Positive diagonal output scaling diag(exp(log_scale)) in R_{>0}^d (arXiv:2610.12728).

    Per Xiaoyu Li et al. (2026) Corollary II.6 + Proposition V.2 + Proposition II.9(b) (torus ladder):
      - Pure input-side orthogonal frames W_quant R^T preserve all singular values of W_quant and
        therefore cannot repair singular-value / norm drift caused by quantization pointing defect
        e = kappa(W_0) - W_0.
      - Composing a strictly positive diagonal output scale diag(s) with s = exp(log_s) > 0
        (initialized at log_s = 0 => s = 1, identity at start) strictly preserves every pairwise
        hyperspherical cosine angle between output neurons (cos'(w_i, w_j) = cos(w_i, w_j))
        while unlocking singular-value / norm recovery without modifying any frozen 2-trit weight.
    """

    def __init__(self, dim: int, clamp_log: float = 1.5):
        super().__init__()
        self.dim = int(dim)
        self.clamp_log = float(clamp_log)
        self.log_scale = nn.Parameter(torch.zeros(self.dim, dtype=torch.float32))

    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scale.clamp(-self.clamp_log, self.clamp_log))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.scales().to(device=x.device, dtype=x.dtype)
        return x * s

    @torch.no_grad()
    def identity_deviation(self) -> float:
        return float((self.scales() - 1.0).abs().mean().item())


class CachedSheafQOFTLfm3Layer(nn.Module):
    """Drop-in replacement for a frozen M6 Lfm3Layer that:
      1. Caches the exact Walsh-Hadamard transform H_2048 ONCE per sub-block:
         - operator_norm(h) -> H_2048 shared across (q_proj, k_proj, v_proj) [saves 2 H_2048/attn layer]
         - ffn_norm(h)      -> H_2048 shared across (w1, w3)                 [saves 1 H_2048/layer]
         This alone eliminates 46 redundant 2048x2048 Hadamard matmuls per token!
      2. Optionally attaches trainable orthogonal gauge frames (BlockSOFrame or ButterflyGivensFrame)
         in the post-Hadamard fiber while keeping ALL 2-trit weights AND group scales 100% frozen
         (strictly preserving Hyperspherical Energy of every pretrained ternary linear map!).
      3. Optionally attaches strictly positive diagonal output scales diag(s > 0) per sub-block
         (arXiv:2610.12728 Cor. II.6 / Prop. V.2 / Prop. II.9b), preserving neuron cosine angles
         while repairing quantization pointing-defect norm/singular-value drift.
    """

    def __init__(
        self,
        base_layer: Lfm3Layer,
        adapter_kind: str = "none",  # "none" | "so" | "butterfly"
        block_size: int = 64,
        adapt_op: bool = True,
        adapt_ffn: bool = True,
        adapt_w2: bool = False,
        separate_w1_w3: bool = False,
        use_positive_output_scale: bool = False,
        use_unitary_phase: bool = False,
        phase_bits: Optional[int] = None,
        phase_subpixels: int = 16,
        use_holonomic_su2: bool = False,
        use_spin_tower: bool = False,
        spin_l_max: int = 3,
        use_cp2_su3: bool = False,
        use_akorn_energy: bool = False,
    ):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.cfg = base_layer.cfg
        self.layer_idx = base_layer.layer_idx
        self.layer_type = base_layer.layer_type
        self.is_attn = base_layer.is_attn
        self.adapter_kind = adapter_kind
        self.separate_w1_w3 = separate_w1_w3
        self.use_positive_output_scale = bool(use_positive_output_scale)
        self.use_unitary_phase = bool(use_unitary_phase)
        self.phase_bits = phase_bits
        self.phase_subpixels = int(phase_subpixels)
        self.use_holonomic_su2 = bool(use_holonomic_su2)
        self.use_spin_tower = bool(use_spin_tower)
        self.spin_l_max = int(spin_l_max)
        self.use_cp2_su3 = bool(use_cp2_su3)
        self.use_akorn_energy = bool(use_akorn_energy)

        def _make_frame(dim: int) -> Optional[nn.Module]:
            if adapter_kind == "none":
                return None
            if adapter_kind == "so":
                return BlockSOFrame(dim, block_size=block_size)
            if adapter_kind == "butterfly":
                return ButterflyGivensFrame(dim, block_size=block_size)
            raise ValueError(f"Unknown adapter_kind={adapter_kind}")

        D = self.cfg.hidden_size
        D_ff = self.cfg.intermediate_size
        self.frame_op = _make_frame(D) if adapt_op else None
        self.frame_ffn = _make_frame(D) if (adapt_ffn and not separate_w1_w3) else None
        self.frame_w1 = _make_frame(D) if (adapt_ffn and separate_w1_w3) else None
        self.frame_w3 = _make_frame(D) if (adapt_ffn and separate_w1_w3) else None
        self.frame_w2 = _make_frame(D_ff) if adapt_w2 else None
        self.out_scale_op = PositiveOutputScale(D) if self.use_positive_output_scale else None
        self.out_scale_ffn = PositiveOutputScale(D) if self.use_positive_output_scale else None
        # Apply unitary SO(2)^k phase STRICTLY inside residual branches (op_out, ffn_out)
        # before the residual sum h = h + ..., preserving identity skip-connection & SO(32)/O3 sheaf transport!
        self.phase_op = (
            UnitaryPhaseLayerSO2(D, phase_bits=self.phase_bits, n_subpixels=self.phase_subpixels)
            if self.use_unitary_phase
            else None
        )
        self.phase_ffn = (
            UnitaryPhaseLayerSO2(D, phase_bits=self.phase_bits, n_subpixels=self.phase_subpixels)
            if self.use_unitary_phase
            else None
        )
        # Continuous non-Abelian holonomic control SU(2)^{D/4} -> SO(4)^{D/4} inside residual branches
        # (Zanardi & Rasetti quant-ph/9904011; Impens & Guery-Odelin 2605.28754v1 QGL)
        self.holo_op = HolonomicSU2GaugeLayer(D) if self.use_holonomic_su2 else None
        self.holo_ffn = HolonomicSU2GaugeLayer(D) if self.use_holonomic_su2 else None
        # v11.8 residual-branch Spin Tower (l=0..3, NequIP 2101.03164 + e3nn 2207.09453v1),
        # CP^2 = SU(3)/U(2) Kahler isometry (Brody & Hughston quant-ph/9906086; 2411.09521v3),
        # and AKOrN vector Kuramoto energy rotation on S^{N-1} (Miyato et al. 2410.13821v1)
        self.spin_op = SpinTowerEquivariantLayer(D, l_max=self.spin_l_max) if self.use_spin_tower else None
        self.spin_ffn = SpinTowerEquivariantLayer(D, l_max=self.spin_l_max) if self.use_spin_tower else None
        self.cp2_op = CP2SU3KahlerLayer(D) if self.use_cp2_su3 else None
        self.cp2_ffn = CP2SU3KahlerLayer(D) if self.use_cp2_su3 else None
        self.akorn_op = AKOrNEnergyRotationLayer(D, osc_dim=4, group_osc=4, n_steps=1) if self.use_akorn_energy else None
        self.akorn_ffn = AKOrNEnergyRotationLayer(D, osc_dim=4, group_osc=4, n_steps=1) if self.use_akorn_energy else None

    def gauge_frames(self) -> list[nn.Module]:
        out = []
        for f in (self.frame_op, self.frame_ffn, self.frame_w1, self.frame_w3, self.frame_w2):
            if f is not None:
                out.append(f)
        return out

    def output_scales(self) -> list[PositiveOutputScale]:
        out = []
        for s in (self.out_scale_op, self.out_scale_ffn):
            if s is not None:
                out.append(s)
        return out

    def phase_layers(self) -> list["UnitaryPhaseLayerSO2"]:
        out = []
        for p in (self.phase_op, self.phase_ffn):
            if p is not None:
                out.append(p)
        return out

    def holonomic_layers(self) -> list[HolonomicSU2GaugeLayer]:
        out = []
        for h in (self.holo_op, self.holo_ffn):
            if h is not None:
                out.append(h)
        return out

    def spin_tower_layers(self) -> list[SpinTowerEquivariantLayer]:
        return [m for m in (self.spin_op, self.spin_ffn) if m is not None]

    def cp2_su3_layers(self) -> list[CP2SU3KahlerLayer]:
        return [m for m in (self.cp2_op, self.cp2_ffn) if m is not None]

    def akorn_layers(self) -> list[AKOrNEnergyRotationLayer]:
        return [m for m in (self.akorn_op, self.akorn_ffn) if m is not None]

    @torch.no_grad()
    def mean_qgl_holonomy_norm(self) -> float:
        hl = self.holonomic_layers()
        if not hl:
            return 0.0
        return float(sum(h.qgl_holonomy_norm() for h in hl) / len(hl))

    def _forward_attn_cached(
        self,
        x_op: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        attn = self.base.self_attn
        B, T, _ = x_op.shape
        q_mod, k_mod, v_mod = attn.q_proj, attn.k_proj, attn.v_proj
        if (
            isinstance(q_mod, BalancedTernary2TritLinear)
            and isinstance(k_mod, BalancedTernary2TritLinear)
            and isinstance(v_mod, BalancedTernary2TritLinear)
            and q_mod.hadamard_block == k_mod.hadamard_block == v_mod.hadamard_block
            and q_mod.hadamard_block > 0
        ):
            # Compute H_2048 ONCE for all three projections!
            z = apply_block_hadamard(x_op, q_mod.hadamard_block)
            if self.frame_op is not None:
                z = self.frame_op(z)
            q_lin = _ternary_linear_no_hadamard(q_mod, z)
            k_lin = _ternary_linear_no_hadamard(k_mod, z)
            v_lin = _ternary_linear_no_hadamard(v_mod, z)
        else:
            z = self.frame_op(x_op) if self.frame_op is not None else x_op
            q_lin = q_mod(z)
            k_lin = k_mod(z)
            v_lin = v_mod(z)

        q = attn.q_norm(q_lin.view(B, T, attn.num_heads, attn.head_dim)).transpose(1, 2)
        k = attn.k_norm(k_lin.view(B, T, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
        v = v_lin.view(B, T, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            if attn.sliding_window is not None and k.shape[2] > attn.sliding_window:
                kv_cache["k"] = k[:, :, -attn.sliding_window :, :].contiguous()
                kv_cache["v"] = v[:, :, -attn.sliding_window :, :].contiguous()
            else:
                kv_cache["k"] = k
                kv_cache["v"] = v

        if attn.n_rep > 1:
            k_rep = k[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, k.shape[2], attn.head_dim).reshape(B, attn.num_heads, k.shape[2], attn.head_dim)
            v_rep = v[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, v.shape[2], attn.head_dim).reshape(B, attn.num_heads, v.shape[2], attn.head_dim)
        else:
            k_rep, v_rep = k, v

        attn_mask = make_causal_attn_mask(T, k_rep.shape[2], attn.sliding_window, x_op.device, q.dtype)
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=attn.scaling
        )
        attn_out = attn_out.transpose(1, 2).contiguous()
        # Gate uses original x_op (not Hadamard-rotated)
        gate = torch.sigmoid(attn.gate_proj(x_op)).unsqueeze(-1)
        attn_out = (attn_out * gate).reshape(B, T, attn.num_heads * attn.head_dim)
        return attn.o_proj(attn_out)

    def _forward_conv_cached(
        self,
        x_op: torch.Tensor,
        conv_cache: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        conv_blk = self.base.conv
        B, T, D = x_op.shape
        in_mod = conv_blk.in_proj
        if isinstance(in_mod, BalancedTernary2TritLinear) and in_mod.hadamard_block > 0:
            z = apply_block_hadamard(x_op, in_mod.hadamard_block)
            if self.frame_op is not None:
                z = self.frame_op(z)
            BCx = _ternary_linear_no_hadamard(in_mod, z).transpose(-1, -2)
        else:
            z = self.frame_op(x_op) if self.frame_op is not None else x_op
            BCx = in_mod(z).transpose(-1, -2)

        b_gate, c_gate, x_val = BCx.chunk(3, dim=-2)
        bx = b_gate * x_val

        if conv_cache is not None and "state" in conv_cache and T == 1:
            state = conv_cache["state"]
            window = torch.cat([state, bx], dim=-1)
            conv_cache["state"] = window[:, :, 1:].contiguous()
            w = conv_blk.conv.weight.squeeze(1).to(window.dtype)
            conv_out = (window * w.unsqueeze(0)).sum(dim=-1, keepdim=True)
        else:
            if conv_cache is not None:
                need = conv_blk.kernel_size - 1
                if T >= need:
                    conv_cache["state"] = bx[:, :, -need:].contiguous()
                else:
                    pad = torch.zeros(B, D, need - T, device=bx.device, dtype=bx.dtype)
                    conv_cache["state"] = torch.cat([pad, bx], dim=-1).contiguous()
            conv_out = F.conv1d(
                bx.to(conv_blk.conv.weight.dtype),
                conv_blk.conv.weight,
                conv_blk.conv.bias,
                padding=conv_blk.kernel_size - 1,
                groups=D,
            )[:, :, :T].to(bx.dtype)

        y = (c_gate * conv_out).transpose(-1, -2).contiguous()
        return conv_blk.out_proj(y)

    def _forward_ffn_cached(self, x_ffn: torch.Tensor) -> torch.Tensor:
        ffn = self.base.feed_forward
        w1, w3, w2 = ffn.w1, ffn.w3, ffn.w2
        if (
            isinstance(w1, BalancedTernary2TritLinear)
            and isinstance(w3, BalancedTernary2TritLinear)
            and w1.hadamard_block == w3.hadamard_block
            and w1.hadamard_block > 0
        ):
            # Compute H_2048 ONCE for BOTH w1 and w3!
            z = apply_block_hadamard(x_ffn, w1.hadamard_block)
            if self.separate_w1_w3:
                z1 = self.frame_w1(z) if self.frame_w1 is not None else z
                z3 = self.frame_w3(z) if self.frame_w3 is not None else z
                h1 = _ternary_linear_no_hadamard(w1, z1)
                h3 = _ternary_linear_no_hadamard(w3, z3)
            else:
                zf = self.frame_ffn(z) if self.frame_ffn is not None else z
                h1 = _ternary_linear_no_hadamard(w1, zf)
                h3 = _ternary_linear_no_hadamard(w3, zf)
        else:
            if self.separate_w1_w3:
                z1 = self.frame_w1(x_ffn) if self.frame_w1 is not None else x_ffn
                z3 = self.frame_w3(x_ffn) if self.frame_w3 is not None else x_ffn
                h1 = w1(z1)
                h3 = w3(z3)
            else:
                zf = self.frame_ffn(x_ffn) if self.frame_ffn is not None else x_ffn
                h1 = w1(zf)
                h3 = w3(zf)

        mid = F.silu(h1) * h3
        if self.frame_w2 is not None and isinstance(w2, BalancedTernary2TritLinear) and w2.hadamard_block > 0:
            zm = apply_block_hadamard(mid, w2.hadamard_block)
            zm = self.frame_w2(zm)
            return _ternary_linear_no_hadamard(w2, zm)
        if self.frame_w2 is not None:
            mid = self.frame_w2(mid)
        return w2(mid)

    def forward(
        self,
        h: torch.Tensor,
        rope_cache: Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]] = None,
        layer_cache: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        x_op = self.base.operator_norm(h)
        if self.is_attn:
            cos, sin = rope_cache[self.layer_type]
            op_out = self._forward_attn_cached(x_op, cos, sin, kv_cache=layer_cache)
        else:
            op_out = self._forward_conv_cached(x_op, conv_cache=layer_cache)
        if self.phase_op is not None:
            op_out = self.phase_op(op_out)
        if self.holo_op is not None:
            op_out = self.holo_op(op_out)
        if self.spin_op is not None:
            op_out = self.spin_op(op_out)
        if self.cp2_op is not None:
            op_out = self.cp2_op(op_out)
        if self.akorn_op is not None:
            op_out = self.akorn_op(op_out)
        if self.out_scale_op is not None:
            op_out = self.out_scale_op(op_out)
        if self.base.use_sandwich_norm:
            op_out = self.base.post_operator_norm(op_out)
        h = h + op_out

        ffn_out = self._forward_ffn_cached(self.base.ffn_norm(h))
        if self.phase_ffn is not None:
            ffn_out = self.phase_ffn(ffn_out)
        if self.holo_ffn is not None:
            ffn_out = self.holo_ffn(ffn_out)
        if self.spin_ffn is not None:
            ffn_out = self.spin_ffn(ffn_out)
        if self.cp2_ffn is not None:
            ffn_out = self.cp2_ffn(ffn_out)
        if self.akorn_ffn is not None:
            ffn_out = self.akorn_ffn(ffn_out)
        if self.out_scale_ffn is not None:
            ffn_out = self.out_scale_ffn(ffn_out)
        if self.base.use_sandwich_norm:
            ffn_out = self.base.post_ffn_norm(ffn_out)
        h = h + ffn_out
        return h


# ---------------------------------------------------------------------------
# 4. Hybrid On-Policy Variational Free-Energy + Active Sheaf Coboundary Loss
# ---------------------------------------------------------------------------

def compute_opd_sheaf_free_energy_loss(
    h_student_final: torch.Tensor,
    h_teacher_final: torch.Tensor,
    norm_layer: nn.Module,
    lm_head_w: torch.Tensor,
    stu_ckpts: Optional[list[torch.Tensor]] = None,
    ref_ckpts: Optional[list[torch.Tensor]] = None,
    is_student_onpolicy: bool = False,
    rev_kl_weight: float = 0.5,
    lambda_h: float = 0.35,
    lambda_sheaf: float = 0.25,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified Variational Free-Energy + Sheaf Coboundary Loss (lambda_ce = 0.0 per UPQ/OPD).

    - On teacher / WikiText-2 prefixes (is_student_onpolicy=False):
        Pure Forward KL: D_KL(p_T || p_S)
    - On TRUE student on-policy rollouts (is_student_onpolicy=True, arXiv:2609.26708):
        Hybrid Jeffreys Free Energy: (1 - w) * D_KL(p_T || p_S) + w * D_KL(p_S || p_T)
        where reverse KL D_KL(p_S || p_T) sharply suppresses exposure-bias drift tokens
        where the quantized student puts mass outside the BF16 teacher's support!
    - Active Sheaf Coboundary Alignment (arXiv:2511.11092, arXiv:2603.00824):
        Matches inter-block transport increments Delta h_m = h_{c_{m+1}} - h_{c_m} across
        the layer graph, directly suppressing proxy shearing (O2) and harmonic obstruction H^1_rel.
    """
    B, T, D = h_student_final.shape
    h_s_f = h_student_final.float()
    h_t_f = h_teacher_final.float()
    h_loss = (h_s_f - h_t_f).pow(2).mean() / h_t_f.pow(2).mean().clamp(min=1e-6)

    # Active Sheaf Coboundary Loss across checkpoint layer transitions
    sheaf_loss = h_student_final.new_tensor(0.0, dtype=torch.float32)
    if stu_ckpts is not None and ref_ckpts is not None and len(stu_ckpts) >= 2 and lambda_sheaf > 0.0:
        n_edges = len(stu_ckpts) - 1
        for m in range(n_edges):
            dh_s = (stu_ckpts[m + 1] - stu_ckpts[m]).float()
            dh_t = (ref_ckpts[m + 1] - ref_ckpts[m]).float()
            edge_err = (dh_s - dh_t).pow(2).mean() / dh_t.pow(2).mean().clamp(min=1e-6)
            sheaf_loss = sheaf_loss + edge_err / n_edges

    # Chunked full-vocabulary Forward & Reverse KL (32 tokens/chunk -> peak ~16 MB!)
    hs_norm = norm_layer(h_student_final).reshape(B * T, D)
    with torch.no_grad():
        ht_norm = norm_layer(h_teacher_final.to(dtype=h_student_final.dtype)).reshape(B * T, D)

    fwd_kl_sum = h_student_final.new_tensor(0.0, dtype=torch.float32)
    rev_kl_sum = h_student_final.new_tensor(0.0, dtype=torch.float32)
    n_toks = B * T
    chunk = 32
    for s in range(0, n_toks, chunk):
        e = min(s + chunk, n_toks)
        logits_s = F.linear(hs_norm[s:e], lm_head_w).float()
        with torch.no_grad():
            logits_t = F.linear(ht_norm[s:e], lm_head_w).float()
            log_pt = F.log_softmax(logits_t / temperature, dim=-1)
            pt = log_pt.exp()
        log_ps = F.log_softmax(logits_s / temperature, dim=-1)
        fwd_kl_sum = fwd_kl_sum + (pt * (log_pt - log_ps)).sum(dim=-1).sum() * (temperature * temperature)
        if is_student_onpolicy and rev_kl_weight > 0.0:
            ps = log_ps.exp()
            rev_kl_sum = rev_kl_sum + (ps * (log_ps - log_pt)).sum(dim=-1).sum() * (temperature * temperature)

    fwd_kl = fwd_kl_sum / max(n_toks, 1)
    rev_kl = rev_kl_sum / max(n_toks, 1)
    if is_student_onpolicy and rev_kl_weight > 0.0:
        kl_obj = (1.0 - rev_kl_weight) * fwd_kl + rev_kl_weight * rev_kl
    else:
        kl_obj = fwd_kl

    total = kl_obj + lambda_h * h_loss + lambda_sheaf * sheaf_loss
    return total, {
        "loss": float(total.detach().item()),
        "fwd_kl": float(fwd_kl.detach().item()),
        "rev_kl": float(rev_kl.detach().item()),
        "h_mse": float(h_loss.detach().item()),
        "sheaf_coboundary": float(sheaf_loss.detach().item()),
    }


# ---------------------------------------------------------------------------
# 4b. Multi-Objective Conflict-Averse Gradient (CAGrad K=2, arXiv:2110.14048v2)
#     & Greedy Top-2 Logit Margin Loss (arXiv:2609.26621v1 / arXiv:2612.16478v1)
# ---------------------------------------------------------------------------

def cagrad_2task_combine(
    g1: torch.Tensor,
    g2: torch.Tensor,
    c: float = 0.5,
    eps: float = 1e-12,
    scale_invariant: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact 1D dual solution for 2-objective Conflict-Averse Gradient Descent (CAGrad, NeurIPS 2021).

    When scale_invariant=True (default), normalizes g1, g2 to unit directions before solving the
    CAGrad dual and restores the primary task norm ||g1|| (or mean norm), preventing a dominant-scale
    loss (e.g. ||g_KL|| = 10 * ||g_sheaf||) from pushing the CAGrad ball outside the positive half-space
    of the smaller-norm objective. Guarantees <d*, g1> > 0 and <d*, g2> > 0 for any non-antiparallel pair.
    """
    g1f = g1.detach().float()
    g2f = g2.detach().float()
    n1 = float(g1f.norm().item())
    n2 = float(g2f.norm().item())
    if n1 < eps and n2 < eps:
        return torch.zeros_like(g1), {"cos_sim": 0.0, "t_opt": 0.5, "conflict": 0.0, "dot_g1": 0.0, "dot_g2": 0.0}
    if n2 < eps:
        return g1.clone(), {"cos_sim": 0.0, "t_opt": 1.0, "conflict": 0.0, "dot_g1": n1 * n1, "dot_g2": 0.0}
    if n1 < eps:
        return g2.clone(), {"cos_sim": 0.0, "t_opt": 0.0, "conflict": 0.0, "dot_g1": 0.0, "dot_g2": n2 * n2}

    dot12 = float((g1f * g2f).sum().item())
    cos_sim = dot12 / max(n1 * n2, eps)
    if scale_invariant:
        u1 = g1f / n1
        u2 = g2f / n2
        ref_scale = 0.5 * (n1 + n2)
    else:
        u1, u2 = g1f, g2f
        ref_scale = 1.0

    g0 = 0.5 * (u1 + u2)
    n0 = float(g0.norm().item())
    if n0 < eps or c <= 0.0:
        d_out = (g0 * ref_scale).to(dtype=g1.dtype)
        return d_out, {
            "cos_sim": cos_sim,
            "t_opt": 0.5,
            "conflict": float(dot12 < 0.0),
            "dot_g1": float((d_out.float() * g1f).sum().item()),
            "dot_g2": float((d_out.float() * g2f).sum().item()),
        }

    # Exact closed-form 1D dual minimization over t in [0, 1] on (u1, u2):
    # ||g_w(t)||^2 = A t^2 + 2 B t + C,  <g_w(t), g0> = alpha t + beta
    diff = u1 - u2
    A = float((diff * diff).sum().item())
    B = float((diff * u2).sum().item())
    C = float((u2 * u2).sum().item())
    alpha = float((diff * g0).sum().item())
    beta = float((u2 * g0).sum().item())
    phi = float(c) * n0

    def _dual_val(t: float) -> float:
        q = max(A * t * t + 2.0 * B * t + C, 0.0)
        return alpha * t + beta + phi * math.sqrt(q)

    candidates = [0.0, 1.0]
    if A > eps:
        t_vertex = -B / A
        if 0.0 < t_vertex < 1.0:
            candidates.append(t_vertex)
        disc_q = max(A * C - B * B, 0.0)
        denom = phi * phi - alpha * alpha
        if denom > eps and disc_q >= 0.0:
            u_mag = abs(alpha) * math.sqrt(disc_q / (A * denom))
            u_signed = -u_mag if alpha > 0.0 else (u_mag if alpha < 0.0 else 0.0)
            t_star = (u_signed - B) / A
            if 0.0 < t_star < 1.0:
                candidates.append(t_star)

    t_opt = min(candidates, key=_dual_val)
    gw = t_opt * u1 + (1.0 - t_opt) * u2
    nw = float(gw.norm().item())
    d_unit = g0 if nw < eps else (g0 + (phi / nw) * gw)
    d = d_unit * ref_scale

    return d.to(dtype=g1.dtype), {
        "cos_sim": cos_sim,
        "t_opt": float(t_opt),
        "conflict": float(dot12 < 0.0),
        "dot_g1": float((d * g1f).sum().item()),
        "dot_g2": float((d * g2f).sum().item()),
    }


def compute_top2_margin_loss(
    logits_s: torch.Tensor,
    logits_t: torch.Tensor,
    margin_tau: float = 2.0,
    focus_power: float = 1.0,
    beta_softplus: float = 4.0,
    top_k: int = 6,
    sharp_temp: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Top-K Sharpened KL + Soft Margin Distillation Loss (arXiv:2612.16478v1 OPQSpec + arXiv:2609.26621v1).

    Instead of an aggressive 2-logit hinge (which overfits the top-2 pair and degrades held-out
    greedy agreement), restricts sharpened KL (T=sharp_temp < 1) to the teacher's top-k
    candidate set (k=6 per OPQSpec Fatal Rejection diagnostics), concentrating gradients on
    the exact local ranking around the greedy argmax while preserving full-distribution calibration.
    """
    ls = logits_s.float().reshape(-1, logits_s.shape[-1])
    lt = logits_t.detach().float().reshape(-1, logits_t.shape[-1])
    k_eff = min(int(top_k), ls.shape[-1])
    topk_vals_t, topk_idx = torch.topk(lt, k=k_eff, dim=-1)
    topk_vals_s = torch.gather(ls, dim=-1, index=topk_idx)

    # Sharpened local KL over the teacher's top-k support (temp = sharp_temp)
    inv_t = 1.0 / max(float(sharp_temp), 0.1)
    log_pt_k = F.log_softmax(topk_vals_t * inv_t, dim=-1)
    log_ps_k = F.log_softmax(topk_vals_s * inv_t, dim=-1)
    loss = (log_pt_k.exp() * (log_pt_k - log_ps_k)).sum(dim=-1).mean() * (float(sharp_temp) ** 2)

    with torch.no_grad():
        m_t = (topk_vals_t[:, 0] - topk_vals_t[:, 1]).clamp(min=0.0)
        m_s = topk_vals_s[:, 0] - topk_vals_s[:, 1]
        top1_agree = float((ls.argmax(dim=-1) == topk_idx[:, 0]).float().mean().item())
        tight_mask = m_t < float(margin_tau)
        tight_agree = float((ls[tight_mask].argmax(dim=-1) == topk_idx[tight_mask, 0]).float().mean().item()) if tight_mask.any() else top1_agree
        mean_ms = float(m_s.mean().item())
        mean_mt = float(m_t.mean().item())
    return loss, {
        "margin_loss": float(loss.detach().item()),
        "top1_agree": top1_agree,
        "tight_margin_agree": tight_agree,
        "mean_student_margin": mean_ms,
        "mean_teacher_margin": mean_mt,
    }


def margin_gated_fp32_head_logits(
    h_norm: torch.Tensor,
    lm_head_w: torch.Tensor,
    margin_tau: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Margin-Gated FP32 lm_head Re-evaluation (Du et al., arXiv:2609.26621v1).

    Computes fast BF16 matmul logits first, identifies tokens whose top-2 logit margin
    m_12 = z_(1) - z_(2) falls below `margin_tau`, and selectively recomputes ONLY
    those boundary tokens in exact FP32 using the source-precision tensors to eliminate
    greedy temp=0 arithmetic flips at minimal overhead.
    """
    orig_shape = h_norm.shape[:-1]
    h_flat = h_norm.reshape(-1, h_norm.shape[-1])
    logits_low = F.linear(h_flat.to(torch.bfloat16), lm_head_w.to(torch.bfloat16))
    top2_vals = torch.topk(logits_low.float(), k=2, dim=-1).values
    margins = top2_vals[:, 0] - top2_vals[:, 1]
    tight = margins < float(margin_tau)

    logits_out = logits_low.float()
    n_tight = int(tight.sum().item())
    if n_tight > 0:
        logits_fp32_tight = F.linear(h_flat[tight].float(), lm_head_w.float())
        logits_out[tight] = logits_fp32_tight

    n_tot = max(int(h_flat.shape[0]), 1)
    return logits_out.reshape(*orig_shape, lm_head_w.shape[0]), {
        "n_tokens": float(n_tot),
        "n_tight_recomputed": float(n_tight),
        "tight_fraction": float(n_tight / n_tot),
    }


def compute_opqspec_cosine_loss(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
) -> torch.Tensor:
    """OPQSpec directional cosine loss (1 - cos(h_s, h_t)) (Ma et al., arXiv:2612.16478v1).

    Aligns student and teacher pre-head hidden directions across the full representation
    space (preserving full Fisher information for greedy argmax without overfitting only top-2 logits).
    """
    hs = h_student.float().reshape(-1, h_student.shape[-1])
    ht = h_teacher.detach().float().reshape(-1, h_teacher.shape[-1])
    return (1.0 - F.cosine_similarity(hs, ht, dim=-1)).mean()


def compute_opd_sheaf_cagrad_losses(
    h_student_final: torch.Tensor,
    h_teacher_final: torch.Tensor,
    norm_layer: nn.Module,
    lm_head_w: torch.Tensor,
    stu_ckpts: Optional[list[torch.Tensor]] = None,
    ref_ckpts: Optional[list[torch.Tensor]] = None,
    is_student_onpolicy: bool = False,
    rev_kl_weight: float = 0.5,
    lambda_h: float = 0.25,
    lambda_cos: float = 0.30,
    lambda_margin: float = 0.0,
    margin_tau: float = 2.0,
    temperature: float = 1.0,
    use_dirichlet_sheaf: bool = True,
    lambda_dirichlet: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Return decoupled (loss_task, loss_sheaf, metrics) for 2-objective CAGrad updates.

    - loss_task = KL(OPD) + lambda_h * h_MSE + lambda_cos * L_cosine(OPQSpec) [+ optional margin term]
    - loss_sheaf = inter-layer cellular sheaf coboundary + Orthogonal O(k)-bundle Sheaf Dirichlet
      Energy & 2-hop O3 holonomy (Bodnar et al. NeurIPS 2022, arXiv:2202.04579).
    - Also returns predictive entropies H(p_S), H(p_T) and free-energy diagnostics for
      ThermodynamicLearningTracker (Ito et al. 2024/2025, arXiv:2512.22890v1).
    """
    B, T, D = h_student_final.shape
    h_s_f = h_student_final.float()
    h_t_f = h_teacher_final.float()
    h_loss = (h_s_f - h_t_f).pow(2).mean() / h_t_f.pow(2).mean().clamp(min=1e-6)
    cos_loss = compute_opqspec_cosine_loss(h_s_f, h_t_f) if lambda_cos > 0.0 else h_student_final.new_tensor(0.0, dtype=torch.float32)

    sheaf_loss = h_student_final.new_tensor(0.0, dtype=torch.float32)
    dirichlet_m = {"dirichlet_1hop": 0.0, "holonomy_2hop_o3": 0.0, "sheaf_dirichlet_total": 0.0}
    if stu_ckpts is not None and ref_ckpts is not None and len(stu_ckpts) >= 2:
        n_edges = len(stu_ckpts) - 1
        for m in range(n_edges):
            dh_s = (stu_ckpts[m + 1] - stu_ckpts[m]).float()
            dh_t = (ref_ckpts[m + 1] - ref_ckpts[m]).float()
            edge_err = (dh_s - dh_t).pow(2).mean() / dh_t.pow(2).mean().clamp(min=1e-6)
            sheaf_loss = sheaf_loss + edge_err / n_edges
        if use_dirichlet_sheaf and lambda_dirichlet > 0.0:
            dir_loss, dirichlet_m = compute_orthogonal_sheaf_dirichlet_loss(
                stu_ckpts, ref_ckpts, proj_dim=min(32, D), lambda_holonomy_o3=0.5
            )
            sheaf_loss = sheaf_loss + float(lambda_dirichlet) * dir_loss

    hs_norm = norm_layer(h_student_final).reshape(B * T, D)
    with torch.no_grad():
        ht_norm = norm_layer(h_teacher_final.to(dtype=h_student_final.dtype)).reshape(B * T, D)

    fwd_kl_sum = h_student_final.new_tensor(0.0, dtype=torch.float32)
    rev_kl_sum = h_student_final.new_tensor(0.0, dtype=torch.float32)
    margin_sum = h_student_final.new_tensor(0.0, dtype=torch.float32)
    n_toks = B * T
    chunk = 32
    top1_hits = 0.0
    ent_s_sum = 0.0
    ent_t_sum = 0.0
    for s in range(0, n_toks, chunk):
        e = min(s + chunk, n_toks)
        logits_s = F.linear(hs_norm[s:e], lm_head_w).float()
        with torch.no_grad():
            logits_t = F.linear(ht_norm[s:e], lm_head_w).float()
            log_pt = F.log_softmax(logits_t / temperature, dim=-1)
            pt = log_pt.exp()
            top1_hits += float((logits_s.detach().argmax(dim=-1) == logits_t.argmax(dim=-1)).float().sum().item())
            ent_t_sum += float((-(pt * log_pt).sum(dim=-1)).sum().item())
        log_ps = F.log_softmax(logits_s / temperature, dim=-1)
        ps = log_ps.exp()
        with torch.no_grad():
            ent_s_sum += float((-(ps.detach() * log_ps.detach()).sum(dim=-1)).sum().item())
        fwd_kl_sum = fwd_kl_sum + (pt * (log_pt - log_ps)).sum(dim=-1).sum() * (temperature * temperature)
        if is_student_onpolicy and rev_kl_weight > 0.0:
            rev_kl_sum = rev_kl_sum + (ps * (log_ps - log_pt)).sum(dim=-1).sum() * (temperature * temperature)
        if lambda_margin > 0.0:
            ml, _ = compute_top2_margin_loss(logits_s, logits_t, margin_tau=margin_tau)
            margin_sum = margin_sum + ml * (e - s)

    fwd_kl = fwd_kl_sum / max(n_toks, 1)
    rev_kl = rev_kl_sum / max(n_toks, 1)
    margin_loss = margin_sum / max(n_toks, 1)
    ent_s = ent_s_sum / max(n_toks, 1)
    ent_t = ent_t_sum / max(n_toks, 1)
    kl_obj = ((1.0 - rev_kl_weight) * fwd_kl + rev_kl_weight * rev_kl) if (is_student_onpolicy and rev_kl_weight > 0.0) else fwd_kl
    loss_task = kl_obj + lambda_h * h_loss + lambda_cos * cos_loss + lambda_margin * margin_loss
    return loss_task, sheaf_loss, {
        "loss_task": float(loss_task.detach().item()),
        "loss_sheaf": float(sheaf_loss.detach().item()),
        "fwd_kl": float(fwd_kl.detach().item()),
        "rev_kl": float(rev_kl.detach().item()),
        "h_mse": float(h_loss.detach().item()),
        "cos_loss": float(cos_loss.detach().item()),
        "margin_loss": float(margin_loss.detach().item()),
        "top1_agree": float(top1_hits / max(n_toks, 1)),
        "entropy_student": float(ent_s),
        "entropy_teacher": float(ent_t),
        "entropy_ratio": float(ent_s / max(ent_t, 1e-6)),
        "sheaf_dirichlet": float(dirichlet_m["dirichlet_1hop"]),
        "sheaf_holonomy_o3": float(dirichlet_m["holonomy_2hop_o3"]),
    }


# ---------------------------------------------------------------------------
# 5. Orientation-Preserving Kabsch SO(k) Sheaf Audit + O2 Shearing + O3 Holonomy
# ---------------------------------------------------------------------------

def kabsch_so_procrustes(X: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, float, float, bool]:
    """Orientation-preserving Special Orthogonal Procrustes (Kabsch-Umeyama, SO(k)).

    Solves min_{R in SO(k)} ||X R - Y||_F while reporting:
      - R_so: exact proper rotation in SO(k) (det = +1)
      - sigma_min_rel: sigma_min(M) / sigma_max(M) (Higham 1986 polar stability, arXiv:2603.00824)
      - raw_det: determinant of unconstrained O(k) polar factor U V^T (+1 or -1)
      - was_reflected: True if unconstrained O(k) had det < 0
    """
    M = X.T @ Y
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    R_raw = U @ Vh
    raw_det = float(torch.linalg.det(R_raw).item())
    was_reflected = raw_det < 0.0
    if was_reflected:
        U_fix = U.clone()
        U_fix[:, -1] *= -1.0
        R_so = U_fix @ Vh
    else:
        R_so = R_raw
    sigma_min_rel = float((S[-1] / S[0].clamp(min=1e-12)).item())
    return R_so, sigma_min_rel, raw_det, was_reflected


def audit_so_sheaf_coherence_v5(
    snaps_ref: list[torch.Tensor],
    snaps_stu: list[torch.Tensor],
    proj_dim: int = 64,
    cond_dim: int = 32,
) -> dict:
    """Comprehensive Cellular Sheaf SO(k)-bundle coherence audit fixing the v4 O(64) reflection bug.

    Computes on the shared reference PCA fiber bases P_l:
      1. Orientation-preserving Kabsch SO(k) transport distance & Proxy Shearing O2
         D_shear = ||R_stu - R_ref||_F / (2 * sqrt(k)) at BOTH full k=64 and well-conditioned k=32.
      2. Explicit count of raw O(k) reflection mismatches (det(R_stu_raw) != det(R_ref_raw)),
         directly diagnosing the artificial ~0.25 spikes observed in v4!
      3. Relative sheaf coboundary residual & excess Dirichlet energy under R_ref.
      4. 2-step triangle cycle holonomy defect O3 (arXiv:2603.00824, arXiv:2607.19514):
         H_l = R_{l->l+2}^T R_{l+1->l+2} R_{l->l+1} in SO(k), measuring excess loop twist
         D_hol_diff = ||H_l^stu - H_l^ref||_F / sqrt(2k).
    """
    def _run_dim(k: int) -> dict:
        L = len(snaps_ref)
        Z_ref, Z_stu = [], []
        for l in range(L):
            Xr = snaps_ref[l].float()
            mu = Xr.mean(dim=0, keepdim=True)
            Xrc = Xr - mu
            _, _, Vh = torch.linalg.svd(Xrc, full_matrices=False)
            P = Vh[:k].T
            Z_ref.append(Xrc @ P)
            Z_stu.append((snaps_stu[l].float() - mu) @ P)

        R_ref_list, R_stu_list = [], []
        per_edge = []
        n_raw_det_mismatch = 0

        for l in range(L - 1):
            R_ref, smin_ref, det_ref, _ = kabsch_so_procrustes(Z_ref[l], Z_ref[l + 1])
            R_stu, smin_stu, det_stu, _ = kabsch_so_procrustes(Z_stu[l], Z_stu[l + 1])
            R_ref_list.append(R_ref)
            R_stu_list.append(R_stu)

            # Compare raw O(k) reflection flip against SO(k) Kabsch
            M_ref = Z_ref[l].T @ Z_ref[l + 1]
            Ur, _, Vhr = torch.linalg.svd(M_ref, full_matrices=False)
            R_ref_raw = Ur @ Vhr
            M_stu = Z_stu[l].T @ Z_stu[l + 1]
            Us, _, Vhs = torch.linalg.svd(M_stu, full_matrices=False)
            R_stu_raw = Us @ Vhs
            raw_dist = float((R_stu_raw - R_ref_raw).norm().item() / math.sqrt(k))
            det_mismatch = (det_ref * det_stu) < 0.0
            if det_mismatch:
                n_raw_det_mismatch += 1

            so_dist = float((R_stu - R_ref).norm().item() / math.sqrt(k))
            weighted_so_dist = float(
                (Z_ref[l] @ (R_stu - R_ref)).norm().item() / Z_ref[l].norm().clamp(min=1e-8).item()
            )
            d_shear = 0.5 * so_dist  # O2 Proxy Shearing in [0, 1] (arXiv:2603.00824)
            res_ref = float((Z_ref[l] @ R_ref - Z_ref[l + 1]).norm().item() / Z_ref[l + 1].norm().clamp(min=1e-8).item())
            res_stu = float((Z_stu[l] @ R_ref - Z_stu[l + 1]).norm().item() / Z_stu[l + 1].norm().clamp(min=1e-8).item())

            per_edge.append({
                "edge": f"L{l}->L{l+1}",
                "so_transport_dist": round(so_dist, 4),
                "weighted_so_transport_dist": round(weighted_so_dist, 4),
                "raw_ok_dist": round(raw_dist, 4),
                "raw_det_mismatch": bool(det_mismatch),
                "d_shear_O2": round(d_shear, 4),
                "sigma_min_rel_ref": round(smin_ref, 5),
                "ref_coboundary_rel": round(res_ref, 4),
                "stu_coboundary_under_ref_R": round(res_stu, 4),
                "excess_sheaf_coboundary": round(res_stu - res_ref, 4),
            })

        # 2-step triangle holonomy defect O3 + Exact Discrete Helmholtz-Hodge & Generalized R-index
        # (Bahl et al. arXiv:2508.12973v1 Eq. 8; simplicial complex of 1-hop + 2-hop edges & triangles)
        from src.categorical_phase_hybrid import discrete_hodge_decomposition

        hol_ref_vals, hol_stu_vals, hol_diff_vals = [], [], []
        R_ref_2_list, R_stu_2_list = [], []
        eye_k = torch.eye(k, dtype=torch.float32)
        for l in range(L - 2):
            R_ref_2, _, _, _ = kabsch_so_procrustes(Z_ref[l], Z_ref[l + 2])
            R_stu_2, _, _, _ = kabsch_so_procrustes(Z_stu[l], Z_stu[l + 2])
            R_ref_2_list.append(R_ref_2)
            R_stu_2_list.append(R_stu_2)
            # Parallel transport along l -> l+1 -> l+2 is R_{l->l+1} @ R_{l+1->l+2} (row-vector convention Z_l R = Z_{l+1})
            H_ref = R_ref_list[l] @ R_ref_list[l + 1] @ R_ref_2.T
            H_stu = R_stu_list[l] @ R_stu_list[l + 1] @ R_stu_2.T
            hol_ref_vals.append(float((H_ref - eye_k).norm().item() / math.sqrt(2.0 * k)))
            hol_stu_vals.append(float((H_stu - eye_k).norm().item() / math.sqrt(2.0 * k)))
            hol_diff_vals.append(float((H_stu - H_ref).norm().item() / math.sqrt(2.0 * k)))

        # Build simplicial complex: V = {0..L-1}, E = (L-1) 1-hop edges + (L-2) 2-hop edges, F = (L-2) triangles
        hodge_r_index = 0.0
        hodge_grad_frac = 0.0
        hodge_curl_frac = 0.0
        hodge_ortho_err = 0.0
        if L >= 3:
            n_e1 = L - 1
            n_e2 = L - 2
            n_edges_tot = n_e1 + n_e2
            B1 = torch.zeros(L, n_edges_tot, dtype=torch.float64)
            B2 = torch.zeros(n_edges_tot, n_e2, dtype=torch.float64)
            for l in range(n_e1):
                B1[l, l] = -1.0
                B1[l + 1, l] = +1.0
            for l in range(n_e2):
                e2_idx = n_e1 + l
                B1[l, e2_idx] = -1.0
                B1[l + 2, e2_idx] = +1.0
                # Boundary of triangle (l, l+1, l+2): +e(l,l+1) + e(l+1,l+2) - e(l,l+2)
                B2[l, l] = +1.0
                B2[l + 1, l] = +1.0
                B2[e2_idx, l] = -1.0
            # Exact Lie-algebra transport displacement 1-cochain omega_e = log(R_stu @ R_ref^T) in so(k)
            tri_i, tri_j = torch.triu_indices(k, k, offset=1)
            omega_rows = []
            for R_s, R_r in list(zip(R_stu_list, R_ref_list)) + list(zip(R_stu_2_list, R_ref_2_list)):
                D_rot = R_s.double() @ R_r.double().T
                log_D = so_matrix_log(D_rot)
                omega_rows.append(log_D[tri_i, tri_j])
            omega_mat = torch.stack(omega_rows, dim=0)  # [n_edges_tot, k*(k-1)/2]
            hodge = discrete_hodge_decomposition(B1, B2, omega_mat)
            hodge_r_index = hodge.r_index
            hodge_grad_frac = hodge.grad_energy_frac
            hodge_curl_frac = hodge.curl_energy_frac
            hodge_ortho_err = hodge.orthogonality_error

        n_e = len(per_edge)
        return {
            "proj_dim": k,
            "mean_so_transport_dist": round(sum(e["so_transport_dist"] for e in per_edge) / n_e, 4),
            "late_L19_23_so_transport_dist": round(sum(e["so_transport_dist"] for e in per_edge[-4:]) / 4.0, 4),
            "mean_weighted_so_transport_dist": round(sum(e["weighted_so_transport_dist"] for e in per_edge) / n_e, 4),
            "late_L19_23_weighted_so_transport_dist": round(sum(e["weighted_so_transport_dist"] for e in per_edge[-4:]) / 4.0, 4),
            "mean_raw_ok_dist": round(sum(e["raw_ok_dist"] for e in per_edge) / n_e, 4),
            "n_raw_det_mismatches": int(n_raw_det_mismatch),
            "mean_d_shear_O2": round(sum(e["d_shear_O2"] for e in per_edge) / n_e, 4),
            "mean_excess_sheaf_coboundary": round(sum(e["excess_sheaf_coboundary"] for e in per_edge) / n_e, 4),
            "late_L19_23_excess_sheaf_coboundary": round(sum(e["excess_sheaf_coboundary"] for e in per_edge[-4:]) / 4.0, 4),
            "mean_holonomy_ref_O3": round(sum(hol_ref_vals) / max(len(hol_ref_vals), 1), 4),
            "mean_holonomy_stu_O3": round(sum(hol_stu_vals) / max(len(hol_stu_vals), 1), 4),
            "mean_holonomy_diff_O3": round(sum(hol_diff_vals) / max(len(hol_diff_vals), 1), 4),
            "hodge_r_index": round(hodge_r_index, 4),
            "hodge_grad_energy_frac": round(hodge_grad_frac, 4),
            "hodge_curl_energy_frac": round(hodge_curl_frac, 4),
            "hodge_ortho_err": float(f"{hodge_ortho_err:.3e}"),
            "per_edge": per_edge,
        }

    return {
        f"SO_{proj_dim}": _run_dim(proj_dim),
        f"SO_{cond_dim}_conditioned": _run_dim(cond_dim),
    }


# ---------------------------------------------------------------------------
# 6. v9 Inter-Pillar Bridges (Oriental + Western Primary Literature):
#    - Ito, Maekawa, Nagayama, Dechant & Yoshimura (arXiv:2512.22890v1, 2025) &
#      Ito (Information Geometry 2024, arXiv:2209.00527v9): Pythagorean Excess vs
#      Housekeeping dissipation split + Fisher Thermodynamic Speed Limit tracker
#    - Amari, Karakida & Oizumi (AISTATS 2019, arXiv:1808.07172v1): Fisher Natural
#      Gradient preconditioner with Fisher-Rao trust region
#    - Bodnar, Di Giovanni, Chamberlain, Lio & Bronstein (NeurIPS 2022, arXiv:2202.04579):
#      Orthogonal O(d)-bundle Sheaf Dirichlet Energy + 2-hop O3 holonomy loss
#    - Weiyang Liu et al. (NeurIPS 2018, arXiv:1805.09298): Minimum Hyperspherical
#      Energy (MHE) angular-diversity drift sensor & guard
# ---------------------------------------------------------------------------

class ThermodynamicLearningTracker:
    """Real-time Energy <-> Learning telemetry (Ito et al. 2024/2025 + Amari 2019).

    Tracks every optimization step under the empirical Fisher metric G_t:
      - Total Fisher action:     A_t = <dtheta_t, G_t dtheta_t>
      - Pythagorean split:       A_t = A_ex_t + A_hk_t,  <f_ex, f_hk>_{G_t} = 0
        where f_ex is the projection of dtheta_t along the Fisher-steepest free-energy
        descent direction (-G_t^{-1} grad F_t) and f_hk is the orthogonal cyclic/wasted
        component that dissipates action without decreasing free energy.
      - Step thermodynamic efficiency: eta_thermo = A_ex_t / max(A_t, eps) in [0, 1]
      - Signed descent alignment:      cos_F = <-grad F_t, dtheta_t> / (||grad F_t||_{G^{-1}} ||dtheta_t||_G)
      - Predictive entropy balance:    H(p_S) vs H(p_T) (catches greedy entropy collapse)
      - Integrated geodesic efficiency across steps: ||theta_T - theta_0||_G^2 / (T * sum A_t)
    """

    def __init__(self, ema_beta: float = 0.9, damping: float = 1e-4):
        self.ema_beta = float(ema_beta)
        self.damping = float(damping)
        self.fisher_ema: Optional[torch.Tensor] = None
        self.theta_start: Optional[torch.Tensor] = None
        self.theta_prev: Optional[torch.Tensor] = None
        self.total_action: float = 0.0
        self.total_excess_action: float = 0.0
        self.total_housekeeping_action: float = 0.0
        self.steps: int = 0
        self.last_metric_mode: str = "fallback_abs_grad"
        self.last_sgd_anisotropy: dict[str, float] = {}
        self.history: list[dict[str, float]] = []

    def _flat_params(self, params: list[nn.Parameter]) -> torch.Tensor:
        return torch.cat([p.detach().float().reshape(-1) for p in params], dim=0)

    def _flat_grads(self, params: list[nn.Parameter]) -> torch.Tensor:
        vecs = []
        for p in params:
            if p.grad is None:
                vecs.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
            else:
                vecs.append(p.grad.detach().float().reshape(-1))
        return torch.cat(vecs, dim=0)

    def begin_step(
        self,
        params: list[nn.Parameter],
        grad_free_energy: Optional[torch.Tensor] = None,
        true_fisher_diag: Optional[torch.Tensor] = None,
        micro_grads: Optional[list[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Record pre-step theta and update Fisher metric G_t (exact true Fisher if given, else explicit fallback)."""
        theta_now = self._flat_params(params)
        g_now = grad_free_energy.detach().float().reshape(-1) if grad_free_energy is not None else self._flat_grads(params)
        if true_fisher_diag is not None:
            f_now = true_fisher_diag.detach().float().reshape(-1).to(device=theta_now.device)
            self.last_metric_mode = "true_fisher"
        else:
            f_now = g_now.abs()
            self.last_metric_mode = "fallback_abs_grad"
        if micro_grads is not None and len(micro_grads) >= 2:
            self.last_sgd_anisotropy = compute_sgd_noise_anisotropy(micro_grads)
        if self.fisher_ema is None or self.fisher_ema.shape != f_now.shape:
            self.fisher_ema = f_now.clone()
            self.theta_start = theta_now.clone()
        else:
            self.fisher_ema.mul_(self.ema_beta).add_(f_now, alpha=1.0 - self.ema_beta)
        self.theta_prev = theta_now
        return theta_now, g_now

    def end_step(
        self,
        params: list[nn.Parameter],
        grad_free_energy: torch.Tensor,
        free_energy_before: float,
        free_energy_after: Optional[float] = None,
        student_entropy: Optional[float] = None,
        teacher_entropy: Optional[float] = None,
    ) -> dict[str, float]:
        """Compute exact Pythagorean excess/housekeeping Fisher action split after opt.step()."""
        assert self.theta_prev is not None and self.fisher_ema is not None
        theta_new = self._flat_params(params)
        dtheta = theta_new - self.theta_prev
        g = grad_free_energy.detach().float().reshape(-1)
        G = self.fisher_ema + self.damping
        inv_G = 1.0 / G

        # Steepest descent direction in Fisher Riemannian geometry (Amari 1998/2019): u_nat = -G^{-1} g
        u_nat = -inv_G * g
        # Inner product in G-metric: <a, b>_G = sum(G * a * b)
        # Note: <dtheta, u_nat>_G = -<dtheta, g> (exact first-order free-energy drop!)
        action_tot = float((G * dtheta * dtheta).sum().item())
        u_nat_norm_sq = float((G * u_nat * u_nat).sum().item())  # = g^T G^{-1} g
        proj_num = float((G * dtheta * u_nat).sum().item())       # = -g^T dtheta

        if action_tot > 1e-18 and u_nat_norm_sq > 1e-18:
            alpha_ex = proj_num / u_nat_norm_sq
            f_ex = alpha_ex * u_nat
            f_hk = dtheta - f_ex
            action_ex = float((G * f_ex * f_ex).sum().item())
            action_hk = float((G * f_hk * f_hk).sum().item())
            ortho_check = abs(float((G * f_ex * f_hk).sum().item())) / max(action_tot, 1e-18)
            cos_fisher = proj_num / math.sqrt(action_tot * u_nat_norm_sq)
            eta_thermo = action_ex / action_tot if proj_num > 0.0 else 0.0
        else:
            action_ex = 0.0
            action_hk = 0.0
            ortho_check = 0.0
            cos_fisher = 0.0
            eta_thermo = 0.0

        self.steps += 1
        self.total_action += action_tot
        self.total_excess_action += action_ex
        self.total_housekeeping_action += action_hk

        disp = theta_new - self.theta_start
        chord_sq = float((G * disp * disp).sum().item())
        geodesic_eff = chord_sq / max(self.steps * self.total_action, 1e-18)
        df_predicted = proj_num
        df_actual = (float(free_energy_before) - float(free_energy_after)) if free_energy_after is not None else df_predicted
        ent_ratio = (float(student_entropy) / max(float(teacher_entropy), 1e-6)) if (student_entropy is not None and teacher_entropy is not None) else 1.0
        direction_ok = bool(cos_fisher > 0.0 and 0.5 <= ent_ratio <= 2.0)

        rec = {
            "step": float(self.steps),
            "fisher_action_total": action_tot,
            "fisher_action_excess": action_ex,
            "fisher_action_housekeeping": action_hk,
            "pythagorean_ortho_err": ortho_check,
            "thermo_efficiency_eta": eta_thermo,
            "geodesic_efficiency": min(geodesic_eff, 1.0),
            "fisher_descent_cos": cos_fisher,
            "df_predicted": df_predicted,
            "df_actual": df_actual,
            "entropy_ratio_s_over_t": ent_ratio,
            "direction_ok": float(direction_ok),
            "fisher_metric_mode": self.last_metric_mode,
            "sgd_noise_eff_rank_ratio": float(self.last_sgd_anisotropy.get("eff_rank_ratio", 1.0)),
        }
        self.history.append(rec)
        return rec


class FisherNaturalPreconditioner:
    """Riemannian Natural Gradient preconditioner with Fisher-Rao trust region
    (Amari, Karakida & Oizumi, AISTATS 2019, arXiv:1808.07172v1 + Martens 2020 JMLR).

    Uses exact/true diagonal Fisher curvature G_true when supplied (g_nat = (G_true + damping)^{-1} g),
    or a curvature-consistent RMS Fisher proxy G_eff = sqrt(EMA(g^2)) + damping when only loss
    gradients are available (avoiding the well-known 1/g divergence of raw empirical g^2 near minima).
    Enforces a Fisher-Rao trust region ds = sqrt(lr^2 * g_nat^T G g_nat) <= max_fisher_step.
    """

    def __init__(self, ema_beta: float = 0.9, damping: float = 1e-3, max_fisher_step: float = 0.35):
        self.ema_beta = float(ema_beta)
        self.damping = float(damping)
        self.max_fisher_step = float(max_fisher_step)
        self.fisher_ema: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def precondition_grads(
        self,
        params: list[nn.Parameter],
        lr: float = 1.0,
        true_fisher_diag: Optional[list[torch.Tensor]] = None,
    ) -> dict[str, float]:
        ds_sq = 0.0
        nat_grads: list[tuple[nn.Parameter, torch.Tensor]] = []
        used_true_fisher = False
        for idx, p in enumerate(params):
            if p.grad is None:
                continue
            gf = p.grad.detach().float()
            pid = id(p)
            if true_fisher_diag is not None and idx < len(true_fisher_diag) and true_fisher_diag[idx] is not None:
                used_true_fisher = True
                f_cur = true_fisher_diag[idx].detach().float().to(device=gf.device)
                if pid not in self.fisher_ema or self.fisher_ema[pid].shape != gf.shape:
                    self.fisher_ema[pid] = f_cur.clone()
                else:
                    self.fisher_ema[pid].mul_(self.ema_beta).add_(f_cur, alpha=1.0 - self.ema_beta)
                G = self.fisher_ema[pid] + self.damping
            else:
                if pid not in self.fisher_ema or self.fisher_ema[pid].shape != gf.shape:
                    self.fisher_ema[pid] = (gf * gf).clone()
                else:
                    self.fisher_ema[pid].mul_(self.ema_beta).addcmul_(gf, gf, value=1.0 - self.ema_beta)
                G = torch.sqrt(self.fisher_ema[pid].clamp(min=0.0)) + self.damping
            gnat = gf / G
            ds_sq += float((G * (lr * gnat) * (lr * gnat)).sum().item())
            nat_grads.append((p, gnat))

        ds = math.sqrt(max(ds_sq, 0.0))
        scale = min(1.0, self.max_fisher_step / max(ds, 1e-12)) if self.max_fisher_step > 0.0 else 1.0
        for p, gnat in nat_grads:
            p.grad.copy_((gnat * scale).to(dtype=p.grad.dtype))
        return {
            "fisher_step_ds": ds,
            "trust_region_scale": scale,
            "fisher_metric_mode": "true_fisher" if used_true_fisher else "fallback_rms",
        }


def compute_hyperspherical_energy_drift(
    w_curr: torch.Tensor,
    w_ref: Optional[torch.Tensor] = None,
    s: float = 2.0,
    max_neurons: int = 128,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute Minimum Hyperspherical Energy E_s (Weiyang Liu et al., NeurIPS 2018, arXiv:1805.09298)
    and pairwise angular/energy drift against reference weight rows W_ref.
    """
    with torch.no_grad():
        wc = w_curr.detach().float()
        if wc.ndim > 2:
            wc = wc.reshape(wc.shape[0], -1)
        if wc.shape[0] > max_neurons:
            idx = torch.linspace(0, wc.shape[0] - 1, max_neurons, device=wc.device).long()
            wc = wc[idx]
            wr = w_ref.detach().float().reshape(w_ref.shape[0], -1)[idx] if w_ref is not None else None
        else:
            wr = w_ref.detach().float().reshape(w_ref.shape[0], -1) if w_ref is not None else None

        def _mhe(W: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
            Wn = F.normalize(W, p=2, dim=-1, eps=eps)
            cos_mat = (Wn @ Wn.T).clamp(-1.0, 1.0)
            dist_sq = (2.0 - 2.0 * cos_mat).clamp(min=eps)
            n = W.shape[0]
            mask = ~torch.eye(n, dtype=torch.bool, device=W.device)
            pair_e = dist_sq[mask].pow(-0.5 * float(s))
            return float(pair_e.mean().item()), cos_mat, pair_e

        mhe_curr, cos_curr, pair_curr = _mhe(wc)
        out = {
            "mhe_curr": mhe_curr,
            "mhe_ref": mhe_curr,
            "mhe_drift_rel": 0.0,
            "mhe_pair_rms_rel": 0.0,
            "max_cosine_drift": 0.0,
        }
        if wr is not None:
            mhe_ref, cos_ref, pair_ref = _mhe(wr)
            out["mhe_ref"] = mhe_ref
            out["mhe_drift_rel"] = float((mhe_curr - mhe_ref) / max(abs(mhe_ref), eps))
            out["mhe_pair_rms_rel"] = float(
                (pair_curr - pair_ref).pow(2).mean().sqrt().item() / max(pair_ref.pow(2).mean().sqrt().item(), eps)
            )
            out["max_cosine_drift"] = float((cos_curr - cos_ref).abs().max().item())
        return out


SHEAF_CKPT_LAYERS_DENSE = (5, 6, 11, 12, 17, 19, 20, 23)


def compute_hyperspherical_energy_loss(
    w_curr: torch.Tensor,
    w_ref: Optional[torch.Tensor] = None,
    s: float = 2.0,
    half_space: bool = True,
    max_neurons: int = 128,
    eps: float = 1e-5,
    sample_mode: str = "random",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable Minimum Hyperspherical Energy (MHE) & Half-Space MHE loss
    (Weiyang Liu et al., NeurIPS 2018, arXiv:1805.09298v4).

    With half_space=True, forms virtual antipodal pairs {w_hat_k, -w_hat_k} so collinear
    antiparallel neurons (w_hat_i = -w_hat_j) are explicitly penalized rather than treated
    as maximally separated. Uses unbiased Monte Carlo row subsampling (sample_mode='random')
    by default so every neuron is covered across steps instead of fixing 64 linspace rows.
    """
    wc = w_curr.float()
    if wc.ndim > 2:
        wc = wc.reshape(wc.shape[0], -1)
    if wc.shape[0] > max_neurons:
        if sample_mode == "linspace":
            idx = torch.linspace(0, wc.shape[0] - 1, max_neurons, device=wc.device).long()
        else:
            idx = torch.randperm(wc.shape[0], device=wc.device)[:max_neurons]
        wc = wc[idx]
        wr = w_ref.detach().float().reshape(w_ref.shape[0], -1)[idx] if w_ref is not None else None
    else:
        wr = w_ref.detach().float().reshape(w_ref.shape[0], -1) if w_ref is not None else None

    def _hs_energy(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Wn = F.normalize(W, p=2, dim=-1, eps=eps)
        cos_mat = (Wn @ Wn.T).clamp(-1.0 + eps, 1.0 - eps)
        n = Wn.shape[0]
        mask = ~torch.eye(n, dtype=torch.bool, device=Wn.device)
        d_pos_sq = (2.0 - 2.0 * cos_mat[mask]).clamp(min=eps)
        e_pos = d_pos_sq.pow(-0.5 * float(s)).mean()
        if not half_space:
            return e_pos, cos_mat
        # Half-space virtual antipodes {w_hat_k, -w_hat_k}: cross-distances ||w_i - (-w_j)||^2 = 2 + 2 cos(w_i, w_j)
        # Exclude self-antipode (i == j, constant distance 2) so gradient focuses strictly on i != j collinearity.
        d_neg_sq = (2.0 + 2.0 * cos_mat[mask]).clamp(min=eps)
        e_hs = 0.5 * (e_pos + d_neg_sq.pow(-0.5 * float(s)).mean())
        return e_hs, cos_mat

    e_curr, cos_curr = _hs_energy(wc)
    if wr is not None:
        with torch.no_grad():
            e_ref, cos_ref = _hs_energy(wr)
        excess_mhe = F.relu(e_curr - e_ref) / e_ref.clamp(min=eps)
        # Dimensionless relative Frobenius Gram-cosine distortion (O(1) scale regardless of neuron count N)
        cos_rel = (cos_curr - cos_ref).pow(2).sum() / cos_ref.pow(2).sum().clamp(min=eps)
        loss = excess_mhe + cos_rel
        return loss, {
            "mhe_curr": float(e_curr.detach().item()),
            "mhe_ref": float(e_ref.detach().item()),
            "mhe_excess_rel": float(excess_mhe.detach().item()),
            "mhe_cos_rel": float(cos_rel.detach().item()),
        }
    return e_curr, {
        "mhe_curr": float(e_curr.detach().item()),
        "mhe_ref": float(e_curr.detach().item()),
        "mhe_excess_rel": 0.0,
        "mhe_cos_mse": 0.0,
    }


def build_normalized_sheaf_laplacian(F_edges: list[torch.Tensor]) -> torch.Tensor:
    """Construct exact Normalized Orthogonal Sheaf Laplacian Delta_F = D^{-1/2} L_F D^{-1/2}
    for an M-node linear layer chain with orthogonal O(k)-bundle restriction maps F_{m->m+1}
    (Bodnar, Di Giovanni, Chamberlain, Lio & Bronstein, NeurIPS 2022, arXiv:2202.04579 Def. 2).

    For edge e = (m, m+1): F_{m<=e} = F_edges[m] in SO(k), F_{m+1<=e} = I_k.
    Since F^T F = I_k, block degree D_m = d_m * I_k (d_0 = d_{M-1} = 1, interior d_m = 2).
    Guarantees Delta_F is symmetric PSD with spectrum strictly in [0, 2] and exact identity
    x^T Delta_F x = sum_{m=0}^{M-2} || F_m D_m^{-1/2} x_m - D_{m+1}^{-1/2} x_{m+1} ||_2^2.
    """
    n_edges = len(F_edges)
    M = n_edges + 1
    k = F_edges[0].shape[0]
    device = F_edges[0].device
    dtype = torch.float64
    L = torch.zeros(M * k, M * k, device=device, dtype=dtype)
    deg = [0] * M
    I_k = torch.eye(k, device=device, dtype=dtype)
    for m, Fm in enumerate(F_edges):
        F64 = Fm.detach().to(dtype=dtype)
        deg[m] += 1
        deg[m + 1] += 1
        s0, s1 = m * k, (m + 1) * k
        L[s0 : s0 + k, s0 : s0 + k] += F64.T @ F64
        L[s1 : s1 + k, s1 : s1 + k] += I_k
        L[s0 : s0 + k, s1 : s1 + k] -= F64.T
        L[s1 : s1 + k, s0 : s0 + k] -= F64
    inv_sqrt_d = torch.zeros(M * k, device=device, dtype=dtype)
    for m in range(M):
        inv_sqrt_d[m * k : (m + 1) * k] = 1.0 / math.sqrt(max(deg[m], 1))
    Delta_F = (inv_sqrt_d[:, None] * L) * inv_sqrt_d[None, :]
    return 0.5 * (Delta_F + Delta_F.T)


def compute_orthogonal_sheaf_dirichlet_loss(
    stu_ckpts: list[torch.Tensor],
    ref_ckpts: list[torch.Tensor],
    proj_dim: int = 32,
    lambda_holonomy_o3: float = 0.5,
    normalize_degree: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable Normalized Orthogonal O(d)-Bundle Sheaf Dirichlet Energy + 2-Hop O3 Holonomy Loss
    (Bodnar, Di Giovanni, Chamberlain, Lio & Bronstein, NeurIPS 2022, arXiv:2202.04579 Def. 2).

    Implements E_F(x) = x^T Delta_F x = (1/2) sum_e || F_{u<=e} D_u^{-1/2} x_u - F_{v<=e} D_v^{-1/2} x_v ||_2^2
    with exact teacher-conditioned SO(k) maps (detached Kabsch SVD) + 2-hop triangle holonomy O3.
    """
    assert len(stu_ckpts) == len(ref_ckpts) and len(stu_ckpts) >= 2
    M = len(stu_ckpts)
    # Exact simplicial node degree including 2-hop edges when active (Bodnar 2022 Def. 2 + Hansen & Ghrist 2019)
    deg = [0] * M
    for m in range(M - 1):
        deg[m] += 1
        deg[m + 1] += 1
    if M >= 3 and float(lambda_holonomy_o3) > 0.0:
        for m in range(M - 2):
            deg[m] += 1
            deg[m + 2] += 1
    inv_sd = [1.0 / math.sqrt(max(d, 1)) if normalize_degree else 1.0 for d in deg]

    ref_flats = [c.detach().float().reshape(-1, c.shape[-1]) for c in ref_ckpts]
    stu_flats = [c.float().reshape(-1, c.shape[-1]) for c in stu_ckpts]
    D = ref_flats[0].shape[-1]
    k = min(int(proj_dim), D, ref_flats[0].shape[0])

    with torch.no_grad():
        stack_ref = torch.cat(ref_flats, dim=0)
        stack_ref = stack_ref - stack_ref.mean(dim=0, keepdim=True)
        _, _, Vt = torch.linalg.svd(stack_ref, full_matrices=False)
        U_k = Vt[:k].T.contiguous()  # [D, k]

        def _fit_so_map(X_u: torch.Tensor, X_v: torch.Tensor) -> torch.Tensor:
            Xn = F.normalize(X_u, p=2, dim=-1, eps=1e-6)
            Yn = F.normalize(X_v, p=2, dim=-1, eps=1e-6)
            U, _, Vh = torch.linalg.svd(Yn.T @ Xn, full_matrices=False)
            R = U @ Vh
            if torch.linalg.det(R) < 0:
                U[:, -1] = -U[:, -1]
                R = U @ Vh
            return R

        ref_proj = [F.normalize(r @ U_k, p=2, dim=-1, eps=1e-6) for r in ref_flats]
        F_edges = [_fit_so_map(ref_proj[m], ref_proj[m + 1]) for m in range(M - 1)]
        F_2hop = [_fit_so_map(ref_proj[m], ref_proj[m + 2]) for m in range(M - 2)] if M >= 3 else []

    stu_proj = [F.normalize(s @ U_k, p=2, dim=-1, eps=1e-6) for s in stu_flats]

    # 1-hop Normalized Orthogonal Sheaf Dirichlet Energy (Bodnar 2022 Def. 2)
    dirichlet_1hop = stu_proj[0].new_tensor(0.0)
    for m in range(M - 1):
        res_s = (inv_sd[m] * (stu_proj[m] @ F_edges[m].T)) - (inv_sd[m + 1] * stu_proj[m + 1])
        res_t = (inv_sd[m] * (ref_proj[m] @ F_edges[m].T)) - (inv_sd[m + 1] * ref_proj[m + 1])
        dirichlet_1hop = dirichlet_1hop + (res_s - res_t).pow(2).mean() / (M - 1)

    # 2-hop Triangle Holonomy consistency O3
    holonomy_2hop = stu_proj[0].new_tensor(0.0)
    if M >= 3:
        for m in range(M - 2):
            F_comp = F_edges[m + 1] @ F_edges[m]
            res_s2 = (inv_sd[m] * (stu_proj[m] @ F_comp.T) - inv_sd[m + 2] * stu_proj[m + 2]) - (
                inv_sd[m] * (ref_proj[m] @ F_comp.T) - inv_sd[m + 2] * ref_proj[m + 2]
            )
            res_d2 = (inv_sd[m] * (stu_proj[m] @ F_2hop[m].T) - inv_sd[m + 2] * stu_proj[m + 2]) - (
                inv_sd[m] * (ref_proj[m] @ F_2hop[m].T) - inv_sd[m + 2] * ref_proj[m + 2]
            )
            holonomy_2hop = holonomy_2hop + 0.5 * (res_s2.pow(2).mean() + res_d2.pow(2).mean()) / (M - 2)

    total = dirichlet_1hop + float(lambda_holonomy_o3) * holonomy_2hop
    return total, {
        "dirichlet_1hop": float(dirichlet_1hop.detach().item()),
        "holonomy_2hop_o3": float(holonomy_2hop.detach().item()),
        "sheaf_dirichlet_total": float(total.detach().item()),
    }


# ---------------------------------------------------------------------------
# 10. Pillar 3 <-> 2 <-> 5 Bridge (v11):
#     - Physics-Aware Training (PAT) for Quantized Phase / SLM (Wright et al., Nature 2022, arXiv:2104.13386)
#     - Irrational-Slope Effective Bit-Depth Enhancement (Harrison et al. 2022, arXiv:2211.10311)
#     - Partitionable Unitary Phase Layer SO(2)^k subset SO(2k) (Huang 2022 arXiv:2212.09975, Tian 2026 arXiv:2601.17742)
# ---------------------------------------------------------------------------

def irrational_slope_phase_quantize(
    theta: torch.Tensor,
    bits: int = 4,
    n_subpixels: int = 16,
    phase_bias: float = 0.0,
    phase_nonlin: float = 0.0,
    phase_noise_std: float = 0.0,
) -> torch.Tensor:
    """Quantize continuous phase theta in [-pi, pi] to a finite-bit SLM grid using an
    irrational linear slope (golden ratio phi = (sqrt(5)-1)/2) across n_subpixels
    (Harrison, Saule, Davis & Trallero-Herrero, arXiv:2211.10311), optionally modeling
    LCOS hardware nonlinearity (phase_nonlin * sin(theta)) and measurement jitter (phase_noise_std).
    """
    levels = float(1 << int(bits))
    step = (2.0 * math.pi) / levels
    t_phys = theta + float(phase_bias)
    if phase_nonlin != 0.0:
        t_phys = t_phys + float(phase_nonlin) * torch.sin(theta)
    if phase_noise_std > 0.0:
        t_phys = t_phys + float(phase_noise_std) * torch.randn_like(t_phys)
    if n_subpixels <= 1:
        return torch.round(t_phys / step) * step
    # Deterministic irrational linear slope along sub-aperture axis (Eq. Sec. 2 of 2211.10311)
    phi_irrat = 0.5 * (math.sqrt(5.0) - 1.0)
    idx = torch.arange(n_subpixels, device=theta.device, dtype=torch.float32)
    slope_frac = torch.remainder(idx * phi_irrat, 1.0) - 0.5  # zero-mean dense uniform in [-0.5, 0.5)
    scaled = (t_phys.unsqueeze(-1) / step) + slope_frac
    q_sub = torch.round(scaled) * step
    return q_sub.mean(dim=-1)


class _PATUnitPhaseSO2Fn(torch.autograd.Function):
    """Physics-Aware Training (PAT) custom autograd for a physical quantized-phase SO(2)^k layer
    (Wright et al., Nature 2022, arXiv:2104.13386 Supp. Sec. 1.2):
      - Forward:  y = f_p(x, theta) using TRUE physical hardware (finite-bit SLM + irrational slope
                  + true bias + true nonlinearity + shot/phase noise).
      - Backward: g_x = (df_m/dx)^T g_y, g_theta = (df_m/dtheta)^T g_y using the smooth differentiable
                  digital twin f_m(x, theta) with approximate calibration (model_bias, model_nonlin),
                  anchoring every layer activation to the real physical system while keeping exact
                  smooth gradients!
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        theta: torch.Tensor,
        bits: int,
        n_subpixels: int,
        phase_bias: float,
        phase_nonlin: float,
        phase_noise_std: float,
        model_bias: float,
        model_nonlin: float,
    ):
        with torch.no_grad():
            th_p = irrational_slope_phase_quantize(
                theta.float(),
                bits=bits,
                n_subpixels=n_subpixels,
                phase_bias=phase_bias,
                phase_nonlin=phase_nonlin,
                phase_noise_std=phase_noise_std,
            )
            c_p = torch.cos(th_p).to(device=x.device, dtype=x.dtype)
            s_p = torch.sin(th_p).to(device=x.device, dtype=x.dtype)
            x0, x1 = x[..., 0::2], x[..., 1::2]
            y = torch.empty_like(x)
            y[..., 0::2] = c_p * x0 - s_p * x1
            y[..., 1::2] = s_p * x0 + c_p * x1
        ctx.save_for_backward(x, theta)
        ctx.model_bias = float(model_bias)
        ctx.model_nonlin = float(model_nonlin)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, theta = ctx.saved_tensors
        th_f = theta.float()
        th_m = th_f + ctx.model_bias + ctx.model_nonlin * torch.sin(th_f)
        dthm_dth = (1.0 + ctx.model_nonlin * torch.cos(th_f)).to(device=grad_out.device, dtype=torch.float32)
        c_m32 = torch.cos(th_m).to(device=grad_out.device, dtype=torch.float32)
        s_m32 = torch.sin(th_m).to(device=grad_out.device, dtype=torch.float32)
        c_m = c_m32.to(dtype=grad_out.dtype)
        s_m = s_m32.to(dtype=grad_out.dtype)
        g0, g1 = grad_out[..., 0::2], grad_out[..., 1::2]

        # Exact VJP of smooth digital twin f_m(x, theta): R(th_m)^T g
        gx = torch.empty_like(x)
        gx[..., 0::2] = c_m * g0 + s_m * g1
        gx[..., 1::2] = -s_m * g0 + c_m * g1

        # Exact d/dtheta accumulated strictly in float32 to prevent BF16 underflow over large B*T
        x0_32, x1_32 = x[..., 0::2].float(), x[..., 1::2].float()
        g0_32, g1_32 = g0.float(), g1.float()
        dy0_dth = -s_m32 * x0_32 - c_m32 * x1_32
        dy1_dth = c_m32 * x0_32 - s_m32 * x1_32
        g_th_full = (g0_32 * dy0_dth + g1_32 * dy1_dth) * dthm_dth
        reduce_dims = tuple(range(g_th_full.ndim - 1))
        g_theta = g_th_full.sum(dim=reduce_dims) if reduce_dims else g_th_full
        return gx, g_theta.to(device=theta.device, dtype=theta.dtype), None, None, None, None, None, None, None


class UnitaryPhaseLayerSO2(nn.Module):
    """Partitionable unitary phase modulation T = diag(exp(i theta_j)) realized isometrically
    in real coordinates as SO(2)^k subset SO(2k) (Huang et al. 2022 arXiv:2212.09975;
    Tian et al. 2026 arXiv:2601.17742), optionally driven by Physics-Aware Training (PAT,
    Wright et al. 2022 arXiv:2104.13386) with finite-bit irrational-slope SLM phase quantization
    (Harrison et al. 2022 arXiv:2211.10311).

    Guarantees:
      - Exact orthogonality R^T R = I and det(R) = +1 in O(D) without allocating D x D matrices.
      - Strictly preserves balanced sign parity (x -> -x => y -> -y; zero Pillar 1 breakage).
      - Partitionable into independent phase sub-modules (Pillar 6 block-diagonal compatibility).
    """

    def __init__(
        self,
        dim: int,
        phase_bits: Optional[int] = None,
        n_subpixels: int = 16,
        phase_bias: float = 0.0,
        phase_nonlin: float = 0.0,
        phase_noise_std: float = 0.0,
        model_bias: float = 0.0,
        model_nonlin: float = 0.0,
        n_partitions: int = 4,
    ):
        super().__init__()
        assert dim % 2 == 0
        self.dim = int(dim)
        self.n_pairs = self.dim // 2
        self.phase_bits = phase_bits
        self.n_subpixels = int(n_subpixels)
        self.phase_bias = float(phase_bias)
        self.phase_nonlin = float(phase_nonlin)
        self.phase_noise_std = float(phase_noise_std)
        self.model_bias = float(model_bias)
        self.model_nonlin = float(model_nonlin)
        self.n_partitions = int(n_partitions)
        self.theta = nn.Parameter(torch.zeros(self.n_pairs, dtype=torch.float32))

    def forward(self, x: torch.Tensor, partition_idx: Optional[int] = None) -> torch.Tensor:
        th = self.theta
        if partition_idx is not None:
            seg = self.n_pairs // self.n_partitions
            mask = torch.zeros_like(th)
            s0 = int(partition_idx) * seg
            s1 = self.n_pairs if int(partition_idx) == self.n_partitions - 1 else (int(partition_idx) + 1) * seg
            mask[s0:s1] = 1.0
            th = th * mask
        if self.phase_bits is not None:
            return _PATUnitPhaseSO2Fn.apply(
                x,
                th,
                int(self.phase_bits),
                self.n_subpixels,
                self.phase_bias,
                self.phase_nonlin,
                self.phase_noise_std,
                self.model_bias,
                self.model_nonlin,
            )
        th_eff = th + self.model_bias + self.model_nonlin * torch.sin(th)
        c = torch.cos(th_eff).to(device=x.device, dtype=x.dtype)
        s = torch.sin(th_eff).to(device=x.device, dtype=x.dtype)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        y = torch.empty_like(x)
        y[..., 0::2] = c * x0 - s * x1
        y[..., 1::2] = s * x0 + c * x1
        return y

    @torch.no_grad()
    def _effective_angles_fp64(self) -> torch.Tensor:
        if self.phase_bits is not None:
            th = irrational_slope_phase_quantize(
                self.theta.detach().float(),
                bits=int(self.phase_bits),
                n_subpixels=self.n_subpixels,
                phase_bias=self.phase_bias,
                phase_nonlin=self.phase_nonlin,
                phase_noise_std=0.0,
            )
        else:
            th = self.theta.detach().float() + self.model_bias + self.model_nonlin * torch.sin(self.theta.detach().float())
        return th.to(dtype=torch.float64)

    @torch.no_grad()
    def ortho_error(self) -> float:
        # Exact O(D) orthogonality error for block-diagonal SO(2)^{D/2} (zero D x D allocation!)
        th = self._effective_angles_fp64()
        c, s = torch.cos(th), torch.sin(th)
        # Each 2x2 block has R^T R = [[c^2+s^2, 0], [0, c^2+s^2]]; Frobenius norm over all blocks:
        diag_err = (c * c + s * s - 1.0).pow(2)
        return float(torch.sqrt(2.0 * diag_err.sum()).item())

    @torch.no_grad()
    def det(self) -> float:
        # Exact O(D) determinant product over all 2x2 SO(2) blocks in FP64 (accurate even at D=2048!)
        th = self._effective_angles_fp64()
        c, s = torch.cos(th), torch.sin(th)
        return float(torch.prod(c * c + s * s).item())

    @torch.no_grad()
    def min_det(self) -> float:
        return self.det()


