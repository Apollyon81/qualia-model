"""Production Runtime for Phase Computing, Gauge-Invariant Vector OAM, Interferometric I/O
and Continuous Non-Abelian Holonomic Control (Voltron 1.1 Mini v11.2).

Every module here is designed to preserve ALL linear and nonlinear invariants of the 6 pillars:
  1. HolonomicSU2GaugeLayer:
       Continuous differentiable non-Abelian holonomic memory in SU(2)^{D/4} embedded isometrically
       into SO(4)^{D/4} subset SO(D), coupling phase x polarization across 4-channel spinor blocks
       (Re psi_+, Im psi_+, Re psi_-, Im psi_-). Guarantees exact orthogonality R^T R = I, det = +1,
       balanced sign parity (-x -> -y), zero MHE angular drift, and exposes the Impens & Guery-Odelin
       Quantum Geometric Limit holonomy norm ||log_min U||_HS (arXiv:2605.28754v1; quant-ph/9904011;
       arXiv:2306.16667; arXiv:2609.28662).
  2. OrthogonalOAMModeBank & GaugeInvariantVectorOAMMonitor:
       High-dimensional orthogonal OAM mode basis l in {-L..+L} (arXiv:2508.12973v1), non-additive
       multi-vortex interference detector (arXiv:2402.08167v1), and exact nonlocal Fourier transverse
       projector P_perp enforcing strict gauge invariance under A -> A + grad(chi) and computing
       L_z^{inv} = l + w * sigma (arXiv:2610.40523v1 Eqs. 25-26, 51-52).
  3. PhaseInterferenceIOBridge:
       Production I/O boundary interface for phase-encoded inputs and interferometric readout:
       - QPI encoding e^{j alpha pi phi} with wrapping guard |alpha| <= 1 (arXiv:2201.08964)
       - Signed balanced photodetection ||R1||^2 - ||R2||^2 (arXiv:2212.09975)
       - 4-Step PSI + order-6 Zernike aberration subtraction (arXiv:2506.10602)
       - 2D intensity-only spatiotemporal phase retrieval via mixed +/-1 H_1 harmonic (arXiv:2608.26445v1)
       - Optical residual shortcut F(alpha X) + (1-alpha) X (arXiv:2212.11278v3)
       - Explicit architectural guard forbidding naive |Ux|^2 squaring inside hidden residual layers.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. Continuous Differentiable Non-Abelian Holonomic Memory: SU(2)^{D/4} -> SO(4)^{D/4}
#    (Zanardi & Rasetti quant-ph/9904011; Liang-Xue 2306.16667;
#     Impens & Guery-Odelin 2605.28754v1 QGL; Zanardi 2609.28662)
# ---------------------------------------------------------------------------

class HolonomicSU2GaugeLayer(nn.Module):
    """Differentiable non-Abelian holonomic control layer in SU(2)^{D/4} subset SO(4)^{D/4} subset SO(D).

    Each 4-channel block represents a 2-component complex spinor (phase x polarization):
        psi = (x_0 + i x_1, x_2 + i x_3)^T in C^2
    acted upon by the exact unit-quaternion / SU(2) holonomy matrix:
        U(a) = exp(-i/2 * (a_x sigma_x + a_y sigma_y + a_z sigma_z))
             = cos(theta/2) I_2 - i sin(theta/2) (n_x sigma_x + n_y sigma_y + n_z sigma_z),
    where theta = ||a||_2. In real R^4 coordinates, multiplication by U(a) is an exact left-isoclinic
    SO(4) rotation with:
      - Exact orthogonality R^T R = I and det(R) = +1 (zero Pillar 2 / MHE breakage).
      - Exact balanced sign parity f(-x) = -f(x) (zero Pillar 1 breakage).
      - Exact identity at initialization a = 0 (zero step-0 perturbation to frozen M6 weights).
      - Closed-form Impens & Guery-Odelin (2605.28754v1) QGL holonomy magnitude:
          ||log_min U(a)||_HS = theta / 2 (mod pi), directly bounding required curvature flux.
    """

    def __init__(self, dim: int, max_angle: float = math.pi):
        super().__init__()
        assert dim % 4 == 0, f"HolonomicSU2GaugeLayer requires dim divisible by 4, got {dim}"
        self.dim = int(dim)
        self.n_blocks = self.dim // 4
        self.max_angle = float(max_angle)
        # Lie algebra su(2) control parameters (a_x, a_y, a_z) per 4-channel block, initialized at 0 -> U = I
        self.su2_vec = nn.Parameter(torch.zeros(self.n_blocks, 3, dtype=torch.float32))

    def _unit_quaternion(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact closed-form exponential map su(2) -> SU(2) (~= S^3 unit quaternions) without singularities at a=0."""
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        a = self.su2_vec.to(dtype=work_dtype)
        # Smooth norm clamping keeps angle strictly inside principal branch [0, max_angle]
        theta_sq = (a * a).sum(dim=-1)
        eps_sq = 1e-30 if work_dtype == torch.float64 else 1e-16
        theta = torch.sqrt(theta_sq + eps_sq)
        if self.max_angle > 0.0:
            scale = torch.clamp(self.max_angle / theta, max=1.0)
            a = a * scale.unsqueeze(-1)
            theta = torch.sqrt((a * a).sum(dim=-1) + eps_sq)
        half = 0.5 * theta
        # Taylor-safe sinc(half) = sin(half) / theta -> 0.5 as theta -> 0
        sinc_half = torch.where(theta > 1e-5, torch.sin(half) / theta, 0.5 - (theta_sq / 48.0))
        q0 = torch.cos(half).to(dtype=dtype)               # Re(U_00) = Re(U_11)
        qx = (-a[:, 0] * sinc_half).to(dtype=dtype)        # Im(U_01) = Im(U_10)  (-i n_x sin)
        qy = (-a[:, 1] * sinc_half).to(dtype=dtype)        # Re(U_01) = -Re(U_10) (-i n_y sigma_y)
        qz = (-a[:, 2] * sinc_half).to(dtype=dtype)        # Im(U_00) = -Im(U_11) (-i n_z sin)
        return q0, qx, qy, qz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact SU(2)^{D/4} -> SO(4)^{D/4} rotation on interleaved (Re psi_+, Im psi_+, Re psi_-, Im psi_-) blocks."""
        orig_shape = x.shape
        x4 = x.reshape(-1, self.n_blocks, 4)
        r0, i0, r1, i1 = x4[..., 0], x4[..., 1], x4[..., 2], x4[..., 3]
        q0, qx, qy, qz = self._unit_quaternion(x.dtype)
        # U = [[q0 + i qz,  -qy + i qx],
        #      [qy + i qx,   q0 - i qz]]  (exact SU(2): U^dag U = (q0^2 + qx^2 + qy^2 + qz^2) I_2 = I_2!)
        u00_r, u00_i = q0, qz
        u01_r, u01_i = -qy, qx
        u10_r, u10_i = qy, qx
        u11_r, u11_i = q0, -qz

        y_r0 = (u00_r * r0 - u00_i * i0) + (u01_r * r1 - u01_i * i1)
        y_i0 = (u00_r * i0 + u00_i * r0) + (u01_r * i1 + u01_i * r1)
        y_r1 = (u10_r * r0 - u10_i * i0) + (u11_r * r1 - u11_i * i1)
        y_i1 = (u10_r * i0 + u10_i * r0) + (u11_r * i1 + u11_i * r1)

        y = torch.stack((y_r0, y_i0, y_r1, y_i1), dim=-1)
        return y.reshape(orig_shape)

    @torch.no_grad()
    def ortho_error(self) -> float:
        """Exact O(D) FP64 orthogonality error across all SU(2) -> SO(4) blocks (zero D x D allocation)."""
        q0, qx, qy, qz = self._unit_quaternion(torch.float64)
        n2 = q0 * q0 + qx * qx + qy * qy + qz * qz
        # Each 4x4 block satisfies R^T R = n2 * I_4 => Frobenius error sqrt(sum 4*(n2-1)^2)
        return float(torch.sqrt(4.0 * (n2 - 1.0).pow(2).sum()).item())

    @torch.no_grad()
    def det(self) -> float:
        """Exact O(D) FP64 determinant product across all SO(4) blocks: prod (|q|^2)^2 == +1."""
        q0, qx, qy, qz = self._unit_quaternion(torch.float64)
        n2 = q0 * q0 + qx * qx + qy * qy + qz * qz
        return float(torch.prod(n2 * n2).item())

    @torch.no_grad()
    def min_det(self) -> float:
        return self.det()

    @torch.no_grad()
    def qgl_holonomy_norm(self) -> float:
        """Mean Impens & Guery-Odelin (arXiv:2605.28754v1) Hilbert-Schmidt holonomy magnitude ||log_min U||_HS.

        For U in SU(2) with eigenvalues exp(+/- i theta/2), ||log_min U||_HS = |theta|/2, which is
        strictly lower-bounded by the minimum non-Abelian curvature flux int_Sigma ||F||_HS dS.
        """
        a = self.su2_vec.detach().float()
        theta = torch.sqrt((a * a).sum(dim=-1)).clamp(max=self.max_angle)
        return float((0.5 * theta).mean().item())

    @torch.no_grad()
    def identity_deviation(self) -> float:
        return self.qgl_holonomy_norm()

    @torch.no_grad()
    def wilczek_zee_plaquette_qgl_audit(
        self,
        grid_n: int = 4,
        field_strength: float = 1.0,
        seed: int = 0,
    ) -> dict[str, float]:
        """Audit BOTH sides of the Impens & Guery-Odelin QGL (arXiv:2605.28754v1 Eqs. 4-5)
        ||log_min U(C)||_HS <= sum_plaq ||log_min W_plaq||_HS + exact local SU(2) gauge
        invariance using this layer's su(2) generators as discrete link connections.
        """
        from src.formal_rigor_v117 import compute_wilczek_zee_plaquette_qgl

        return compute_wilczek_zee_plaquette_qgl(
            grid_n=grid_n,
            field_strength=field_strength,
            seed=seed,
            su2_generators=self.su2_vec,
        )


# ---------------------------------------------------------------------------
# 2. High-Dimensional Orthogonal OAM State Space & Gauge-Invariant Vector OAM
#    (Maliutina et al. Oct 2026 arXiv:2610.40523v1; Bahl et al. 2025 arXiv:2508.12973v1;
#     Liu et al. 2024 arXiv:2402.08167v1)
# ---------------------------------------------------------------------------

class OrthogonalOAMModeBank(nn.Module):
    """High-dimensional orthogonal Orbital Angular Momentum (OAM) mode basis l in {-max_l .. +max_l}
    on a 2D transverse plane (arXiv:2508.12973v1; arXiv:2610.40523v1).

    Encodes a multi-channel complex state vector c in C^{2*max_l+1} into a structured multi-vortex
    optical field psi(x, y) = sum_l c_l LG_{0, l}(r, theta), projects structured fields back to the
    OAM spectrum, and detects non-additive multi-vortex interference (arXiv:2402.08167v1).
    """

    def __init__(self, max_l: int = 3, grid_size: int = 64, extent: float = 3.0, w0: float = 0.85):
        super().__init__()
        self.max_l = int(max_l)
        self.ells = list(range(-self.max_l, self.max_l + 1))
        self.n_modes = len(self.ells)
        self.grid_size = int(grid_size)
        self.w0 = float(w0)
        coords = torch.linspace(-extent, extent, self.grid_size, dtype=torch.float64)
        dx = float(coords[1] - coords[0])
        self.dx = dx
        Y, X = torch.meshgrid(coords, coords, indexing="ij")
        R = torch.sqrt(X * X + Y * Y + 1e-12)
        Th = torch.atan2(Y, X)
        modes = []
        for ell in self.ells:
            amp = (R / self.w0).pow(abs(ell)) * torch.exp(-(R * R) / (self.w0 * self.w0))
            psi = amp * torch.exp(1j * float(ell) * Th)
            norm = torch.sqrt((psi.conj() * psi).real.sum() * dx * dx)
            modes.append(psi / norm)
        self.register_buffer("X", X)
        self.register_buffer("Y", Y)
        self.register_buffer("basis", torch.stack(modes, dim=0))  # [n_modes, H, W] complex128

    def encode_modes(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Synthesize structured field psi(x, y) = sum_l c_l |l> from multi-channel complex vector c."""
        c = coeffs.to(device=self.basis.device, dtype=torch.complex128)
        return torch.einsum("...m,mhw->...hw", c, self.basis)

    def decode_modes(self, psi: torch.Tensor) -> torch.Tensor:
        """Project structured field psi(x, y) onto orthogonal OAM basis <l | psi>."""
        p = psi.to(device=self.basis.device, dtype=torch.complex128)
        return torch.einsum("mhw,...hw->...m", self.basis.conj(), p) * (self.dx * self.dx)

    @torch.no_grad()
    def basis_ortho_error(self) -> float:
        G = torch.einsum("ihw,jhw->ij", self.basis.conj(), self.basis) * (self.dx * self.dx)
        eye = torch.eye(self.n_modes, device=G.device, dtype=torch.complex128)
        return float((G - eye).abs().max().item())

    @torch.no_grad()
    def expected_oam(self, psi: torch.Tensor) -> float:
        """Exact paraxial OAM expectation <L_z> = <psi | -i (x d_y - y d_x) | psi> / <psi | psi>."""
        p = psi.to(device=self.basis.device, dtype=torch.complex128)
        kx = torch.fft.fftfreq(self.grid_size, d=self.dx, dtype=torch.float64, device=p.device) * 2.0 * math.pi
        ky = torch.fft.fftfreq(self.grid_size, d=self.dx, dtype=torch.float64, device=p.device) * 2.0 * math.pi
        KY, KX = torch.meshgrid(ky, kx, indexing="ij")
        Fp = torch.fft.fft2(p)
        dp_dx = torch.fft.ifft2(1j * KX * Fp)
        dp_dy = torch.fft.ifft2(1j * KY * Fp)
        Lz_p = -1j * (self.X * dp_dy - self.Y * dp_dx)
        return float(((p.conj() * Lz_p).real.sum() / (p.conj() * p).real.sum().clamp(min=1e-18)).item())


class GaugeInvariantVectorOAMMonitor:
    """Gauge-invariant spin-orbital angular momentum decomposition for vector optical vortices
    (Maliutina, Vashukevich, Leonov, Reshetnikov & Golubeva, Oct 2026, arXiv:2610.40523v1 Eqs. 25-26, 51-52).

    Applies the exact nonlocal Fourier transverse projector P_perp (eliminating longitudinal gauge
    terms grad(chi) under A -> A + grad(chi)) and computes the gauge-invariant vector OAM
    L_z^{inv} = l + w * sigma, where l = (l_1 + l_2)/2 (phase charge) and w = (l_1 - l_2)/2
    (helical polarization charge).
    """

    @staticmethod
    def project_transverse(Ax: torch.Tensor, Ay: torch.Tensor, dx: float) -> tuple[torch.Tensor, torch.Tensor]:
        H, W = Ax.shape[-2], Ax.shape[-1]
        kx = torch.fft.fftfreq(W, d=dx, dtype=torch.float64, device=Ax.device) * 2.0 * math.pi
        ky = torch.fft.fftfreq(H, d=dx, dtype=torch.float64, device=Ax.device) * 2.0 * math.pi
        KY, KX = torch.meshgrid(ky, kx, indexing="ij")
        k2 = KX * KX + KY * KY
        k2_safe = torch.where(k2 > 1e-12, k2, torch.ones_like(k2))
        Fx, Fy = torch.fft.fft2(Ax.to(torch.complex128)), torch.fft.fft2(Ay.to(torch.complex128))
        kdotF = KX * Fx + KY * Fy
        Fx_p = torch.where(k2 > 1e-12, Fx - KX * kdotF / k2_safe, Fx)
        Fy_p = torch.where(k2 > 1e-12, Fy - KY * kdotF / k2_safe, Fy)
        return torch.fft.ifft2(Fx_p), torch.fft.ifft2(Fy_p)

    @classmethod
    def compute_gauge_invariant_oam(
        cls,
        Ax: torch.Tensor,
        Ay: torch.Tensor,
        X: torch.Tensor,
        Y: torch.Tensor,
        dx: float,
    ) -> float:
        Ax_t, Ay_t = cls.project_transverse(Ax, Ay, dx=dx)
        H, W = Ax_t.shape[-2], Ax_t.shape[-1]
        kx = torch.fft.fftfreq(W, d=dx, dtype=torch.float64, device=Ax_t.device) * 2.0 * math.pi
        ky = torch.fft.fftfreq(H, d=dx, dtype=torch.float64, device=Ax_t.device) * 2.0 * math.pi
        KY, KX = torch.meshgrid(ky, kx, indexing="ij")
        FAx, FAy = torch.fft.fft2(Ax_t), torch.fft.fft2(Ay_t)
        dAx_dx = torch.fft.ifft2(1j * KX * FAx); dAx_dy = torch.fft.ifft2(1j * KY * FAx)
        dAy_dx = torch.fft.ifft2(1j * KX * FAy); dAy_dy = torch.fft.ifft2(1j * KY * FAy)
        num = (
            Ax_t.conj() * (-1j * (X * dAx_dy - Y * dAx_dx))
            + Ay_t.conj() * (-1j * (X * dAy_dy - Y * dAy_dx))
        ).real.sum()
        den = (Ax_t.conj() * Ax_t + Ay_t.conj() * Ay_t).real.sum().clamp(min=1e-18)
        return float((num / den).item())

    @staticmethod
    def paraxial_vector_oam_formula(l1: float, l2: float, sigma_helicity: float) -> dict[str, float]:
        """Exact Maliutina et al. (2610.40523v1) Eqs. 51-52 decomposition."""
        l_phase = 0.5 * (float(l1) + float(l2))
        w_helical = 0.5 * (float(l1) - float(l2))
        return {
            "l_phase": l_phase,
            "w_helical": w_helical,
            "L_z_inv": l_phase + w_helical * float(sigma_helicity),
            "S_z_inv": float(sigma_helicity),
        }


# ---------------------------------------------------------------------------
# 3. Interferometric & Spatiotemporal I/O Boundary Bridge
#    (2201.08964 QPI; 2212.09975 Balanced; 2506.10602 PSI+Zernike;
#     2608.26445v1 Spatiotemporal H1; 2212.11278v3 Optical Residual)
# ---------------------------------------------------------------------------

class PhaseInterferenceIOBridge:
    """Production I/O boundary interface keeping all quadratic intensity operations strictly at the
    input/output interface so hidden layers never violate Pillar 1 parity or Pillar 2 MHE.
    """

    @staticmethod
    def encode_qpi_phase(phi_norm: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Encode normalized input phase phi in [-1, 1] as e^{j alpha pi phi} (arXiv:2201.08964).
        Raises ValueError if |alpha| > 1.0 to prevent 2pi phase-wrapping ambiguity.
        """
        if abs(float(alpha)) > 1.0 + 1e-9:
            raise ValueError(f"QPI wrapping guard: |alpha|={abs(alpha)} > 1.0 causes 2pi phase-wrapping ambiguity.")
        return torch.exp(1j * (float(alpha) * math.pi) * phi_norm.to(torch.float64))

    @staticmethod
    def balanced_readout(x: torch.Tensor, ref_amp: float = 1.0) -> torch.Tensor:
        """Signed balanced photodetection ||R1||^2 - ||R2||^2 (Huang et al. 2022, arXiv:2212.09975).
        Preserves exact balanced ternary sign parity x -> -x => y -> -y (unlike naive |x|^2),
        and works strictly as Re(x) for complex optical fields via squared modulus |R1|^2 - |R2|^2.
        """
        r1 = 0.5 * (float(ref_amp) + x)
        r2 = 0.5 * (float(ref_amp) - x)
        return (r1.abs().pow(2) - r2.abs().pow(2)) / float(ref_amp)

    @staticmethod
    def optical_residual_mix(x: torch.Tensor, fx: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
        """Optical residual shortcut F(alpha X) + (1-alpha) X (Qiu et al. 2023, arXiv:2212.11278v3)."""
        a = float(alpha)
        return a * fx + (1.0 - a) * x

    @staticmethod
    def psi_4step_extract(I1: torch.Tensor, I2: torch.Tensor, I3: torch.Tensor, I4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 4-Step Phase-Shifting Interferometry (Bhattacharya et al. 2025, arXiv:2506.10602 Eqs. 7-10, 19).
        Returns (wrapped_phase, fringe_visibility_gamma).
        """
        phi = torch.atan2(I4 - I2, I1 - I3)
        stack = torch.stack((I1, I2, I3, I4), dim=0)
        i_max = stack.max(dim=0).values
        i_min = stack.min(dim=0).values
        gamma = (i_max - i_min) / (i_max + i_min).clamp(min=1e-12)
        return phi, gamma

    @staticmethod
    def subtract_zernike_aberrations(
        phi_map: torch.Tensor,
        X: torch.Tensor,
        Y: torch.Tensor,
        max_order: int = 6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit and subtract Zernike polynomials up to radial order `max_order` on the unit disk
        (arXiv:2506.10602 Eqs. 13-18). Returns (residual_surface, fitted_coeffs).
        """
        R = torch.sqrt(X * X + Y * Y)
        Th = torch.atan2(Y, X)
        mask = R <= 0.98
        rm, tm = R[mask].to(torch.float64), Th[mask].to(torch.float64)

        def _rad(n: int, m_abs: int) -> torch.Tensor:
            out = torch.zeros_like(rm)
            for s in range((n - m_abs) // 2 + 1):
                c = ((-1) ** s) * math.factorial(n - s) / (
                    math.factorial(s) * math.factorial((n + m_abs) // 2 - s) * math.factorial((n - m_abs) // 2 - s)
                )
                out = out + c * rm.pow(n - 2 * s)
            return out

        cols = []
        for n in range(int(max_order) + 1):
            for m in range(-n, n + 1, 2):
                Rn = _rad(n, abs(m))
                cols.append(Rn * (torch.cos(m * tm) if m >= 0 else torch.sin((-m) * tm)))
        Z = torch.stack(cols, dim=1)
        y = phi_map[mask].to(torch.float64)
        coeffs = torch.linalg.lstsq(Z, y.unsqueeze(-1)).solution.squeeze(-1)
        residual = torch.zeros_like(phi_map, dtype=torch.float64)
        residual[mask] = y - Z @ coeffs
        return residual, coeffs

    @staticmethod
    def extract_spatiotemporal_h1(H_intensity_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract DC intensity H_0 and complex 1st temporal harmonic H_1 = c_0 c_1 (a_0* a_1 + a_0 a_{-1}*)
        from an intensity-only rotating-mask time series H(..., t) (Razo-Lopez et al. Aug 2026, arXiv:2608.26445v1).
        """
        n_t = H_intensity_t.shape[-1]
        H_fft = torch.fft.fft(H_intensity_t.to(torch.float64), dim=-1) / float(n_t)
        return H_fft[..., 0].real, H_fft[..., 1]

    @staticmethod
    def assert_no_internal_intensity_squaring(layer_kind: str) -> None:
        """Explicit Pillar 1/2/6 architectural guard forbidding naive |Ux|^2 inside hidden layers (T39)."""
        if layer_kind.lower() in {"intensity_square", "abs_sq", "naive_square"}:
            raise ValueError(
                "FORBIDDEN inside hidden layers (T39): naive |Ux|^2 destroys ternary sign parity (P1), "
                "breaks MHE angles (P2), and breaks SO(k) sheaf transport (P6). Use PhaseInterferenceIOBridge at I/O only."
            )
