"""Exact Plato's Key orthogonal Procrustes solver, controls, and geometric diagnostics.

Implements the closed-form Plato's Key equations (Cheng et al., Hazy Research, 2026):
    Given centered activations Z_A_tilde in R^{d_A x n} and Z_B_tilde in R^{d_B x n}:
        Z_B_tilde @ Z_A_tilde.T = U @ Sigma @ V.T   (thin SVD)
        R = U @ V.T                                 (shape d_B x d_A)
        s = ||Z_B_tilde||_F / ||Z_A_tilde||_F       (global Frobenius scale, NOT least-squares)
        z_B_hat = mu_B + s * R @ (z_A - mu_A)

All public matrix inputs follow PyTorch row-major batch convention (n, d).
Computations are performed in float64 for numerical stability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

ArrayLike = Union[torch.Tensor, np.ndarray]


def _to_f64_tensor(x: ArrayLike) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    elif isinstance(x, torch.Tensor):
        t = x
    else:
        t = torch.as_tensor(x)
    return t.detach().to(dtype=torch.float64, device="cpu")


@dataclass
class ProcrustesMap:
    """Fitted Plato's Key linear map from donor A to recipient B."""

    R: torch.Tensor  # (d_B, d_A), float64
    s: float  # global Frobenius scale ||Z_B_tilde||_F / ||Z_A_tilde||_F
    mu_A: torch.Tensor  # (d_A,), float64
    mu_B: torch.Tensor  # (d_B,), float64
    n_train: int
    frobenius_A: float
    frobenius_B: float
    label: str = "procrustes"

    @property
    def d_A(self) -> int:
        return int(self.R.shape[1])

    @property
    def d_B(self) -> int:
        return int(self.R.shape[0])

    def transform(
        self,
        z_A: ArrayLike,
        *,
        mu_B_override: Optional[ArrayLike] = None,
        scale_override: Optional[float] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        """Map donor activation(s) z_A of shape (d_A,) or (n, d_A) into recipient B space."""
        t = _to_f64_tensor(z_A)
        squeeze = t.ndim == 1
        if squeeze:
            t = t.unsqueeze(0)
        if t.shape[-1] != self.d_A:
            raise ValueError(f"Expected z_A dim {self.d_A}, got {t.shape[-1]}")

        mu_B = _to_f64_tensor(mu_B_override) if mu_B_override is not None else self.mu_B
        s = float(scale_override) if scale_override is not None else self.s

        centered = t - self.mu_A.unsqueeze(0)
        mapped = mu_B.unsqueeze(0) + s * (centered @ self.R.T)
        if squeeze:
            mapped = mapped.squeeze(0)
        if dtype is not None or device is not None:
            mapped = mapped.to(dtype=dtype or mapped.dtype, device=device or mapped.device)
        return mapped

    def to_state_dict(self) -> Dict[str, object]:
        return {
            "R": self.R.to(torch.float32),
            "s": self.s,
            "mu_A": self.mu_A.to(torch.float32),
            "mu_B": self.mu_B.to(torch.float32),
            "n_train": self.n_train,
            "frobenius_A": self.frobenius_A,
            "frobenius_B": self.frobenius_B,
            "label": self.label,
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, object]) -> "ProcrustesMap":
        return cls(
            R=_to_f64_tensor(state["R"]),  # type: ignore[arg-type]
            s=float(state["s"]),  # type: ignore[arg-type]
            mu_A=_to_f64_tensor(state["mu_A"]),  # type: ignore[arg-type]
            mu_B=_to_f64_tensor(state["mu_B"]),  # type: ignore[arg-type]
            n_train=int(state["n_train"]),  # type: ignore[arg-type]
            frobenius_A=float(state["frobenius_A"]),  # type: ignore[arg-type]
            frobenius_B=float(state["frobenius_B"]),  # type: ignore[arg-type]
            label=str(state.get("label", "procrustes")),
        )


def fit_procrustes(
    Z_A: ArrayLike,
    Z_B: ArrayLike,
    *,
    label: str = "procrustes",
) -> ProcrustesMap:
    """Fit exact Plato's Key orthogonal Procrustes map on paired train activations.

    Args:
        Z_A: Donor activations, shape (n, d_A).
        Z_B: Recipient activations, shape (n, d_B).
        label: Descriptive tag for logging/diagnostics.

    Returns:
        ProcrustesMap with orthogonal/semi-orthogonal R in R^{d_B x d_A},
        global Frobenius scale s, and centroids mu_A, mu_B.
    """
    X_A = _to_f64_tensor(Z_A)
    X_B = _to_f64_tensor(Z_B)
    if X_A.ndim != 2 or X_B.ndim != 2:
        raise ValueError(f"Expected 2D arrays (n, d), got {X_A.shape} and {X_B.shape}")
    if X_A.shape[0] != X_B.shape[0]:
        raise ValueError(f"Sample count mismatch: {X_A.shape[0]} vs {X_B.shape[0]}")
    n = int(X_A.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 paired samples to fit Procrustes, got {n}")

    mu_A = X_A.mean(dim=0)
    mu_B = X_B.mean(dim=0)
    X_A_c = X_A - mu_A.unsqueeze(0)
    X_B_c = X_B - mu_B.unsqueeze(0)

    frob_A = float(torch.linalg.norm(X_A_c, ord="fro").item())
    frob_B = float(torch.linalg.norm(X_B_c, ord="fro").item())
    if frob_A <= 1e-12:
        raise ValueError("Centered donor activations have near-zero Frobenius norm.")

    # Cross-covariance: Z_B_tilde @ Z_A_tilde.T = X_B_c.T @ X_A_c  in R^{d_B x d_A}
    cross_cov = X_B_c.T @ X_A_c
    U, _S, Vh = torch.linalg.svd(cross_cov, full_matrices=False)
    R = U @ Vh  # (d_B, d_A)
    s = frob_B / frob_A

    return ProcrustesMap(
        R=R,
        s=s,
        mu_A=mu_A,
        mu_B=mu_B,
        n_train=n,
        frobenius_A=frob_A,
        frobenius_B=frob_B,
        label=label,
    )


def sample_haar_orthogonal(
    d_out: int,
    d_in: int,
    *,
    seed: int = 42,
) -> torch.Tensor:
    """Sample a Haar-distributed orthogonal or semi-orthogonal matrix R in R^{d_out x d_in}.

    Uses Mezzadri's (2007) sign-corrected QR decomposition on a standard Gaussian matrix:
    - If d_out >= d_in: R.T @ R = I_{d_in}
    - If d_out < d_in:  R @ R.T = I_{d_out}
    - If d_out == d_in: R.T @ R = R @ R.T = I_{d_out}
    """
    rng = np.random.default_rng(seed)
    m = max(d_out, d_in)
    k = min(d_out, d_in)
    G = rng.standard_normal((m, k))
    Q, R_upper = np.linalg.qr(G, mode="reduced")
    diag = np.diag(R_upper)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    Q = Q * signs[np.newaxis, :]
    if d_out < d_in:
        Q = Q.T
    return torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float64))


def fit_haar_random_control(
    base_map: ProcrustesMap,
    *,
    seed: int = 42,
) -> ProcrustesMap:
    """Build a Haar-random orthogonal control sharing centroids and Frobenius scale."""
    R_rand = sample_haar_orthogonal(base_map.d_B, base_map.d_A, seed=seed)
    return ProcrustesMap(
        R=R_rand,
        s=base_map.s,
        mu_A=base_map.mu_A.clone(),
        mu_B=base_map.mu_B.clone(),
        n_train=base_map.n_train,
        frobenius_A=base_map.frobenius_A,
        frobenius_B=base_map.frobenius_B,
        label=f"{base_map.label}_haar_random",
    )


def fit_permuted_control(
    Z_A: ArrayLike,
    Z_B: ArrayLike,
    *,
    seed: int = 42,
    label: str = "permuted_control",
) -> ProcrustesMap:
    """Fit Procrustes on randomly permuted (A, B) pairs (negative control)."""
    X_A = _to_f64_tensor(Z_A)
    X_B = _to_f64_tensor(Z_B)
    n = int(X_A.shape[0])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    # Ensure non-trivial permutation (no fixed points when n > 1)
    if n > 1 and np.any(perm == np.arange(n)):
        perm = np.roll(np.arange(n), shift=int(rng.integers(1, n)))
    return fit_procrustes(X_A, X_B[perm], label=label)


def build_exp2_variants(
    map_en: ProcrustesMap,
    Z_A_en_train: ArrayLike,
    Z_B_L_train: ArrayLike,
    lang: str,
) -> Dict[str, ProcrustesMap]:
    """Construct all 4 Experiment 2 mapping variants for `en -> L`.

    Variants:
      - V1 (raw_en):       mu_{B,en} + s_en * R_en @ (z_{A,en} - mu_{A,en})
      - V2 (centroid_L):   mu_{B,L}  + s_en * R_en @ (z_{A,en} - mu_{A,en})
      - V3 (centroid_scale_L): mu_{B,L} + s_L * R_en @ (z_{A,en} - mu_{A,en})
            where s_L = ||Z_{B,L}_tilde||_F / ||Z_{A,en}_tilde||_F
      - V4 (native_en_to_L): mu_{B,L} + s_{en->L} * R_{en->L} @ (z_{A,en} - mu_{A,en})
            fitted directly on paired (Z_{A,en}, Z_{B,L}) train facts.
    """
    X_A_en = _to_f64_tensor(Z_A_en_train)
    X_B_L = _to_f64_tensor(Z_B_L_train)

    mu_B_L = X_B_L.mean(dim=0)
    frob_A_en = float(torch.linalg.norm(X_A_en - X_A_en.mean(dim=0, keepdim=True), ord="fro").item())
    frob_B_L = float(torch.linalg.norm(X_B_L - mu_B_L.unsqueeze(0), ord="fro").item())
    s_L = frob_B_L / max(frob_A_en, 1e-12)

    v1 = ProcrustesMap(
        R=map_en.R.clone(),
        s=map_en.s,
        mu_A=map_en.mu_A.clone(),
        mu_B=map_en.mu_B.clone(),
        n_train=map_en.n_train,
        frobenius_A=map_en.frobenius_A,
        frobenius_B=map_en.frobenius_B,
        label=f"V1_raw_en_{lang}",
    )
    v2 = ProcrustesMap(
        R=map_en.R.clone(),
        s=map_en.s,
        mu_A=map_en.mu_A.clone(),
        mu_B=mu_B_L.clone(),
        n_train=int(X_B_L.shape[0]),
        frobenius_A=map_en.frobenius_A,
        frobenius_B=frob_B_L,
        label=f"V2_centroid_{lang}",
    )
    v3 = ProcrustesMap(
        R=map_en.R.clone(),
        s=s_L,
        mu_A=map_en.mu_A.clone(),
        mu_B=mu_B_L.clone(),
        n_train=int(X_B_L.shape[0]),
        frobenius_A=frob_A_en,
        frobenius_B=frob_B_L,
        label=f"V3_centroid_scale_{lang}",
    )
    v4 = fit_procrustes(X_A_en, X_B_L, label=f"V4_native_en_to_{lang}")

    return {"V1": v1, "V2": v2, "V3": v3, "V4": v4}


def centroid_shift_diagnostics(
    Z_B_en: ArrayLike,
    Z_B_L: ArrayLike,
) -> Dict[str, float]:
    """Compute centroid L2 displacement and cosine distance between EN and L in recipient B."""
    X_en = _to_f64_tensor(Z_B_en)
    X_L = _to_f64_tensor(Z_B_L)
    mu_en = X_en.mean(dim=0)
    mu_L = X_L.mean(dim=0)
    diff = mu_L - mu_en

    l2_dist = float(torch.linalg.norm(diff, ord=2).item())
    norm_en = float(torch.linalg.norm(mu_en, ord=2).item())
    norm_L = float(torch.linalg.norm(mu_L, ord=2).item())
    denom = max(norm_en * norm_L, 1e-12)
    cos_sim = float(torch.clamp(torch.dot(mu_en, mu_L) / denom, -1.0, 1.0).item())
    cos_dist = 1.0 - cos_sim

    return {
        "l2_norm": l2_dist,
        "relative_l2": l2_dist / max(norm_en, 1e-12),
        "cosine_similarity": cos_sim,
        "cosine_distance": cos_dist,
        "mu_en_norm": norm_en,
        "mu_L_norm": norm_L,
    }


def principal_angles_subspaces(
    Z_1: ArrayLike,
    Z_2: ArrayLike,
    *,
    k: int = 256,
) -> Dict[str, object]:
    """Compute principal angles between top-k singular subspaces of centered Z_1 and Z_2.

    Args:
        Z_1: Activations in space B for language 1, shape (n1, d).
        Z_2: Activations in space B for language 2, shape (n2, d).
        k: Target subspace rank (default 256; clamped to min(k, n1 - 1, n2 - 1, d)).

    Returns:
        Dictionary with effective_k, cosines, angles_rad, angles_deg,
        mean_cosine, mean_angle_deg, median_angle_deg, and grassmann_overlap (mean cos^2).
    """
    X1 = _to_f64_tensor(Z_1)
    X2 = _to_f64_tensor(Z_2)
    if X1.ndim != 2 or X2.ndim != 2 or X1.shape[1] != X2.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching d, got {X1.shape} and {X2.shape}")

    X1_c = X1 - X1.mean(dim=0, keepdim=True)
    X2_c = X2 - X2.mean(dim=0, keepdim=True)

    max_rank = min(k, X1.shape[0] - 1, X2.shape[0] - 1, X1.shape[1])
    if max_rank < 1:
        raise ValueError(f"Insufficient rank for principal angles: shapes {X1.shape}, {X2.shape}")

    # Top-k right singular vectors form orthonormal bases Q1, Q2 in R^{d x max_rank}
    _, _, Vh1 = torch.linalg.svd(X1_c, full_matrices=False)
    _, _, Vh2 = torch.linalg.svd(X2_c, full_matrices=False)
    Q1 = Vh1[:max_rank, :].T  # (d, max_rank)
    Q2 = Vh2[:max_rank, :].T  # (d, max_rank)

    sigmas = torch.linalg.svdvals(Q1.T @ Q2)
    cosines = torch.clamp(sigmas, 0.0, 1.0)
    angles_rad = torch.acos(cosines)
    angles_deg = angles_rad * (180.0 / np.pi)

    cos_np = cosines.numpy()
    deg_np = angles_deg.numpy()
    return {
        "effective_k": int(max_rank),
        "cosines": cos_np.tolist(),
        "angles_deg": deg_np.tolist(),
        "mean_cosine": float(np.mean(cos_np)),
        "grassmann_overlap": float(np.mean(cos_np ** 2)),
        "mean_angle_deg": float(np.mean(deg_np)),
        "median_angle_deg": float(np.median(deg_np)),
        "min_angle_deg": float(np.min(deg_np)),
        "max_angle_deg": float(np.max(deg_np)),
    }
