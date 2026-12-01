"""Multi-parent merge algebra + streaming recipe geometry (prereg §2).

Shared per-parameter recipe operation used for (a) building an actual merged checkpoint and
(b) computing the recipe's effective task-vector coefficients WITHOUT materializing a held-out
merge. Streaming identity: with Delta_r = merged - base and task vectors tau_k = theta_k - base,
  G_kl = <tau_k, tau_l>,  h_k = <tau_k, Delta_r>,  ||Delta||^2 = <Delta,Delta>
  beta  = (G + 1e-6*tr(G)/K*I)^{-1} h
  rho   = sqrt(max(0, ||Delta||^2 - 2 beta.h + beta^T G beta)) / ||Delta||   (one pass, scalars only)

Methods: linear (sum_k w_k theta_k), task_arithmetic (base + lam*sum w_k tau_k), dare
(random drop+rescale per parent then task_arithmetic), ties (trim+sign-elect+avg agreeing),
slerp (2-parent spherical). weights w sum handling per method. Seeds frozen by caller.
"""
from __future__ import annotations

import numpy as np
import torch

REG = 1e-6


def _trim(tau, density):
    if density >= 1.0:
        return tau
    flat = tau.abs().flatten()
    k = max(1, int(density * flat.numel()))
    thr = torch.kthvalue(flat, flat.numel() - k + 1).values if k < flat.numel() else flat.min()
    return torch.where(tau.abs() >= thr, tau, torch.zeros_like(tau))


def _dare(tau, density, gen):
    if density >= 1.0:
        return tau
    mask = (torch.rand(tau.shape, generator=gen) < density).to(tau.dtype).to(tau.device)  # gen is CPU -> move to tau's device
    return mask * tau / density


def recipe_delta_param(base_p, taus, method, weights, density, lam, gen):
    """Per-parameter merged-update Delta_p = merged_p - base_p. taus: list of K tensors."""
    w = weights
    if method == "linear":
        return sum(w[k] * taus[k] for k in range(len(taus)))
    if method == "task_arithmetic":
        return lam * sum(w[k] * taus[k] for k in range(len(taus)))
    if method == "dare":
        return lam * sum(w[k] * _dare(taus[k], density, gen) for k in range(len(taus)))
    if method == "slerp":  # 2-parent spherical on theta = base + tau
        a, b = (base_p + taus[0]).flatten().double(), (base_p + taus[1]).flatten().double()
        na, nb = a.norm(), b.norm()
        t = w[1]
        if na < 1e-8 or nb < 1e-8:
            merged = (1 - t) * a + t * b
        else:
            dot = (a / na).dot(b / nb).clamp(-1, 1); om = torch.arccos(dot); so = torch.sin(om)
            merged = ((1 - t) * a + t * b) if so.abs() < 1e-6 else \
                (torch.sin((1 - t) * om) / so * a + torch.sin(t * om) / so * b)
        return (merged.reshape(base_p.shape).to(base_p.dtype) - base_p)
    if method == "ties":
        # Standard TIES (Yadav et al.): elect the sign from the WEIGHTED sum, but take the disjoint
        # mean over the agreeing RAW task vectors. Carrying the weights into the mean as well scales
        # every surviving coordinate a second time, shrinking the merged task vector by an extra
        # factor of w (0.5x at two equal-weighted parents, 0.33x at three).
        tr = [_trim(taus[k], density) for k in range(len(taus))]
        weighted = torch.stack([w[k] * tr[k] for k in range(len(taus))])   # sign election only
        raw = torch.stack(tr)                                             # magnitudes for the mean
        elected = torch.sign(weighted.sum(0))
        agree = (torch.sign(raw) == elected.unsqueeze(0)).to(raw.dtype) * (elected.unsqueeze(0) != 0)
        num = (raw * agree).sum(0); den = agree.sum(0).clamp(min=1.0)
        return lam * (num / den)
    raise ValueError(f"unknown method {method}")


def stream_geometry(base_sd, parent_sds, method, weights, density=0.5, lam=1.0, seed=2026):
    """One streaming pass -> (G (K,K), h (K,), normD2, beta (K,), rho). No checkpoint saved."""
    K = len(parent_sds)
    G = np.zeros((K, K)); h = np.zeros(K); nD2 = 0.0
    gen = torch.Generator().manual_seed(seed)
    for name, bp in base_sd.items():
        if any(name not in p or p[name].shape != bp.shape for p in parent_sds):
            continue
        bpf = bp.float()
        taus = [parent_sds[k][name].float() - bpf for k in range(K)]
        dp = recipe_delta_param(bpf, taus, method, weights, density, lam, gen).float()
        nD2 += float((dp * dp).sum())
        for k in range(K):
            h[k] += float((taus[k] * dp).sum())
            for l in range(k, K):
                v = float((taus[k] * taus[l]).sum()); G[k, l] += v
                if l != k:
                    G[l, k] += v
    reg = REG * (np.trace(G) / max(K, 1))
    beta = np.linalg.solve(G + reg * np.eye(K), h)
    rho = float(np.sqrt(max(0.0, nD2 - 2 * beta @ h + beta @ G @ beta)) / max(np.sqrt(nD2), 1e-12))
    return {"G": G.tolist(), "h": h.tolist(), "normD2": nD2, "beta": beta.tolist(), "rho": rho}


def build_merge(base_sd, parent_sds, method, weights, density=0.5, lam=1.0, seed=2026):
    """Return merged state dict (bf16) = base + Delta_r. Used only AFTER Stage-B lock."""
    gen = torch.Generator().manual_seed(seed)
    merged = {}
    for name, bp in base_sd.items():
        if any(name not in p or p[name].shape != bp.shape for p in parent_sds):
            merged[name] = bp
            continue
        bpf = bp.float()
        taus = [parent_sds[k][name].float() - bpf for k in range(len(parent_sds))]
        merged[name] = (bpf + recipe_delta_param(bpf, taus, method, weights, density, lam, gen)).to(torch.bfloat16)
    return merged


def _selftest():
    torch.manual_seed(0)
    base = {"w": torch.randn(64, 64)}
    P = [{"w": base["w"] + 0.3 * torch.randn(64, 64)} for _ in range(3)]
    # Linear must recover nominal weights (beta ~= w) and rho ~= 0
    w = [0.5, 0.3, 0.2]
    g = stream_geometry(base, P, "linear", w)
    beta = np.array(g["beta"])
    print("linear beta:", np.round(beta, 3), "rho:", round(g["rho"], 4))
    assert np.allclose(beta, w, atol=1e-3) and g["rho"] < 1e-3, "linear geometry FAILED"
    # TIES: rho should be > 0 (off-span residual from trim/sign-election)
    gt = stream_geometry(base, P, "ties", [1, 1, 1], density=0.3)
    print("ties beta:", np.round(gt["beta"], 3), "rho:", round(gt["rho"], 4))
    assert gt["rho"] > 0, "ties rho should be positive"
    # build_merge(linear) == sum w_k theta_k
    m = build_merge(base, P, "linear", w)
    expect = sum(w[k] * (base["w"] + (P[k]["w"] - base["w"])) for k in range(3))
    assert torch.allclose(m["w"].float(), expect.float(), atol=1e-2), "build_merge FAILED"
    print("RECIPE_SELFTEST_OK")


if __name__ == "__main__":
    _selftest()
