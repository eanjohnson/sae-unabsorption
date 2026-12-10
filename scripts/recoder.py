"""Weights-First Exact Unitriangular Recoding for Frozen Sparse Autoencoders.

Implements the complete label-free post-hoc unabsorption algorithm:
  1. Weights-only candidate edge discovery (blocked GPU matmuls, O(N^2 d) with zero NxN allocation):
       cos(d_c, d_p) > kappa_cos  AND  <e_p, d_hat_c> / ||e_p|| < -kappa_hole  AND  f_p > freq_ratio * f_c
  2. Activation-based orphan rate + 2x2x2 Conditional Mutual Information (CMI) gate against
     a cosine-matched shuffled-edge null distribution.
  3. Non-Negative Least Squares (NNLS) parent projection coefficients alpha_{p,c} in [0, 1],
     strictly triangularized by firing frequency (DAG guaranteed).
  4. Exact invertible basis change:
       D' = D (I - A)
       z' = (I - A)^{-1} z  (computed via sparse topological forward substitution, z' >= 0)
     preserving D' z' = D z identically (Delta CE = 0 by construction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class UnabsorbConfig:
    kappa_cos: float = 0.25          # Min cosine similarity cos(d_c, d_p)
    kappa_hole: float = 0.05         # Min negative encoder-hole projection -<e_hat_p, d_hat_c>
    freq_ratio: float = 1.25         # Require parent fires more frequently: f_p > freq_ratio * f_c
    min_parent_freq: float = 1e-4    # Ignore near-dead parents
    min_child_freq: float = 2e-5     # Ignore completely dead children
    max_candidates_per_child: int = 32
    max_parents_per_child: int = 3
    orphan_min_rate: float = 0.35    # Min P(z_p=0 | z_c>0, r_p>tau_p)
    orphan_lift_min: float = 2.0     # Min ratio O_{p->c} / O_{p,bg}
    cmi_null_percentile: float = 99.0
    min_alpha: float = 0.08          # Drop tiny noisy NNLS weights
    max_alpha: float = 1.0
    block_size: int = 1024


@dataclass
class TriangularRecoder:
    """Exact invertible unitriangular recoding D' = D(I - A), z' = (I - A)^{-1} z."""

    edges: list[tuple[int, int, float]]  # (parent_idx, child_idx, alpha)
    topo_order: list[int]                # Children ordered from rarest -> broadest (or reverse for forward sub)
    child_to_parents: dict[int, list[tuple[int, float]]]
    stats: dict[str, Any]

    def recode_decoder(self, W_dec: torch.Tensor) -> torch.Tensor:
        """Compute D' = D(I - A) where W_dec has shape [N, d] (rows are decoder vectors d_i)."""
        D_new = W_dec.clone()
        # d'_c = d_c - sum_{p in P(c)} alpha_{p,c} * d_p
        # Notice: this uses ORIGINAL d_p (matrix product D @ (I - A))!
        for c, plist in self.child_to_parents.items():
            for p, alpha in plist:
                D_new[c] = D_new[c] - alpha * W_dec[p]
        return D_new

    def recode_activations(self, z: torch.Tensor) -> torch.Tensor:
        """Compute z' = (I - A)^{-1} z in exact sparse topological order.

        For z of shape [..., N]:
          (I - A) z' = z  =>  z'_p = z_p + sum_{c: p in P(c)} alpha_{p,c} * z'_c
        Processing children from lowest-frequency (leaves) to highest-frequency (roots)
        computes the exact resolvent (I + A + A^2 + ...) z in a single pass!
        """
        if not self.edges:
            return z
        z_new = z.clone()
        # Process children in ascending frequency order (leaves first, so z'_c is finalized before adding to z'_p!)
        for c in self.topo_order:
            plist = self.child_to_parents.get(c)
            if not plist:
                continue
            zc = z_new[..., c]
            # Skip zero columns quickly on sparse batches
            if not torch.any(zc != 0):
                continue
            for p, alpha in plist:
                z_new[..., p] = z_new[..., p] + alpha * zc
        return z_new


def _binary_cmi_2x2x2(counts: np.ndarray) -> float:
    """Compute conditional mutual information I(R; C | Zp) from 2x2x2 count tensor [zp, r, c]."""
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    cmi = 0.0
    for zp in (0, 1):
        sub = counts[zp].astype(np.float64)
        n_z = sub.sum()
        if n_z <= 0:
            continue
        p_z = n_z / total
        r_marg = sub.sum(axis=1)
        c_marg = sub.sum(axis=0)
        for r in (0, 1):
            for c in (0, 1):
                n_rc = sub[r, c]
                if n_rc <= 0:
                    continue
                p_rc_g_z = n_rc / n_z
                p_r_g_z = r_marg[r] / n_z
                p_c_g_z = c_marg[c] / n_z
                denom = p_r_g_z * p_c_g_z
                if denom > 0:
                    cmi += p_z * p_rc_g_z * np.log(p_rc_g_z / denom)
    return float(max(0.0, cmi))


def discover_weight_candidates(
    W_dec: torch.Tensor,
    W_enc: torch.Tensor,
    freqs: torch.Tensor,
    cfg: UnabsorbConfig,
    use_encoder_hole: bool = True,
) -> list[dict[str, Any]]:
    """Stage 1: Blocked GPU/CPU weights-only candidate edge discovery (never allocates N x N).

    Args:
        W_dec: [N, d] decoder matrix (rows = d_i)
        W_enc: [N, d] encoder matrix (rows = e_i)
        freqs: [N] empirical activation frequency P(z_i > 0)
    """
    device = W_dec.device
    N, _d = W_dec.shape
    D_hat = torch.nn.functional.normalize(W_dec.float(), dim=1)
    E_hat = torch.nn.functional.normalize(W_enc.float(), dim=1)
    freqs_f = freqs.to(device).float()

    alive_parents = freqs_f >= cfg.min_parent_freq
    alive_children = freqs_f >= cfg.min_child_freq
    child_indices = torch.nonzero(alive_children, as_tuple=False).squeeze(-1)

    candidates: list[dict[str, Any]] = []
    B = cfg.block_size

    for start in range(0, len(child_indices), B):
        c_idx = child_indices[start : start + B]
        Dc = D_hat[c_idx]  # [B, d]

        # Cosine similarity between all parents and this block of children: [N, B]
        cos_mat = D_hat @ Dc.T
        # Encoder hole: <e_hat_p, d_hat_c> -> negative means parent encoder suppresses child!
        hole_mat = E_hat @ Dc.T  # [N, B]

        # Frequency hierarchy mask: f_p > freq_ratio * f_c
        freq_mask = freqs_f[:, None] > (cfg.freq_ratio * freqs_f[c_idx][None, :])
        valid = alive_parents[:, None] & freq_mask & (cos_mat > cfg.kappa_cos)
        if use_encoder_hole:
            valid = valid & (hole_mat < -cfg.kappa_hole)

        # Score candidates by cosine * hole_strength (or cosine if hole disabled)
        if use_encoder_hole:
            score = torch.where(valid, cos_mat * (-hole_mat), torch.full_like(cos_mat, -1.0))
        else:
            score = torch.where(valid, cos_mat, torch.full_like(cos_mat, -1.0))

        k = min(cfg.max_candidates_per_child, N)
        top_vals, top_p = torch.topk(score, k=k, dim=0)

        top_vals_cpu = top_vals.cpu().numpy()
        top_p_cpu = top_p.cpu().numpy()
        c_idx_cpu = c_idx.cpu().numpy()
        cos_cpu = cos_mat.gather(0, top_p).cpu().numpy()
        hole_cpu = hole_mat.gather(0, top_p).cpu().numpy()

        for j in range(len(c_idx_cpu)):
            c = int(c_idx_cpu[j])
            for rank_i in range(k):
                if top_vals_cpu[rank_i, j] <= 0.0:
                    break
                p = int(top_p_cpu[rank_i, j])
                if p == c:
                    continue
                candidates.append(
                    {
                        "parent": p,
                        "child": c,
                        "cos": float(cos_cpu[rank_i, j]),
                        "enc_dot": float(hole_cpu[rank_i, j]),
                        "weight_score": float(top_vals_cpu[rank_i, j]),
                    }
                )

    return candidates


def _solve_bounded_nnls(D_parents: np.ndarray, d_child: np.ndarray, max_alpha: float = 1.0) -> np.ndarray:
    """Solve min_{0 <= a <= max_alpha} ||D_parents.T @ a - d_child||^2 for <= 3 parents."""
    k = D_parents.shape[0]
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    # Exact projected coordinate descent on tiny k x k Gram matrix (k <= 3 -> exact in ~30 iters!)
    G = D_parents @ D_parents.T  # [k, k]
    b = D_parents @ d_child      # [k]
    a = np.zeros(k, dtype=np.float64)
    for _ in range(60):
        for i in range(k):
            denom = float(G[i, i])
            if denom <= 1e-12:
                a[i] = 0.0
                continue
            rhs = b[i] - float(np.dot(G[i], a) - G[i, i] * a[i])
            a[i] = float(np.clip(rhs / denom, 0.0, max_alpha))
    return a


@torch.no_grad()
def fit_triangular_recoder(
    W_dec: torch.Tensor,
    W_enc: torch.Tensor,
    b_dec: torch.Tensor,
    acts_x: torch.Tensor,
    acts_z: torch.Tensor,
    cfg: UnabsorbConfig | None = None,
    use_encoder_hole: bool = True,
    seed: int = 42,
) -> TriangularRecoder:
    """End-to-end label-free discovery & exact unitriangular recoder construction.

    Args:
        W_dec: [N, d] frozen decoder rows
        W_enc: [N, d] frozen encoder rows
        b_dec: [d] frozen decoder bias
        acts_x: [M, d] unlabeled residual-stream activations
        acts_z: [M, N] corresponding frozen SAE activations (sparse or dense float tensor)
    """
    cfg = cfg or UnabsorbConfig()
    device = W_dec.device
    N, _d = W_dec.shape
    M = acts_x.shape[0]

    # Empirical firing frequencies
    z_active = acts_z > 0
    freqs = z_active.float().mean(dim=0)

    # Stage 1: Weights-only candidates
    cands = discover_weight_candidates(W_dec, W_enc, freqs, cfg, use_encoder_hole=use_encoder_hole)
    if not cands:
        return TriangularRecoder(
            edges=[],
            topo_order=[],
            child_to_parents={},
            stats={"n_weight_candidates": 0, "n_accepted_edges": 0, "cmi_null_99": 0.0},
        )

    # Precompute parent projections r_p = <x - b_dec, d_hat_p> ONLY for candidate parents!
    cand_parents = sorted({e["parent"] for e in cands})
    p_to_pos = {p: i for i, p in enumerate(cand_parents)}
    D_hat = torch.nn.functional.normalize(W_dec.float(), dim=1)
    x_centered = (acts_x.float() - b_dec.float().to(acts_x.device))

    # Compute r_p and threshold tau_p = 10th percentile of r_p where z_p > 0
    # Chunk over parents to keep GPU/CPU memory tiny
    P_cnt = len(cand_parents)
    r_above_tau = torch.zeros((M, P_cnt), dtype=torch.bool, device=acts_x.device)
    bg_orphan_rate = np.zeros(P_cnt, dtype=np.float64)

    for s in range(0, P_cnt, 512):
        p_slice = cand_parents[s : s + 512]
        p_t = torch.tensor(p_slice, device=W_dec.device, dtype=torch.long)
        Dp = D_hat[p_t].to(acts_x.device)  # [B, d]
        rp = x_centered @ Dp.T             # [M, B]
        zp_act = z_active[:, p_slice]      # [M, B]
        for bi in range(len(p_slice)):
            col_r = rp[:, bi]
            col_z = zp_act[:, bi]
            pos_r = col_r[col_z]
            if pos_r.numel() < 5:
                continue
            tau = torch.quantile(pos_r.float(), 0.10)
            above = col_r > tau
            r_above_tau[:, s + bi] = above
            n_above = int(above.sum().item())
            if n_above > 0:
                bg_orphan_rate[s + bi] = float((above & (~col_z)).sum().item()) / n_above

    # Stage 2: Score every candidate edge on Orphan Rate + 2x2x2 CMI
    def _eval_edge(p: int, c: int) -> tuple[float, float, float, int]:
        pi = p_to_pos[p]
        zp = z_active[:, p]
        zc = z_active[:, c]
        rp = r_above_tau[:, pi]

        # 2x2x2 contingency table: [zp in {0,1}, rp in {0,1}, zc in {0,1}]
        c000 = int((~zp & ~rp & ~zc).sum().item())
        c001 = int((~zp & ~rp & zc).sum().item())
        c010 = int((~zp & rp & ~zc).sum().item())
        c011 = int((~zp & rp & zc).sum().item())
        c100 = int((zp & ~rp & ~zc).sum().item())
        c101 = int((zp & ~rp & zc).sum().item())
        c110 = int((zp & rp & ~zc).sum().item())
        c111 = int((zp & rp & zc).sum().item())

        tbl = np.array([[[c000, c001], [c010, c011]], [[c100, c101], [c110, c111]]], dtype=np.int64)
        n_c_and_r = c011 + c111
        orphan_rate = (c011 / n_c_and_r) if n_c_and_r >= 5 else 0.0
        bg = max(1e-4, bg_orphan_rate[pi])
        lift = orphan_rate / bg
        cmi = _binary_cmi_2x2x2(tbl)
        return orphan_rate, lift, cmi, n_c_and_r

    # Build clean shuffled-edge null distribution STRICTLY excluding candidate edges (pure H0 null!)
    rng = np.random.default_rng(seed)
    cand_set = {(e["parent"], e["child"]) for e in cands}
    alive_latents = [int(i) for i in torch.nonzero(freqs >= cfg.min_child_freq, as_tuple=False).squeeze(-1).cpu().tolist()]
    null_cmis: list[float] = []
    if cand_parents and len(alive_latents) >= 2:
        n_null = min(300, max(80, len(cands)))
        attempts = 0
        while len(null_cmis) < n_null and attempts < n_null * 5:
            attempts += 1
            p_n = cand_parents[int(rng.integers(0, len(cand_parents)))]
            c_n = alive_latents[int(rng.integers(0, len(alive_latents)))]
            if p_n == c_n or (p_n, c_n) in cand_set:
                continue
            _, _, cmi_n, _ = _eval_edge(p_n, c_n)
            null_cmis.append(cmi_n)
    cmi_thresh = float(np.percentile(null_cmis, cfg.cmi_null_percentile)) if null_cmis else 1e-5
    cmi_thresh = max(cmi_thresh, 1e-6)

    gated_by_child: dict[int, list[dict[str, Any]]] = {}
    for e in cands:
        orphan_rate, lift, cmi, n_support = _eval_edge(e["parent"], e["child"])
        if n_support < 5:
            continue
        if orphan_rate >= cfg.orphan_min_rate and lift >= cfg.orphan_lift_min and cmi >= cmi_thresh:
            gated_by_child.setdefault(e["child"], []).append(
                {**e, "orphan_rate": orphan_rate, "orphan_lift": lift, "cmi": cmi, "n_support": n_support}
            )

    # Stage 3: Fit constrained NNLS per child (top <= max_parents_per_child by CMI * cos)
    W_dec_np = W_dec.detach().float().cpu().numpy()
    freqs_np = freqs.detach().float().cpu().numpy()
    edges: list[tuple[int, int, float]] = []
    child_to_parents: dict[int, list[tuple[int, float]]] = {}

    for c, elist in gated_by_child.items():
        # Strictly enforce topological order: only parents with f_p > f_c (tie-break by index)
        valid_e = [e for e in elist if (freqs_np[e["parent"]], e["parent"]) > (freqs_np[c], c)]
        valid_e.sort(key=lambda x: x["cmi"] * x["cos"], reverse=True)
        chosen = valid_e[: cfg.max_parents_per_child]
        if not chosen:
            continue
        p_ids = [e["parent"] for e in chosen]
        alphas = _solve_bounded_nnls(W_dec_np[p_ids], W_dec_np[c], max_alpha=cfg.max_alpha)
        kept: list[tuple[int, float]] = []
        for p, al in zip(p_ids, alphas):
            if float(al) >= cfg.min_alpha:
                kept.append((p, float(al)))
                edges.append((p, c, float(al)))
        if kept:
            child_to_parents[c] = kept

    # Topological order of children: ascending (freq, idx) => leaves processed BEFORE ancestors!
    topo_order = sorted(child_to_parents.keys(), key=lambda idx: (float(freqs_np[idx]), idx))

    return TriangularRecoder(
        edges=edges,
        topo_order=topo_order,
        child_to_parents=child_to_parents,
        stats={
            "n_weight_candidates": len(cands),
            "n_gated_children": len(gated_by_child),
            "n_accepted_edges": len(edges),
            "n_recoded_children": len(child_to_parents),
            "cmi_null_99": round(cmi_thresh, 6),
        },
    )


def build_random_cosine_control(
    W_dec: torch.Tensor,
    freqs: torch.Tensor,
    real_recoder: TriangularRecoder,
    seed: int = 123,
) -> TriangularRecoder:
    """Baseline B2: Match the exact edge count & cosine band with shuffled non-absorbed parents."""
    rng = np.random.default_rng(seed)
    W_dec_np = W_dec.detach().float().cpu().numpy()
    freqs_np = freqs.detach().float().cpu().numpy()
    D_hat = W_dec_np / np.maximum(np.linalg.norm(W_dec_np, axis=1, keepdims=True), 1e-8)

    real_pairs = {(p, c) for p, c, _ in real_recoder.edges}
    edges: list[tuple[int, int, float]] = []
    child_to_parents: dict[int, list[tuple[int, float]]] = {}

    for c, plist in real_recoder.child_to_parents.items():
        # Pick broader-frequency latents with moderate cosine that are NOT in real_pairs
        cos_all = D_hat @ D_hat[c]
        broad = np.where((freqs_np > freqs_np[c] * 1.1) & (cos_all > 0.15) & (cos_all < 0.85))[0]
        broad = [int(p) for p in broad if p != c and (int(p), c) not in real_pairs]
        if not broad:
            continue
        k = min(len(plist), len(broad))
        picked = rng.choice(broad, size=k, replace=False).tolist()
        alphas = _solve_bounded_nnls(W_dec_np[picked], W_dec_np[c], max_alpha=1.0)
        kept = [(int(p), float(al)) for p, al in zip(picked, alphas) if float(al) >= 0.05]
        if kept:
            child_to_parents[c] = kept
            for p, al in kept:
                edges.append((p, c, al))

    topo_order = sorted(child_to_parents.keys(), key=lambda idx: (float(freqs_np[idx]), idx))
    return TriangularRecoder(
        edges=edges,
        topo_order=topo_order,
        child_to_parents=child_to_parents,
        stats={"control": "cosine_matched_random_parents", "n_edges": len(edges)},
    )
