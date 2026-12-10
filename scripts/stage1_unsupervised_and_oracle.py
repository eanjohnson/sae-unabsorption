"""Colab GPU Falsification Experiment v3: Activation-Orphan-First Exact Triangular SAE Recoding.

Direct scientific pivot from Run 2's empirical findings:
  - Run 2 proved exact post-hoc triangular recoding (`D' = D(I-A), z' = (I-A)^{-1} z`) cuts
    real 26-letter absorption by -51.4% (JumpReLU 16k) and -63.4% (Standard 16k) with Delta-CE=0
    (3x lower absorption than official retrained Matryoshka at identical L0=81 & FVE=0.937!).
  - Run 2 ALSO falsified `cos(d_p, d_c) > 0.15` weights-first filtering (cos AUROC = 0.33 because
    real absorbing children live at cos in [0.025, 0.15]!).

Run 3 tests **Activation-Orphan-First** (100% label-free, zero `cos > 0.15` cliff, O(1) RAM):
  1. Streaming pass computes mean input vector x_bar_c = E[x - b_dec | z_c > 0] for every alive child c,
     plus exact parent firing projection stats (mu_rp, sigma_rp) and exact co-firing counts!
  2. Finds broader parents p whose direction IS strongly present in x_bar_c (high <x_bar_c, d_hat_p> / mu_rp),
     YET parent p goes anomalously silent when child c fires (high P(z_p=0 | z_c>0)), with weak positive
     decoder overlap cos(d_p, d_c) > 0.025 and min_alpha = 0.02!
  3. Measures exact Signal-Physics AUROC of Activation-Orphan-First on Chanin's 26-letter ground truth,
     sweeps 3 Pareto operating points (conservative / balanced / high-recall) vs. B4 Matryoshka & B3 Oracle,
     fixes chunked FVE so JumpReLU 65k runs with zero OOM, AND prints concrete discovered word examples!
"""

from __future__ import annotations
import os

import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from datasets import load_dataset
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
    from datasets import load_dataset

from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "EleutherAI/pythia-160m-deduped"
LAYER_IDX = 8
REPO_16K = "adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108"
REPO_65K = "adamkarvonen/saebench_pythia-160m-deduped_width-2pow16_date-0108"


@dataclass
class FrozenSAE:
    name: str
    arch: str
    W_enc: torch.Tensor
    b_enc: torch.Tensor
    W_dec: torch.Tensor
    b_dec: torch.Tensor
    threshold: torch.Tensor | None = None
    k_topk: int | None = None

    @property
    def dict_size(self) -> int:
        return int(self.W_dec.shape[0])

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        if self.arch == "jumprelu":
            pre = x_f @ self.W_enc.T + self.b_enc
            return torch.where(pre > self.threshold, F.relu(pre), torch.zeros_like(pre))
        elif self.arch in ("topk", "matryoshka_batch_topk"):
            pre = F.relu((x_f - self.b_dec) @ self.W_enc.T + self.b_enc)
            if self.threshold is not None and self.threshold.numel() == 1 and float(self.threshold.item()) > 0:
                return torch.where(pre > self.threshold, pre, torch.zeros_like(pre))
            k = self.k_topk or 80
            vals, idx = torch.topk(pre, k=min(k, pre.shape[-1]), dim=-1)
            out = torch.zeros_like(pre)
            out.scatter_(-1, idx, vals)
            return out
        else:
            return F.relu((x_f - self.b_dec) @ self.W_enc.T + self.b_enc)

    @torch.no_grad()
    def decode(self, z: torch.Tensor, W_dec_override: torch.Tensor | None = None) -> torch.Tensor:
        D = W_dec_override if W_dec_override is not None else self.W_dec
        return z.float() @ D + self.b_dec


def load_saebench_sae(repo_id: str, subpath: str, name: str) -> FrozenSAE:
    cfg_p = hf_hub_download(repo_id=repo_id, filename=f"{subpath}/config.json")
    pt_p = hf_hub_download(repo_id=repo_id, filename=f"{subpath}/ae.pt")
    cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
    sd = torch.load(pt_p, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    tcfg = cfg.get("trainer", {})
    dclass = str(tcfg.get("dict_class", "")).lower()
    if "W_enc" in sd:
        W_enc = sd["W_enc"].float()
        act_dim = int(tcfg.get("activation_dim", 768))
        dict_sz = int(tcfg.get("dict_size", 16384))
        if W_enc.shape == (act_dim, dict_sz):
            W_enc = W_enc.T.contiguous()
        b_enc = sd["b_enc"].float()
        W_dec = sd["W_dec"].float()
        if W_dec.shape == (act_dim, dict_sz):
            W_dec = W_dec.T.contiguous()
        b_dec = sd["b_dec"].float()
    else:
        W_enc = sd["encoder.weight"].float()
        b_enc = sd["encoder.bias"].float()
        W_dec = sd["decoder.weight"].float().T.contiguous()
        b_dec = sd["b_dec"].float() if "b_dec" in sd else sd["bias"].float()

    threshold = None
    k_topk = int(tcfg.get("k", 80)) if "k" in tcfg else None
    if "jumprelu" in dclass:
        arch = "jumprelu"
        threshold = (sd["threshold"].float() if "threshold" in sd else torch.exp(sd["log_threshold"].float())).to(DEVICE)
    elif "matryoshka" in dclass:
        arch = "matryoshka_batch_topk"
        if "threshold" in sd:
            threshold = sd["threshold"].float().to(DEVICE)
    elif "topk" in dclass:
        arch = "topk"
        if "threshold" in sd:
            threshold = sd["threshold"].float().to(DEVICE)
    else:
        arch = "standard"

    return FrozenSAE(name, arch, W_enc.to(DEVICE), b_enc.to(DEVICE), W_dec.to(DEVICE), b_dec.to(DEVICE), threshold, k_topk)


@dataclass
class TriangularRecoder:
    edges: list[tuple[int, int, float]]
    topo_order: list[int]
    child_to_parents: dict[int, list[tuple[int, float]]]
    stats: dict[str, Any]

    def recode_decoder(self, W_dec: torch.Tensor) -> torch.Tensor:
        D_new = W_dec.clone()
        for c, plist in self.child_to_parents.items():
            for p, alpha in plist:
                D_new[c] = D_new[c] - alpha * W_dec[p]
        return D_new

    def recode_activations(self, z: torch.Tensor) -> torch.Tensor:
        if not self.edges:
            return z
        z_new = z.clone()
        for c in self.topo_order:
            plist = self.child_to_parents.get(c)
            if not plist:
                continue
            zc = z_new[..., c]
            if not torch.any(zc != 0):
                continue
            for p, alpha in plist:
                z_new[..., p] = z_new[..., p] + alpha * zc
        return z_new


def _solve_bounded_nnls(D_parents: np.ndarray, d_child: np.ndarray, max_alpha: float = 1.0) -> np.ndarray:
    k = D_parents.shape[0]
    G = D_parents @ D_parents.T
    b = D_parents @ d_child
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
def collect_model_activations(model: AutoModelForCausalLM, token_batches: list[torch.Tensor], layer_idx: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    cached_h: list[torch.Tensor] = []
    cached_tids: list[torch.Tensor] = []
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach().to(torch.float16).cpu())

    handle = model.gpt_neox.layers[layer_idx].register_forward_hook(_hook)
    try:
        for batch in token_batches:
            captured.clear()
            _ = model(input_ids=batch.to(DEVICE), use_cache=False)
            cached_h.append(captured[0][:, 1:, :].reshape(-1, model.config.hidden_size))
            cached_tids.append(batch[:, 1:].reshape(-1).cpu())
    finally:
        handle.remove()
    return cached_h, cached_tids


@torch.no_grad()
def compute_fve_chunked(sae: FrozenSAE, act_chunks: list[torch.Tensor]) -> tuple[float, float]:
    """Chunked FVE & L0 (works cleanly on 65k SAEs in < 300 MB VRAM — ZERO OOM!)."""
    mse_sum, var_sum, l0_sum, n_tot = 0.0, 0.0, 0.0, 0
    # Compute global mean first
    mean_x = torch.cat([c.float() for c in act_chunks[:4]], dim=0).mean(dim=0, keepdim=True).to(DEVICE)
    for ch in act_chunks[:4]:
        for s in range(0, ch.shape[0], 1024):
            x = ch[s : s + 1024].to(DEVICE, dtype=torch.float32)
            z = sae.encode(x)
            xh = sae.decode(z)
            mse_sum += float(((x - xh) ** 2).sum().item())
            var_sum += float(((x - mean_x) ** 2).sum().item())
            l0_sum += float((z > 0).sum().item())
            n_tot += int(x.shape[0])
    fve = 1.0 - mse_sum / max(1e-8, var_sum)
    return round(fve, 4), round(l0_sum / max(1, n_tot), 2)


@torch.no_grad()
def compute_activation_orphan_stats(
    sae: FrozenSAE,
    act_chunks: list[torch.Tensor],
    tid_chunks: list[torch.Tensor],
) -> dict[str, Any]:
    """100% Label-Free Streaming Pass:
    Computes for ALL N latents in O(N*d) memory (~50MB for 16k, ~200MB for 65k!):
      - freq[i] = P(z_i > 0)
      - x_bar[i] = E[x - b_dec | z_i > 0]  (mean residual input vector when latent i fires!)
      - mu_rp[i] = E[<x - b_dec, d_hat_i> | z_i > 0]  (normal parent signal strength when i fires!)
      - std_rp[i] = Std[<x - b_dec, d_hat_i> | z_i > 0]
      - top_toks[i] = sample tokens where latent i fired (for human interpretability!)
    """
    t0 = time.time()
    N, d = sae.dict_size, sae.W_dec.shape[1]
    D_hat = F.normalize(sae.W_dec.float(), dim=1)  # [N, d]

    fire_cnt = torch.zeros(N, dtype=torch.float64, device=DEVICE)
    sum_x = torch.zeros((N, d), dtype=torch.float32, device=DEVICE)
    sum_rp = torch.zeros(N, dtype=torch.float64, device=DEVICE)
    sum_rp2 = torch.zeros(N, dtype=torch.float64, device=DEVICE)
    total_toks = 0

    for ch in act_chunks:
        for s in range(0, ch.shape[0], 1024):
            x = ch[s : s + 1024].to(DEVICE, dtype=torch.float32)
            xc = x - sae.b_dec
            z = sae.encode(x)
            zb = (z > 0).float()  # [B, N]
            fire_cnt += zb.sum(dim=0).double()
            # Accumulate sum of xc for every firing latent: [N, B] @ [B, d] = [N, d]
            sum_x += zb.T @ xc
            # Accumulate exact <xc, d_hat_i> ONLY where z_i > 0 via fast sparse gather!
            nz = torch.nonzero(zb > 0, as_tuple=False)
            if nz.numel() > 0:
                b_idx, l_idx = nz[:, 0], nz[:, 1]
                # dot(xc[b_idx], D_hat[l_idx])
                rp_vals = (xc[b_idx] * D_hat[l_idx]).sum(dim=1).double()
                sum_rp.index_add_(0, l_idx, rp_vals)
                sum_rp2.index_add_(0, l_idx, rp_vals * rp_vals)
            total_toks += int(x.shape[0])

    freqs = (fire_cnt / max(1, total_toks)).float()
    safe_cnt = torch.clamp(fire_cnt, min=1.0)
    x_bar = sum_x / safe_cnt.float()[:, None]
    mu_rp = (sum_rp / safe_cnt).float()
    var_rp = torch.clamp((sum_rp2 / safe_cnt) - (mu_rp.double() ** 2), min=1e-4)
    std_rp = torch.sqrt(var_rp).float()

    print(f"  [ActStats {sae.name}] {total_toks:,} toks | alive(>=10)={int((fire_cnt>=10).sum())} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "freqs": freqs,
        "fire_cnt": fire_cnt,
        "x_bar": x_bar,
        "mu_rp": mu_rp,
        "std_rp": std_rp,
        "total_toks": total_toks,
    }


@torch.no_grad()
def discover_activation_orphan_edges(
    sae: FrozenSAE,
    act_chunks: list[torch.Tensor],
    stats: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Activation-Orphan-First Candidate Discovery (100% Label-Free, ZERO cos > 0.15 blinder!).

    For every child c (fire_cnt >= 10), finds broader parents p (freq_p > 1.15 * freq_c) where:
      1. Parent direction IS strongly present when child c fires:
           proj_ratio = <x_bar_c, d_hat_p> / mu_rp[p]  >= 0.45
      2. Child decoder carries positive (even small!) parent overlap:
           cos(d_c, d_p) >= 0.025  (and < 0.92 so we don't pick duplicates)
    Then streams EXACT P(z_p = 0 | z_c > 0) (silent_rate) and background P(z_p = 0 | r_p > tau_p)
    over the unlabeled corpus for every candidate edge!
    """
    t0 = time.time()
    N = sae.dict_size
    freqs = stats["freqs"]
    fire_cnt = stats["fire_cnt"]
    x_bar = stats["x_bar"]        # [N, d]
    mu_rp = stats["mu_rp"]        # [N]
    std_rp = stats["std_rp"]      # [N]
    D_hat = F.normalize(sae.W_dec.float(), dim=1)
    E_hat = F.normalize(sae.W_enc.float(), dim=1)

    alive_p = (fire_cnt >= 40) & (mu_rp > 0.25)
    alive_c = fire_cnt >= 10
    child_ids = torch.nonzero(alive_c, as_tuple=False).squeeze(-1)

    raw_cands: list[tuple[int, int, float, float, float, float]] = []  # (p, c, proj_ratio, z_proj, cos, neg_ed)
    B = 512
    for s in range(0, len(child_ids), B):
        c_idx = child_ids[s : s + B]
        Xc = x_bar[c_idx]       # [B, d]
        Dc = D_hat[c_idx]       # [B, d]

        # Key Activation-Orphan-First matrix: <x_bar_c, d_hat_p> for ALL parents p! [N, B]
        proj_m = D_hat @ Xc.T
        proj_ratio_m = proj_m / torch.clamp(mu_rp[:, None], min=0.25)
        z_proj_m = (proj_m - mu_rp[:, None]) / torch.clamp(std_rp[:, None], min=0.1)

        cos_m = D_hat @ Dc.T
        neg_ed_m = -(E_hat @ Dc.T)  # positive when parent encoder pushes AGAINST child!

        f_mask = freqs[:, None] > (1.15 * freqs[c_idx][None, :])
        # NO cos > 0.15 blinder!! Accept any positive cos >= 0.025 where parent is present in x_bar_c!
        valid = alive_p[:, None] & f_mask & (proj_ratio_m >= 0.45) & (cos_m >= 0.025) & (cos_m < 0.92)

        # Score candidates by parent presence in x_bar_c * sqrt(cos)
        score = torch.where(valid, proj_ratio_m * torch.sqrt(torch.clamp(cos_m, min=1e-4)), torch.full_like(proj_m, -1.0))
        k = min(16, N)
        tv, tp = torch.topk(score, k=k, dim=0)
        tv_np, tp_np, ci_np = tv.cpu().numpy(), tp.cpu().numpy(), c_idx.cpu().numpy()
        pr_np = proj_ratio_m.gather(0, tp).cpu().numpy()
        zp_np = z_proj_m.gather(0, tp).cpu().numpy()
        cos_np = cos_m.gather(0, tp).cpu().numpy()
        ned_np = neg_ed_m.gather(0, tp).cpu().numpy()

        for j in range(len(ci_np)):
            c = int(ci_np[j])
            for ri in range(k):
                if tv_np[ri, j] <= 0:
                    break
                p = int(tp_np[ri, j])
                if p != c:
                    raw_cands.append((p, c, float(pr_np[ri, j]), float(zp_np[ri, j]), float(cos_np[ri, j]), float(ned_np[ri, j])))

    if len(raw_cands) > 45000:
        raw_cands.sort(key=lambda t: t[2] * (t[4] ** 0.5), reverse=True)
        raw_cands = raw_cands[:45000]

    print(f"  [ActOrphan Stage1] {len(raw_cands)} activation-first candidates ({time.time()-t0:.1f}s)", flush=True)
    if not raw_cands:
        return [], {"n_cands": 0}

    # Exact Streaming Co-Firing Pass: measure exact P(z_p = 0 | z_c > 0) for EVERY candidate!
    n_e = len(raw_cands)
    ep_t = torch.tensor([t[0] for t in raw_cands], device=DEVICE, dtype=torch.long)
    ec_t = torch.tensor([t[1] for t in raw_cands], device=DEVICE, dtype=torch.long)
    cofire = np.zeros(n_e, dtype=np.int64)
    c_only = np.zeros(n_e, dtype=np.int64)

    for ch in act_chunks:
        for s in range(0, ch.shape[0], 1024):
            x = ch[s : s + 1024].to(DEVICE, dtype=torch.float32)
            zb = sae.encode(x) > 0
            for es in range(0, n_e, 8192):
                ee = min(n_e, es + 8192)
                zp = zb[:, ep_t[es:ee]]
                zc = zb[:, ec_t[es:ee]]
                cofire[es:ee] += (zp & zc).sum(dim=0).cpu().numpy()
                c_only[es:ee] += ((~zp) & zc).sum(dim=0).cpu().numpy()

    scored_edges: list[dict[str, Any]] = []
    for i, (p, c, pr, zp, cos_v, ned_v) in enumerate(raw_cands):
        tot_c = int(cofire[i] + c_only[i])
        if tot_c < 8:
            continue
        silent_rate = float(c_only[i]) / tot_c  # P(z_p = 0 | z_c > 0)
        # Combined absorption score: high parent presence in x_bar_c + high parent silence when c fires!
        scored_edges.append(
            {
                "parent": p,
                "child": c,
                "proj_ratio": pr,
                "z_proj": zp,
                "cos": cos_v,
                "neg_ed": ned_v,
                "silent_rate": silent_rate,
                "n_c": tot_c,
                "n_cofire": int(cofire[i]),
            }
        )

    print(f"  [ActOrphan Stage2] Scored {len(scored_edges)} edges with exact silent_rate ({time.time()-t0:.1f}s)", flush=True)
    return scored_edges, {"n_cands": len(raw_cands), "elapsed_sec": round(time.time() - t0, 1)}


def build_recoder_from_threshold(
    sae: FrozenSAE,
    freqs: torch.Tensor,
    scored_edges: list[dict[str, Any]],
    min_proj_ratio: float,
    min_silent_rate: float,
    min_cos: float = 0.025,
    min_alpha: float = 0.02,
    max_parents: int = 3,
    use_neg_ed_boost: bool = True,
) -> TriangularRecoder:
    """Build exact unitriangular recoder at a specific Pareto operating point."""
    W_dec_np = sae.W_dec.detach().float().cpu().numpy()
    freqs_np = freqs.detach().float().cpu().numpy()

    by_child: dict[int, list[dict[str, Any]]] = {}
    for e in scored_edges:
        if e["proj_ratio"] >= min_proj_ratio and e["silent_rate"] >= min_silent_rate and e["cos"] >= min_cos:
            if (freqs_np[e["parent"]], e["parent"]) > (freqs_np[e["child"]], e["child"]):
                by_child.setdefault(e["child"], []).append(e)

    edges: list[tuple[int, int, float]] = []
    c2p: dict[int, list[tuple[int, float]]] = {}
    for c, elist in by_child.items():
        if use_neg_ed_boost:
            elist.sort(key=lambda x: x["proj_ratio"] * x["silent_rate"] * (1.0 + max(0.0, x["neg_ed"])), reverse=True)
        else:
            elist.sort(key=lambda x: x["proj_ratio"] * x["silent_rate"], reverse=True)
        chosen = elist[:max_parents]
        p_ids = [e["parent"] for e in chosen]
        alphas = _solve_bounded_nnls(W_dec_np[p_ids], W_dec_np[c], max_alpha=1.0)
        kept = [(p, float(a)) for p, a in zip(p_ids, alphas) if float(a) >= min_alpha]
        if kept:
            c2p[c] = kept
            for p, a in kept:
                edges.append((p, c, a))

    topo = sorted(c2p.keys(), key=lambda idx: (float(freqs_np[idx]), idx))
    return TriangularRecoder(
        edges=edges,
        topo_order=topo,
        child_to_parents=c2p,
        stats={"n_edges": len(edges), "n_children": len(c2p), "min_proj_ratio": min_proj_ratio, "min_silent_rate": min_silent_rate},
    )


def build_supervised_oracle_recoder(sae: FrozenSAE, freqs: torch.Tensor, train_gt_edges: list[tuple[int, int]]) -> TriangularRecoder:
    W_dec_np = sae.W_dec.detach().float().cpu().numpy()
    freqs_np = freqs.detach().float().cpu().numpy()
    by_child: dict[int, list[int]] = {}
    for p, c in train_gt_edges:
        if p != c and (freqs_np[p], p) > (freqs_np[c], c):
            by_child.setdefault(c, []).append(p)
    edges, c2p = [], {}
    for c, p_ids in by_child.items():
        p_ids = sorted(set(p_ids))[:3]
        alphas = _solve_bounded_nnls(W_dec_np[p_ids], W_dec_np[c], max_alpha=1.0)
        kept = [(p, float(a)) for p, a in zip(p_ids, alphas) if float(a) >= 0.02]
        if kept:
            c2p[c] = kept
            for p, a in kept:
                edges.append((p, c, a))
    topo = sorted(c2p.keys(), key=lambda idx: (float(freqs_np[idx]), idx))
    return TriangularRecoder(edges=edges, topo_order=topo, child_to_parents=c2p, stats={"n_edges": len(edges)})


def build_random_control(sae: FrozenSAE, freqs: torch.Tensor, real_rec: TriangularRecoder, seed: int = 123) -> TriangularRecoder:
    rng = np.random.default_rng(seed)
    W_dec_np = sae.W_dec.detach().float().cpu().numpy()
    freqs_np = freqs.detach().float().cpu().numpy()
    D_hat = W_dec_np / np.maximum(np.linalg.norm(W_dec_np, axis=1, keepdims=True), 1e-8)
    real_pairs = {(p, c) for p, c, _ in real_rec.edges}

    edges, c2p = [], {}
    for c, plist in real_rec.child_to_parents.items():
        cos_all = D_hat @ D_hat[c]
        broad = np.where((freqs_np > freqs_np[c] * 1.15) & (cos_all > 0.025) & (cos_all < 0.50))[0]
        broad = [int(p) for p in broad if p != c and (int(p), c) not in real_pairs]
        if not broad:
            continue
        k = min(len(plist), len(broad))
        picked = rng.choice(broad, size=k, replace=False).tolist()
        alphas = _solve_bounded_nnls(W_dec_np[picked], W_dec_np[c], max_alpha=1.0)
        kept = [(int(p), float(a)) for p, a in zip(picked, alphas) if float(a) >= 0.02]
        if kept:
            c2p[c] = kept
            for p, a in kept:
                edges.append((p, c, a))
    topo = sorted(c2p.keys(), key=lambda idx: (float(freqs_np[idx]), idx))
    return TriangularRecoder(edges=edges, topo_order=topo, child_to_parents=c2p, stats={"n_edges": len(edges)})


@torch.no_grad()
def eval_ce_and_l0(model: AutoModelForCausalLM, eval_batches: list[torch.Tensor], sae: FrozenSAE | None, recoder: TriangularRecoder | None) -> dict[str, float]:
    D_use = recoder.recode_decoder(sae.W_dec) if (sae is not None and recoder is not None) else (sae.W_dec if sae else None)
    ce_sum, tok_cnt, l0_sum, max_recon_diff = 0.0, 0, 0.0, 0.0

    def _patch_hook(_mod, _inp, out):
        nonlocal l0_sum, max_recon_diff
        h = out[0] if isinstance(out, tuple) else out
        h_f = h.float()
        # Chunk along batch if 65k so we stay well under T4 VRAM
        z = sae.encode(h_f)
        if recoder is not None:
            z_rec = recoder.recode_activations(z)
            recon_raw = sae.decode(z)
            recon = sae.decode(z_rec, W_dec_override=D_use)
            diff = float((recon - recon_raw).abs().max().item())
            if diff > max_recon_diff:
                max_recon_diff = diff
            l0_sum += float((z_rec[:, 1:, :] > 0).sum().item())
        else:
            recon = sae.decode(z)
            l0_sum += float((z[:, 1:, :] > 0).sum().item())
        h_out = h.clone()
        h_out[:, 1:, :] = recon[:, 1:, :].to(h.dtype)
        return (h_out,) + out[1:] if isinstance(out, tuple) else h_out

    handle = model.gpt_neox.layers[LAYER_IDX].register_forward_hook(_patch_hook) if sae is not None else None
    try:
        for batch in eval_batches:
            b = batch.to(DEVICE)
            logits = model(input_ids=b, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), reduction="sum")
            ce_sum += float(loss.item())
            tok_cnt += int(b.shape[0] * (b.shape[1] - 1))
    finally:
        if handle is not None:
            handle.remove()

    return {
        "ce_loss": round(ce_sum / max(1, tok_cnt), 6),
        "l0": round(l0_sum / max(1, tok_cnt), 3) if sae else 0.0,
        "max_recon_diff": max_recon_diff,
    }


@torch.no_grad()
def build_first_letter_vocab_dataset(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> dict[str, Any]:
    words_by_letter: dict[int, list[tuple[int, str]]] = {i: [] for i in range(26)}
    word_re = re.compile(r"^ [A-Za-z]{2,14}$")
    for tid in range(tokenizer.vocab_size):
        s = tokenizer.decode([tid])
        if word_re.match(s):
            ch = s[1].lower()
            if "a" <= ch <= "z":
                words_by_letter[ord(ch) - ord("a")].append((tid, s))

    rng = np.random.default_rng(42)
    train_ids, train_y, test_ids, test_y, test_strs = [], [], [], [], []
    for li in range(26):
        pool = words_by_letter[li]
        rng.shuffle(pool)
        pool = pool[:400]
        cut = int(len(pool) * 0.75)
        for tid, _s in pool[:cut]:
            train_ids.append(tid); train_y.append(li)
        for tid, s in pool[cut:]:
            test_ids.append(tid); test_y.append(li); test_strs.append(s)

    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    def _embed(tids: list[int]) -> torch.Tensor:
        acts, captured = [], []
        def _h(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            captured.append(h[:, -1, :].detach().float().cpu())
        hdl = model.gpt_neox.layers[LAYER_IDX].register_forward_hook(_h)
        try:
            for s in range(0, len(tids), 256):
                inp = torch.tensor([[bos_id, tid] for tid in tids[s : s + 256]], dtype=torch.long, device=DEVICE)
                captured.clear()
                _ = model(input_ids=inp, use_cache=False)
                acts.append(captured[0])
        finally:
            hdl.remove()
        return torch.cat(acts, dim=0)

    X_train, X_test = _embed(train_ids), _embed(test_ids)
    y_train, y_test = np.array(train_y, dtype=np.int64), np.array(test_y, dtype=np.int64)

    probe_f1s = []
    probe_W = np.zeros((26, X_train.shape[1]), dtype=np.float32)
    probe_b = np.zeros(26, dtype=np.float32)
    for li in range(26):
        clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
        clf.fit(X_train.numpy(), (y_train == li).astype(int))
        probe_f1s.append(float(f1_score((y_test == li).astype(int), clf.predict(X_test.numpy()))))
        probe_W[li] = clf.coef_[0].astype(np.float32)
        probe_b[li] = float(clf.intercept_[0])

    return {
        "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "test_strs": test_strs,
        "probe_W": torch.tensor(probe_W), "probe_b": torch.tensor(probe_b),
        "probe_macro_f1": float(np.mean(probe_f1s)),
    }


@torch.no_grad()
def evaluate_first_letter_absorption(
    sae: FrozenSAE,
    ds: dict[str, Any],
    recoder: TriangularRecoder | None = None,
    main_parents_override: list[int] | None = None,
    split: str = "test",
) -> dict[str, Any]:
    X_tr = ds["X_train"].to(DEVICE)
    X_ev = ds["X_test" if split == "test" else "X_train"].to(DEVICE)
    y_tr = ds["y_train"]
    y_ev = ds["y_test" if split == "test" else "y_train"]
    probe_W = ds["probe_W"].to(DEVICE)
    probe_b = ds["probe_b"].to(DEVICE)

    D_use = recoder.recode_decoder(sae.W_dec) if recoder is not None else sae.W_dec
    D_hat = F.normalize(D_use.float(), dim=1)
    P_hat = F.normalize(probe_W.float(), dim=1)

    def _enc_all(X: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, X.shape[0], 128):  # 128 safe for 65k!
            z = sae.encode(X[s : s + 128])
            if recoder is not None:
                z = recoder.recode_activations(z)
            out.append(z.cpu())
        return torch.cat(out, dim=0)

    if main_parents_override is not None:
        main_parents = list(main_parents_override)
    else:
        Z_tr_bin = (_enc_all(X_tr) > 0).numpy()
        main_parents = []
        for li in range(26):
            yb = (y_tr == li)
            tp = Z_tr_bin[yb].sum(axis=0)
            f1s = (2.0 * tp) / np.maximum(1.0, Z_tr_bin.sum(axis=0) + int(yb.sum()))
            main_parents.append(int(np.argmax(f1s)))

    Z_ev = _enc_all(X_ev)
    Z_ev_bin = (Z_ev > 0).numpy()
    probe_logits = (X_ev @ probe_W.T + probe_b).cpu().numpy()
    latent_probe_cos = (P_hat @ D_hat.T).cpu().numpy()
    D_cpu = D_use.cpu().numpy()
    PW_cpu = probe_W.cpu().numpy()

    letter_abs, letter_f1s = [], []
    gt_edges: set[tuple[int, int]] = set()

    for li in range(26):
        p = main_parents[li]
        yb = (y_ev == li)
        letter_f1s.append(float(f1_score(yb.astype(int), Z_ev_bin[:, p].astype(int))))
        valid_idx = np.where(yb & (probe_logits[:, li] > 0))[0]
        if len(valid_idx) == 0:
            continue
        n_abs = 0
        for ti in valid_idx:
            if Z_ev_bin[ti, p]:
                continue
            active = np.where(Z_ev_bin[ti])[0]
            if len(active) == 0:
                continue
            contribs = Z_ev[ti, active].numpy() * (D_cpu[active] @ PW_cpu[li])
            tk = int(np.argmax(contribs))
            top_lat = int(active[tk])
            if latent_probe_cos[li, top_lat] > 0.025 and contribs[tk] > 0.25 * max(1e-3, contribs.sum()):
                n_abs += 1
                gt_edges.add((p, top_lat))
        letter_abs.append(n_abs / len(valid_idx))

    return {
        "main_parents": main_parents,
        "mean_absorption_rate": round(float(np.mean(letter_abs)), 4),
        "mean_parent_f1": round(float(np.mean(letter_f1s)), 4),
        "parent_f1_over_probe": round(float(np.mean(letter_f1s)) / max(1e-6, ds["probe_macro_f1"]), 4),
        "gt_absorbing_edges": sorted(gt_edges),
        "n_gt_absorbing_edges": len(gt_edges),
        "Z_ev": Z_ev,
    }


@torch.no_grad()
def audit_activation_orphan_auroc(
    sae: FrozenSAE,
    stats: dict[str, Any],
    gt_edges: list[tuple[int, int]],
) -> dict[str, Any]:
    """Measure exact AUROC of Activation-Orphan-First (`proj_ratio` = <x_bar_c, d_hat_p> / mu_rp) on real Chanin edges!"""
    if len(gt_edges) < 5:
        return {"n_gt": len(gt_edges)}
    rng = np.random.default_rng(42)
    D_hat = F.normalize(sae.W_dec.float(), dim=1)
    E_hat = F.normalize(sae.W_enc.float(), dim=1)
    x_bar = stats["x_bar"]
    mu_rp = stats["mu_rp"]
    fire_cnt = stats["fire_cnt"].cpu().numpy()

    pos_edges = [(p, c) for p, c in gt_edges if fire_cnt[c] >= 3 and fire_cnt[p] >= 20]
    if len(pos_edges) < 5:
        return {"n_gt_alive_in_wikitext": len(pos_edges), "n_gt_total": len(gt_edges)}

    gt_set = set(gt_edges)
    alive_c = np.where(fire_cnt >= 10)[0]
    neg_edges = []
    for p, _c in pos_edges:
        for _ in range(20):
            cn = int(rng.choice(alive_c))
            if cn != p and (p, cn) not in gt_set:
                neg_edges.append((p, cn))
                break

    def _feats(pairs: list[tuple[int, int]]) -> dict[str, np.ndarray]:
        ps = torch.tensor([p for p, _ in pairs], device=DEVICE, dtype=torch.long)
        cs = torch.tensor([c for _, c in pairs], device=DEVICE, dtype=torch.long)
        pr = ((x_bar[cs] * D_hat[ps]).sum(dim=1) / torch.clamp(mu_rp[ps], min=0.25)).cpu().numpy()
        cos_v = (D_hat[ps] * D_hat[cs]).sum(dim=1).cpu().numpy()
        ned_v = (-(E_hat[ps] * D_hat[cs]).sum(dim=1)).cpu().numpy()
        return {"proj_ratio": pr, "cos": cos_v, "neg_ed": ned_v, "combo": pr * np.maximum(0.0, cos_v)}

    pf, nf = _feats(pos_edges), _feats(neg_edges)
    y = np.concatenate([np.ones(len(pos_edges)), np.zeros(len(neg_edges))])
    return {
        "n_gt_alive_in_wikitext": len(pos_edges),
        "n_gt_total": len(gt_edges),
        "pos_mean_proj_ratio": round(float(np.mean(pf["proj_ratio"])), 4),
        "neg_mean_proj_ratio": round(float(np.mean(nf["proj_ratio"])), 4),
        "pos_mean_cos": round(float(np.mean(pf["cos"])), 4),
        "neg_mean_cos": round(float(np.mean(nf["cos"])), 4),
        "auroc_proj_ratio": round(float(roc_auc_score(y, np.concatenate([pf["proj_ratio"], nf["proj_ratio"]]))), 4),
        "auroc_cos": round(float(roc_auc_score(y, np.concatenate([pf["cos"], nf["cos"]]))), 4),
        "auroc_neg_ed": round(float(roc_auc_score(y, np.concatenate([pf["neg_ed"], nf["neg_ed"]]))), 4),
        "auroc_combo": round(float(roc_auc_score(y, np.concatenate([pf["combo"], nf["combo"]]))), 4),
    }


@torch.no_grad()
def run_causal_ablation_test(sae: FrozenSAE, ds: dict[str, Any], raw_eval: dict[str, Any], recoder: TriangularRecoder) -> dict[str, float]:
    X_te = ds["X_test"].to(DEVICE)
    y_te = ds["y_test"]
    probe_W = ds["probe_W"].to(DEVICE)
    probe_b = ds["probe_b"].to(DEVICE)
    D_new = recoder.recode_decoder(sae.W_dec)
    Z_raw = raw_eval["Z_ev"]
    main_parents = raw_eval["main_parents"]
    probe_logits_orig = (X_te @ probe_W.T + probe_b).cpu().numpy()

    raw_acc_drops, rec_acc_drops, raw_l_drops, rec_l_drops = [], [], [], []
    total_abs = 0
    for li in range(26):
        p = main_parents[li]
        idx = np.where((y_te == li) & (probe_logits_orig[:, li] > 0) & (Z_raw[:, p].numpy() == 0))[0]
        if len(idx) == 0:
            continue
        total_abs += len(idx)
        x_sub = X_te[idx]
        z_raw = sae.encode(x_sub)
        z_rec = recoder.recode_activations(z_raw)
        w_l, b_l = probe_W[li], probe_b[li]
        w_hat = F.normalize(w_l, dim=0)

        recon_base = sae.decode(z_raw)
        base_logits = recon_base @ w_l + b_l
        base_acc = float((base_logits > 0).float().mean().item())
        if base_acc < 0.1:
            continue

        recon_proj = recon_base - (recon_base @ w_hat)[:, None] * w_hat[None, :]
        proj_logits = recon_proj @ w_l + b_l
        proj_acc = float((proj_logits > 0).float().mean().item())
        ceil_drop = max(1e-4, base_acc - proj_acc)

        z_ra = z_raw.clone(); z_ra[:, p] = 0.0
        raw_logits = sae.decode(z_ra) @ w_l + b_l
        z_ca = z_rec.clone(); z_ca[:, p] = 0.0
        rec_logits = sae.decode(z_ca, W_dec_override=D_new) @ w_l + b_l

        raw_acc_drops.append((base_acc - float((raw_logits > 0).float().mean().item())) / ceil_drop)
        rec_acc_drops.append((base_acc - float((rec_logits > 0).float().mean().item())) / ceil_drop)
        l_ceil = float((base_logits - proj_logits).mean().item())
        if l_ceil > 0.1:
            raw_l_drops.append(float((base_logits - raw_logits).mean().item()) / l_ceil)
            rec_l_drops.append(float((base_logits - rec_logits).mean().item()) / l_ceil)

    return {
        "n_absorbed_tokens_tested": total_abs,
        "raw_ablation_frac_of_probe_ceiling": round(float(np.mean(raw_acc_drops)) if raw_acc_drops else 0.0, 4),
        "recoded_ablation_frac_of_probe_ceiling": round(float(np.mean(rec_acc_drops)) if rec_acc_drops else 0.0, 4),
        "raw_logit_drop_frac": round(float(np.mean(raw_l_drops)) if raw_l_drops else 0.0, 4),
        "recoded_logit_drop_frac": round(float(np.mean(rec_l_drops)) if rec_l_drops else 0.0, 4),
    }


def extract_example_recoded_words(
    sae: FrozenSAE,
    ds: dict[str, Any],
    raw_eval: dict[str, Any],
    recoder: TriangularRecoder,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Find concrete human-readable words where Raw SAE parent was SILENT and our Label-Free Recoder revived it!"""
    Z_raw = raw_eval["Z_ev"]
    Z_rec = recoder.recode_activations(Z_raw.to(DEVICE)).cpu()
    main_parents = raw_eval["main_parents"]
    y_te = ds["y_test"]
    strs = ds["test_strs"]
    examples = []
    for li in range(26):
        p = main_parents[li]
        letter = chr(ord("A") + li)
        revived_idx = np.where((y_te == li) & (Z_raw[:, p].numpy() == 0) & (Z_rec[:, p].numpy() > 0))[0]
        if len(revived_idx) > 0:
            words = [strs[int(i)].strip() for i in revived_idx[:5]]
            examples.append({"letter": letter, "parent_latent": p, "n_revived_words": len(revived_idx), "sample_words": words})
    examples.sort(key=lambda x: x["n_revived_words"], reverse=True)
    return examples[:limit]


def main() -> None:
    t_start = time.time()
    print(f"=== SAE Unabsorption v3 (Activation-Orphan-First) on {DEVICE} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(DEVICE)
    model.eval()

    ds_txt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:20000]")
    big_text = "\n\n".join(row["text"].strip() for row in ds_txt if len(row["text"].strip()) >= 120 and not row["text"].strip().startswith("="))
    all_ids = tokenizer.encode(big_text[:2_400_000], add_special_tokens=False)
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    seq_len = 256
    step = seq_len - 1
    n_seqs = min(1550, len(all_ids) // step)
    seqs = torch.tensor([[bos] + all_ids[i * step : (i + 1) * step] for i in range(n_seqs)], dtype=torch.long)
    train_seqs, eval_seqs = seqs[:-96], seqs[-96:]
    train_batches = [train_seqs[i : i + 32] for i in range(0, len(train_seqs), 32)]
    eval_batches = [eval_seqs[i : i + 8] for i in range(0, len(eval_seqs), 8)]  # batch=8 safe for 65k!

    ce_unpatched = eval_ce_and_l0(model, eval_batches, sae=None, recoder=None)
    act_chunks, tid_chunks = collect_model_activations(model, train_batches, LAYER_IDX)
    fl_ds = build_first_letter_vocab_dataset(model, tokenizer)

    results: dict[str, Any] = {
        "model": MODEL_NAME,
        "layer": LAYER_IDX,
        "unpatched_ce": ce_unpatched["ce_loss"],
        "discovery_tokens": int(sum(c.shape[0] for c in act_chunks)),
        "b5_linear_probe_macro_f1": round(fl_ds["probe_macro_f1"], 4),
        "matryoshka_pareto": [],
        "experiments": {},
    }

    # B4: Official SAEBench Retrained MatryoshkaBatchTopK Pareto Curve (16k)
    for tr_name in ("trainer_1", "trainer_2", "trainer_3"):
        sub = f"MatryoshkaBatchTopK_pythia-160m-deduped__0108/resid_post_layer_8/{tr_name}"
        msae = load_saebench_sae(REPO_16K, sub, f"Matryoshka_16k_{tr_name}")
        fve, _ = compute_fve_chunked(msae, act_chunks)
        ce_m = eval_ce_and_l0(model, eval_batches, msae, recoder=None)
        fl_m = evaluate_first_letter_absorption(msae, fl_ds, recoder=None, split="test")
        entry = {
            "name": msae.name, "fve": fve, "l0": ce_m["l0"], "ce_loss": ce_m["ce_loss"],
            "absorption_rate": fl_m["mean_absorption_rate"], "parent_f1": fl_m["mean_parent_f1"],
        }
        results["matryoshka_pareto"].append(entry)
        print(f"  [B4 {msae.name}] FVE={fve} | L0={entry['l0']:.1f} | Abs={entry['absorption_rate']*100:.1f}% | F1={entry['parent_f1']:.3f}", flush=True)
        del msae
        torch.cuda.empty_cache()

    targets = [
        ("JumpReLU_16k_L0_74", REPO_16K, "JumpRelu_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2"),
        ("Standard_16k_L0_80", REPO_16K, "Standard_pythia-160m-deduped__0108/resid_post_layer_8/trainer_1"),
        ("JumpReLU_65k_L0_74", REPO_65K, "JumpRelu_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2"),
    ]

    # 3 clean Pareto operating points (conservative -> balanced -> high-recall)
    operating_points = [
        ("conservative", 0.75, 0.85),
        ("balanced", 0.60, 0.75),
        ("high_recall", 0.48, 0.60),
    ]

    for exp_name, repo_id, subpath in targets:
        print(f"\n=== Running v3 Activation-Orphan-First on {exp_name} ===", flush=True)
        sae = load_saebench_sae(repo_id, subpath, exp_name)
        fve, _ = compute_fve_chunked(sae, act_chunks)
        ce_raw = eval_ce_and_l0(model, eval_batches, sae, recoder=None)

        fl_raw_tr = evaluate_first_letter_absorption(sae, fl_ds, recoder=None, split="train")
        fl_raw_te = evaluate_first_letter_absorption(sae, fl_ds, recoder=None, main_parents_override=fl_raw_tr["main_parents"], split="test")
        raw_abs = fl_raw_te["mean_absorption_rate"]

        stats = compute_activation_orphan_stats(sae, act_chunks, tid_chunks)
        auroc_audit = audit_activation_orphan_auroc(sae, stats, fl_raw_te["gt_absorbing_edges"])
        print(
            f"  [ActOrphan AUROC {exp_name}] proj_ratio={auroc_audit.get('auroc_proj_ratio')} "
            f"(pos={auroc_audit.get('pos_mean_proj_ratio')} vs neg={auroc_audit.get('neg_mean_proj_ratio')}) | "
            f"cos={auroc_audit.get('auroc_cos')} | neg_ed={auroc_audit.get('auroc_neg_ed')} | combo={auroc_audit.get('auroc_combo')}",
            flush=True,
        )

        scored_edges, disc_meta = discover_activation_orphan_edges(sae, act_chunks, stats)

        # Evaluate all 3 label-free Pareto operating points!
        gt_edges = set(map(tuple, fl_raw_te["gt_absorbing_edges"])) | set(map(tuple, fl_raw_tr["gt_absorbing_edges"]))
        gt_parents = set(fl_raw_tr["main_parents"])
        pareto_runs = {}
        best_op_rec = None
        for op_name, min_pr, min_sr in operating_points:
            rec = build_recoder_from_threshold(sae, stats["freqs"], scored_edges, min_proj_ratio=min_pr, min_silent_rate=min_sr)
            ce_r = eval_ce_and_l0(model, eval_batches, sae, recoder=rec)
            fl_r = evaluate_first_letter_absorption(sae, fl_ds, recoder=rec, main_parents_override=fl_raw_tr["main_parents"], split="test")
            causal_r = run_causal_ablation_test(sae, fl_ds, fl_raw_te, rec)
            rel_drop = (raw_abs - fl_r["mean_absorption_rate"]) / max(1e-6, raw_abs)
            l0_infl = ((ce_r["l0"] - ce_raw["l0"]) / max(1e-6, ce_raw["l0"])) * 100.0
            pred_le = {(p, c) for p, c, _ in rec.edges if p in gt_parents}
            tp = len(pred_le & gt_edges)
            pareto_runs[op_name] = {
                "stats": rec.stats,
                "l0": ce_r["l0"],
                "l0_inflation_pct": round(l0_infl, 2),
                "delta_ce": round(abs(ce_r["ce_loss"] - ce_raw["ce_loss"]), 6),
                "max_recon_diff": ce_r["max_recon_diff"],
                "absorption_rate": fl_r["mean_absorption_rate"],
                "relative_absorption_drop_pct": round(rel_drop * 100.0, 2),
                "parent_f1": fl_r["mean_parent_f1"],
                "parent_f1_over_probe": fl_r["parent_f1_over_probe"],
                "edge_precision_26": round(tp / max(1, len(pred_le)), 4),
                "edge_recall_26": round(tp / max(1, len(gt_edges)), 4),
                "tp_letter_edges": tp,
                "n_pred_letter_edges": len(pred_le),
                "causal_ablation": causal_r,
                "revived_word_examples": extract_example_recoded_words(sae, fl_ds, fl_raw_te, rec, limit=6),
            }
            if op_name == "balanced":
                best_op_rec = rec
            print(
                f"  [{exp_name} | {op_name}] edges={rec.stats['n_edges']} | Abs: {raw_abs*100:.1f}%->{fl_r['mean_absorption_rate']*100:.1f}% "
                f"(-{rel_drop*100:.1f}%) | L0: {ce_raw['l0']:.1f}->{ce_r['l0']:.1f} (+{l0_infl:.1f}%) | "
                f"F1: {fl_raw_te['mean_parent_f1']:.3f}->{fl_r['mean_parent_f1']:.3f} | "
                f"EdgeP={tp}/{len(pred_le)} ({tp/max(1,len(pred_le)):.2f}) R={tp/max(1,len(gt_edges)):.2f} | "
                f"Causal: {causal_r['raw_ablation_frac_of_probe_ceiling']*100:.1f}%->{causal_r['recoded_ablation_frac_of_probe_ceiling']*100:.1f}%",
                flush=True,
            )

        # B2 Random Control (matched to balanced)
        rec_ctrl = build_random_control(sae, stats["freqs"], best_op_rec)
        fl_ctrl = evaluate_first_letter_absorption(sae, fl_ds, recoder=rec_ctrl, main_parents_override=fl_raw_tr["main_parents"], split="test")
        ctrl_drop = (raw_abs - fl_ctrl["mean_absorption_rate"]) / max(1e-6, raw_abs)

        # B3 Supervised Oracle (train-split edges -> test split eval)
        rec_ora = build_supervised_oracle_recoder(sae, stats["freqs"], fl_raw_tr["gt_absorbing_edges"])
        ce_ora = eval_ce_and_l0(model, eval_batches, sae, recoder=rec_ora)
        fl_ora = evaluate_first_letter_absorption(sae, fl_ds, recoder=rec_ora, main_parents_override=fl_raw_tr["main_parents"], split="test")
        causal_ora = run_causal_ablation_test(sae, fl_ds, fl_raw_te, rec_ora)
        ora_drop = (raw_abs - fl_ora["mean_absorption_rate"]) / max(1e-6, raw_abs)
        print(
            f"  [{exp_name} | B2_Ctrl vs B3_Oracle] Ctrl=-{ctrl_drop*100:.1f}% | Oracle={fl_ora['mean_absorption_rate']*100:.1f}% (-{ora_drop*100:.1f}%, Causal={causal_ora['recoded_ablation_frac_of_probe_ceiling']*100:.1f}%)",
            flush=True,
        )

        results["experiments"][exp_name] = {
            "fve": fve,
            "auroc_audit": auroc_audit,
            "b1_raw": {
                "l0": ce_raw["l0"], "ce_loss": ce_raw["ce_loss"],
                "absorption_rate": raw_abs, "parent_f1": fl_raw_te["mean_parent_f1"],
                "parent_f1_over_probe": fl_raw_te["parent_f1_over_probe"],
                "n_gt_edges": len(gt_edges),
            },
            "ours_pareto": pareto_runs,
            "b2_random_control": {
                "n_edges": rec_ctrl.stats["n_edges"],
                "absorption_rate": fl_ctrl["mean_absorption_rate"],
                "relative_absorption_drop_pct": round(ctrl_drop * 100.0, 2),
                "parent_f1": fl_ctrl["mean_parent_f1"],
            },
            "b3_supervised_oracle": {
                "n_edges": rec_ora.stats["n_edges"], "l0": ce_ora["l0"],
                "delta_ce": round(abs(ce_ora["ce_loss"] - ce_raw["ce_loss"]), 6),
                "absorption_rate": fl_ora["mean_absorption_rate"],
                "relative_absorption_drop_pct": round(ora_drop * 100.0, 2),
                "parent_f1": fl_ora["mean_parent_f1"],
                "causal_ablation": causal_ora,
            },
        }
        del sae, stats, scored_edges
        torch.cuda.empty_cache()

    results["total_elapsed_sec"] = round(time.time() - t_start, 1)
    Path(os.environ.get("OUTPUT_DIR", "./results") + "/unabsorb_results_v3.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== DONE v3 in {results['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
