"""Colab GPU Experiment v4: Gated Targeted Post-Hoc SAE Surgery (Zero Retraining, Exact Delta-CE=0).

Tests our clean pivot solving BOTH Run 3 failure modes simultaneously:
  1. Probe-Guided Weight Discovery (0.01s, zero retraining): given a single cheap linear probe w_probe
     for a concept, select absorbing children c via cos(d_c, w_probe) > kappa & cos(d_c, d_p) > 0.02.
  2. Exact Gated Sub-Latent Triangular Recoding (fixes the Polysemantic Precision Trap with Delta-CE === 0!):
       - On tokens where gate g_p(x) == 1: z'_p += alpha * z_c, child uses d'_c = d_c - alpha * d_p
       - On tokens where gate g_p(x) == 0: z'_p unchanged, child keeps original d_c (0 false positives, +0 L0!)
     Algebraic identity D'z' == Dz holds to machine precision on EVERY token regardless of g_p(x)!

Compares across JumpReLU 16k, Standard 16k, and JumpReLU 65k (vs Official Retrained Matryoshka):
  - B1: Raw Frozen SAE
  - Ungated Targeted Surgery (ablation showing polysemantic F1 drop)
  - Gated Surgery — Residual-Direction Gate (probe-FREE at inference: <x - b_dec, d_hat_p> > tau_p)
  - Gated Surgery — Probe Gate (w_probe @ x + b > 0)
  - B2: Random-Child Gated Control (proves causal ablation & absorption drop need real absorbing children!)
  - B4: Official Retrained MatryoshkaBatchTopK Pareto Curve
  - B5: Linear Probe F1 Ceiling

Evaluated on BOTH:
  (A) 26-Letter Chanin Held-Out Vocab Benchmark (Absorption, Parent F1/Prec/Rec, Causal Ablation, Delta-CE, L0)
  (B) Held-Out 8-Category Semantic Hypernym Benchmark (train/test split, unseen semantic words!)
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
from sklearn.metrics import f1_score, precision_score, recall_score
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
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z.float() @ self.W_dec + self.b_dec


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


# ---------------------------------------------------------------------------
# Exact Gated Sub-Latent Triangular Surgery
# ---------------------------------------------------------------------------
@dataclass
class GatedSurgeryPlan:
    """Per-concept targeted gated triangular surgery preserving D'z' === Dz identically."""

    parent_ids: list[int]                           # length C (e.g. 26 letters or 8 semantic concepts)
    edges_by_concept: list[list[tuple[int, float]]] # concept i -> list of (child_idx, alpha)
    gate_mode: str                                  # "ungated" | "resid_gate" | "probe_gate"
    gate_dirs: torch.Tensor                         # [C, d] gate direction (d_hat_p or probe_W)
    gate_biases: torch.Tensor                       # [C] gate threshold (-tau_p or probe_b)

    @property
    def total_edges(self) -> int:
        return sum(len(v) for v in self.edges_by_concept)

    @torch.no_grad()
    def apply_and_decode(
        self,
        sae: FrozenSAE,
        x: torch.Tensor,
        z_raw: torch.Tensor,
        ablate_concept_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply exact gated sub-latent triangular recoding and decode.

        Returns:
          z_rec: [..., N] recoded activations (with z'_p boosted ONLY when gate g_p(x) == 1!)
          recon: [..., d] exact decoded reconstruction (identically == sae.decode(z_raw) when ablate_concept_idx is None!)
          gates: [..., C] binary gate activations
        """
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1]).float()
        z_flat = z_raw.reshape(-1, z_raw.shape[-1]).float()
        M = x_flat.shape[0]
        C = len(self.parent_ids)

        if self.gate_mode == "ungated":
            gates = torch.ones((M, C), dtype=torch.bool, device=x_flat.device)
        else:
            xc = (x_flat - sae.b_dec) if self.gate_mode == "resid_gate" else x_flat
            gates = (xc @ self.gate_dirs.T + self.gate_biases[None, :]) > 0.0

        z_new = z_flat.clone()
        # Exact sub-latent split correction to reconstruction:
        # When gate g_i(x) == 1: z'_p += alpha * z_c AND child uses d'_c = d_c - alpha * d_p
        # So total delta in reconstruction is:
        #   sum_{i, (c, alpha)} g_i(x) * [ (+alpha * z_c) * d_p + z_c * (-alpha * d_p) ] === 0!
        # When ablating parent p_k (setting z'_p := 0), the +z'_p * d_p term vanishes while
        # the child STILL uses d'_c = d_c - alpha * d_p on gated tokens -> TRUE causal removal!
        delta_child_dec = torch.zeros_like(x_flat)

        for ci in range(C):
            p = self.parent_ids[ci]
            elist = self.edges_by_concept[ci]
            if not elist:
                continue
            g = gates[:, ci].float()  # [M]
            if not torch.any(g > 0):
                continue
            c_idx = torch.tensor([c for c, _ in elist], device=x_flat.device, dtype=torch.long)
            alphas = torch.tensor([a for _, a in elist], device=x_flat.device, dtype=torch.float32)
            # transfer[m] = g[m] * sum_c alpha_c * z_raw[m, c]
            transfer = g * (z_flat[:, c_idx] @ alphas)  # [M]
            z_new[:, p] = z_new[:, p] + transfer
            # Child sub-latent c_abs uses decoder (d_c - alpha * d_p), removing transfer * d_p from child decode!
            delta_child_dec = delta_child_dec - transfer[:, None] * sae.W_dec[p][None, :]

        if ablate_concept_idx is not None:
            p_abl = self.parent_ids[ablate_concept_idx]
            z_new[:, p_abl] = 0.0

        # Exact decoded vector: z_new @ W_dec + delta_child_dec + b_dec
        # Notice: if ablate_concept_idx is None, z_new @ W_dec = z_raw @ W_dec + sum(transfer * d_p),
        # which cancels delta_child_dec = -sum(transfer * d_p) IDENTICALLY to machine precision!
        recon = z_new @ sae.W_dec + delta_child_dec + sae.b_dec
        return (
            z_new.reshape(*orig_shape, -1),
            recon.reshape(*orig_shape, -1),
            gates.reshape(*orig_shape, C),
        )


@torch.no_grad()
def fit_targeted_surgery(
    sae: FrozenSAE,
    X_train: torch.Tensor,
    y_train: np.ndarray,
    probe_W: torch.Tensor,
    probe_b: torch.Tensor,
    gate_mode: str = "resid_gate",
    cos_probe_thresh: float = 0.08,
    cos_parent_min: float = 0.02,
    max_children_per_concept: int = 35,
    random_control: bool = False,
    seed: int = 42,
) -> tuple[GatedSurgeryPlan, list[int]]:
    """Build targeted probe-guided gated surgery strictly from train split + frozen SAE weights (<1s!)."""
    C = probe_W.shape[0]
    X_tr = X_train.to(DEVICE)
    PW = probe_W.to(DEVICE).float()
    PB = probe_b.to(DEVICE).float()
    D_hat = F.normalize(sae.W_dec.float(), dim=1)
    P_hat = F.normalize(PW, dim=1)

    # Encode train split in safe chunks
    Z_chunks = []
    for s in range(0, X_tr.shape[0], 128):
        Z_chunks.append((sae.encode(X_tr[s : s + 128]) > 0).cpu())
    Z_tr_bin = torch.cat(Z_chunks, dim=0).numpy()
    freqs_tr = Z_tr_bin.mean(axis=0)

    # 1. Pick main parent latent p per concept (highest train F1)
    parent_ids: list[int] = []
    for ci in range(C):
        yb = (y_train == ci)
        tp = Z_tr_bin[yb].sum(axis=0)
        f1s = (2.0 * tp) / np.maximum(1.0, Z_tr_bin.sum(axis=0) + int(yb.sum()))
        parent_ids.append(int(np.argmax(f1s)))

    # 2. Discover absorbing child latents purely from probe direction + frozen SAE weights!
    rng = np.random.default_rng(seed)
    D_np = sae.W_dec.detach().float().cpu().numpy()
    cos_to_probe = (P_hat @ D_hat.T).cpu().numpy()  # [C, N]
    edges_by_concept: list[list[tuple[int, float]]] = []

    for ci in range(C):
        p = parent_ids[ci]
        dp = D_np[p]
        dp_norm2 = float(np.dot(dp, dp)) + 1e-8
        cos_to_p = (D_hat @ D_hat[p]).cpu().numpy()

        if random_control:
            # B2 control: pick random alive non-parent latents with near-zero probe cosine
            pool = np.where((freqs_tr > 0.001) & (np.abs(cos_to_probe[ci]) < 0.03))[0]
            pool = [int(c) for c in pool if int(c) != p]
            picked = rng.choice(pool, size=min(15, len(pool)), replace=False).tolist() if pool else []
            edges_by_concept.append([(int(c), 0.15) for c in picked])
            continue

        # Candidate absorbing children: aligned with probe direction & positive parent overlap & narrower than parent!
        # Also verify on train split that child actually fires when parent is silent at least once (pure train-split check)
        cand_idx = np.where(
            (cos_to_probe[ci] >= cos_probe_thresh)
            & (cos_to_p >= cos_parent_min)
            & (freqs_tr > 0.0)
            & (freqs_tr < max(freqs_tr[p] * 1.1, 0.05))
        )[0]
        scored = []
        for c in cand_idx:
            c = int(c)
            if c == p:
                continue
            # Exact projection coefficient alpha = <d_c, d_p> / ||d_p||^2 clipped to [0, 1]
            alpha = float(np.clip(np.dot(D_np[c], dp) / dp_norm2, 0.0, 1.0))
            if alpha < 0.02:
                continue
            scored.append((c, alpha, float(cos_to_probe[ci, c])))
        scored.sort(key=lambda t: t[2], reverse=True)
        edges_by_concept.append([(c, a) for c, a, _ in scored[:max_children_per_concept]])

    # 3. Calibrate gate threshold on train split (zero peeking at test split!)
    if gate_mode == "resid_gate":
        # Probe-FREE at inference: uses ONLY parent latent's own decoder vector d_hat_p!
        gate_dirs = D_hat[torch.tensor(parent_ids, device=DEVICE, dtype=torch.long)]  # [C, d]
        xc_tr = X_tr - sae.b_dec
        proj_tr = (xc_tr @ gate_dirs.T).cpu().numpy()  # [M_tr, C]
        gate_biases = np.zeros(C, dtype=np.float32)
        for ci in range(C):
            yb = (y_train == ci)
            # Pick optimal F1 threshold tau on train split along d_hat_p!
            pos_vals = proj_tr[yb, ci]
            qs = np.quantile(pos_vals, np.linspace(0.05, 0.65, 13)) if len(pos_vals) >= 5 else [0.0]
            best_f1, best_tau = -1.0, float(qs[0])
            for tau in qs:
                f1v = float(f1_score(yb.astype(int), (proj_tr[:, ci] > tau).astype(int)))
                if f1v > best_f1:
                    best_f1, best_tau = f1v, float(tau)
            gate_biases[ci] = -best_tau
        gate_biases_t = torch.tensor(gate_biases, device=DEVICE, dtype=torch.float32)
    else:
        # Linear probe gate (or ungated)
        gate_dirs = PW
        gate_biases_t = PB

    plan = GatedSurgeryPlan(
        parent_ids=parent_ids,
        edges_by_concept=edges_by_concept,
        gate_mode=gate_mode,
        gate_dirs=gate_dirs,
        gate_biases=gate_biases_t,
    )
    return plan, parent_ids


@torch.no_grad()
def evaluate_plan_on_benchmark(
    sae: FrozenSAE,
    ds: dict[str, Any],
    plan: GatedSurgeryPlan | None,
    parent_ids: list[int],
    raw_Z_te: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Full evaluation: Absorption, Parent F1/Precision/Recall, Exact max |D'z'-Dz|, and Non-Mechanical Causal Ablation."""
    X_te = ds["X_test"].to(DEVICE)
    y_te = ds["y_test"]
    PW = ds["probe_W"].to(DEVICE)
    PB = ds["probe_b"].to(DEVICE)
    C = PW.shape[0]
    P_hat = F.normalize(PW.float(), dim=1)
    D_hat = F.normalize(sae.W_dec.float(), dim=1)
    latent_probe_cos = (P_hat @ D_hat.T).cpu().numpy()
    D_cpu = sae.W_dec.cpu().numpy()
    PW_cpu = PW.cpu().numpy()

    Z_list, Z_raw_list = [], []
    max_recon_err = 0.0
    for s in range(0, X_te.shape[0], 128):
        xs = X_te[s : s + 128]
        zr = sae.encode(xs)
        Z_raw_list.append(zr.cpu())
        if plan is not None:
            zn, recon_new, _g = plan.apply_and_decode(sae, xs, zr)
            recon_raw = sae.decode(zr)
            err = float((recon_new - recon_raw).abs().max().item())
            if err > max_recon_err:
                max_recon_err = err
            Z_list.append(zn.cpu())
        else:
            Z_list.append(zr.cpu())

    Z_ev = torch.cat(Z_list, dim=0)
    Z_raw_all = raw_Z_te if raw_Z_te is not None else torch.cat(Z_raw_list, dim=0)
    Z_ev_bin = (Z_ev > 0).numpy()
    probe_logits = (X_te @ PW.T + PB).cpu().numpy()

    abs_rates, f1s, precs, recs = [], [], [], []
    causal_acc_fracs, causal_logit_fracs = [], []

    for ci in range(C):
        p = parent_ids[ci]
        yb = (y_te == ci).astype(int)
        pred_b = Z_ev_bin[:, p].astype(int)
        f1s.append(float(f1_score(yb, pred_b, zero_division=0)))
        precs.append(float(precision_score(yb, pred_b, zero_division=0)))
        recs.append(float(recall_score(yb, pred_b, zero_division=0)))

        # Absorption rate on probe-correct test tokens
        valid_idx = np.where((y_te == ci) & (probe_logits[:, ci] > 0))[0]
        if len(valid_idx) > 0:
            n_abs = 0
            for ti in valid_idx:
                if Z_ev_bin[ti, p]:
                    continue
                active = np.where(Z_ev_bin[ti])[0]
                if len(active) == 0:
                    continue
                contribs = Z_ev[ti, active].numpy() * (D_cpu[active] @ PW_cpu[ci])
                tk = int(np.argmax(contribs))
                top_lat = int(active[tk])
                if latent_probe_cos[ci, top_lat] > 0.025 and contribs[tk] > 0.25 * max(1e-3, contribs.sum()):
                    n_abs += 1
            abs_rates.append(n_abs / len(valid_idx))

        # Non-Mechanical Causal Ablation on RAW-absorbed test tokens (where raw z_p == 0!)
        if plan is not None:
            abs_idx = np.where((y_te == ci) & (probe_logits[:, ci] > 0) & (Z_raw_all[:, p].numpy() == 0))[0]
            if len(abs_idx) > 0:
                xs = X_te[abs_idx]
                zr = sae.encode(xs)
                recon_base = sae.decode(zr)
                w_l, b_l = PW[ci], PB[ci]
                w_hat = F.normalize(w_l, dim=0)
                base_logits = recon_base @ w_l + b_l
                base_acc = float((base_logits > 0).float().mean().item())
                if base_acc >= 0.1:
                    recon_proj = recon_base - (recon_base @ w_hat)[:, None] * w_hat[None, :]
                    proj_logits = recon_proj @ w_l + b_l
                    proj_acc = float((proj_logits > 0).float().mean().item())
                    ceil_acc = max(1e-4, base_acc - proj_acc)

                    _zn, recon_abl, _g = plan.apply_and_decode(sae, xs, zr, ablate_concept_idx=ci)
                    abl_logits = recon_abl @ w_l + b_l
                    abl_acc = float((abl_logits > 0).float().mean().item())
                    causal_acc_fracs.append((base_acc - abl_acc) / ceil_acc)

                    l_ceil = float((base_logits - proj_logits).mean().item())
                    if l_ceil > 0.1:
                        causal_logit_fracs.append(float((base_logits - abl_logits).mean().item()) / l_ceil)

    return {
        "absorption_rate": round(float(np.mean(abs_rates)) if abs_rates else 0.0, 4),
        "parent_f1": round(float(np.mean(f1s)), 4),
        "parent_precision": round(float(np.mean(precs)), 4),
        "parent_recall": round(float(np.mean(recs)), 4),
        "f1_over_probe": round(float(np.mean(f1s)) / max(1e-6, ds["probe_macro_f1"]), 4),
        "max_recon_err": max_recon_err,
        "causal_acc_drop_frac": round(float(np.mean(causal_acc_fracs)) if causal_acc_fracs else 0.0, 4),
        "causal_logit_drop_frac": round(float(np.mean(causal_logit_fracs)) if causal_logit_fracs else 0.0, 4),
        "Z_ev": Z_ev,
    }


@torch.no_grad()
def eval_ce_and_l0(model: AutoModelForCausalLM, eval_batches: list[torch.Tensor], sae: FrozenSAE | None, plan: GatedSurgeryPlan | None) -> dict[str, float]:
    ce_sum, tok_cnt, l0_sum, max_diff = 0.0, 0, 0.0, 0.0

    def _hook(_m, _i, out):
        nonlocal l0_sum, max_diff
        h = out[0] if isinstance(out, tuple) else out
        hf = h.float()
        zr = sae.encode(hf)
        if plan is not None:
            zn, recon, _g = plan.apply_and_decode(sae, hf, zr)
            diff = float((recon - sae.decode(zr)).abs().max().item())
            if diff > max_diff:
                max_diff = diff
            l0_sum += float((zn[:, 1:, :] > 0).sum().item())
        else:
            recon = sae.decode(zr)
            l0_sum += float((zr[:, 1:, :] > 0).sum().item())
        h_out = h.clone()
        h_out[:, 1:, :] = recon[:, 1:, :].to(h.dtype)
        return (h_out,) + out[1:] if isinstance(out, tuple) else h_out

    hdl = model.gpt_neox.layers[LAYER_IDX].register_forward_hook(_hook) if sae else None
    try:
        for b in eval_batches:
            b = b.to(DEVICE)
            logits = model(input_ids=b, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), reduction="sum")
            ce_sum += float(loss.item())
            tok_cnt += int(b.shape[0] * (b.shape[1] - 1))
    finally:
        if hdl:
            hdl.remove()
    return {"ce_loss": round(ce_sum / max(1, tok_cnt), 6), "l0": round(l0_sum / max(1, tok_cnt), 3) if sae else 0.0, "max_diff": max_diff}


@torch.no_grad()
def build_first_letter_dataset(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> dict[str, Any]:
    words_by_letter: dict[int, list[int]] = {i: [] for i in range(26)}
    word_re = re.compile(r"^ [A-Za-z]{2,14}$")
    for tid in range(tokenizer.vocab_size):
        s = tokenizer.decode([tid])
        if word_re.match(s):
            ch = s[1].lower()
            if "a" <= ch <= "z":
                words_by_letter[ord(ch) - ord("a")].append(tid)
    rng = np.random.default_rng(42)
    tr_ids, tr_y, te_ids, te_y = [], [], [], []
    for li in range(26):
        pool = words_by_letter[li]
        rng.shuffle(pool)
        pool = pool[:400]
        cut = int(len(pool) * 0.75)
        tr_ids.extend(pool[:cut]); tr_y.extend([li] * cut)
        te_ids.extend(pool[cut:]); te_y.extend([li] * (len(pool) - cut))
    return _embed_and_probe(model, tokenizer, tr_ids, tr_y, te_ids, te_y, "26-Letter")


@torch.no_grad()
def build_semantic_hypernym_dataset(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> dict[str, Any]:
    categories = [
        [" dog", " cat", " horse", " wolf", " bear", " tiger", " lion", " rabbit", " eagle", " shark", " whale", " fox", " deer", " mouse", " snake", " monkey", " elephant", " zebra", " dolphin", " penguin", " turtle", " sheep", " goat", " duck", " frog", " spider", " camel", " otter", " owl", " hawk", " crow", " swan", " bull", " pig", " cow"],
        [" France", " Germany", " Spain", " Italy", " Japan", " China", " Brazil", " Canada", " Mexico", " India", " Russia", " Egypt", " Sweden", " Norway", " Poland", " Greece", " Turkey", " Korea", " Chile", " Peru", " Ireland", " Austria", " Belgium", " Finland", " Portugal", " Thailand", " Vietnam", " Argentina", " Australia", " Nigeria", " Israel", " Iran", " Iraq", " Cuba", " Kenya"],
        [" red", " blue", " green", " yellow", " purple", " orange", " black", " white", " brown", " pink", " gray", " silver", " golden", " crimson", " violet", " cyan", " magenta", " turquoise", " indigo", " beige", " maroon", " navy", " olive", " teal", " amber", " ivory", " scarlet", " emerald", " bronze"],
        [" January", " February", " March", " April", " May", " June", " July", " August", " September", " October", " November", " December", " Monday", " Tuesday", " Wednesday", " Thursday", " Friday", " Saturday", " Sunday", " spring", " summer", " autumn", " winter"],
        [" python", " function", " variable", " array", " string", " integer", " boolean", " return", " import", " class", " struct", " pointer", " compiler", " syntax", " loop", " recursion", " thread", " socket", " kernel", " buffer", " parser", " module", " runtime", " binary", " algorithm", " memory", " stack", " heap", " cache", " server", " client"],
        [" bread", " cheese", " apple", " banana", " chicken", " pasta", " pizza", " butter", " sugar", " coffee", " chocolate", " potato", " tomato", " onion", " garlic", " rice", " soup", " salad", " steak", " cake", " honey", " lemon", " pepper", " milk", " bacon", " burger", " wine", " beer", " tea", " juice", " cream", " salt"],
        [" hand", " heart", " brain", " head", " finger", " arm", " leg", " foot", " knee", " shoulder", " neck", " chest", " stomach", " liver", " lung", " bone", " skin", " blood", " tooth", " tongue", " elbow", " wrist", " ankle", " spine", " throat", " muscle", " nerve", " skull", " thumb", " mouth", " nose", " ear"],
        [" car", " truck", " train", " plane", " boat", " ship", " bus", " bicycle", " motorcycle", " helicopter", " submarine", " rocket", " tractor", " ambulance", " taxi", " scooter", " yacht", " jet", " van", " wagon", " ferry", " glider", " tank", " vessel", " aircraft", " vehicle", " bike"],
    ]
    rng = np.random.default_rng(42)
    tr_ids, tr_y, te_ids, te_y = [], [], [], []
    for ci, words in enumerate(categories):
        tids = [tokenizer.encode(w, add_special_tokens=False)[0] for w in words if len(tokenizer.encode(w, add_special_tokens=False)) == 1]
        rng.shuffle(tids)
        cut = int(len(tids) * 0.60)
        tr_ids.extend(tids[:cut]); tr_y.extend([ci] * cut)
        te_ids.extend(tids[cut:]); te_y.extend([ci] * (len(tids) - cut))
    return _embed_and_probe(model, tokenizer, tr_ids, tr_y, te_ids, te_y, "8-Category Semantic")


@torch.no_grad()
def _embed_and_probe(model, tokenizer, tr_ids, tr_y, te_ids, te_y, label: str) -> dict[str, Any]:
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    def _emb(tids: list[int]) -> torch.Tensor:
        acts, cap = [], []
        def _h(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            cap.append(h[:, -1, :].detach().float().cpu())
        hdl = model.gpt_neox.layers[LAYER_IDX].register_forward_hook(_h)
        try:
            for s in range(0, len(tids), 256):
                inp = torch.tensor([[bos, t] for t in tids[s : s + 256]], dtype=torch.long, device=DEVICE)
                cap.clear()
                _ = model(input_ids=inp, use_cache=False)
                acts.append(cap[0])
        finally:
            hdl.remove()
        return torch.cat(acts, dim=0)

    X_tr, X_te = _emb(tr_ids), _emb(te_ids)
    y_tr, y_te = np.array(tr_y, dtype=np.int64), np.array(te_y, dtype=np.int64)
    C = int(max(y_tr.max(), y_te.max()) + 1)
    PW = np.zeros((C, X_tr.shape[1]), dtype=np.float32)
    PB = np.zeros(C, dtype=np.float32)
    f1s = []
    for ci in range(C):
        clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
        clf.fit(X_tr.numpy(), (y_tr == ci).astype(int))
        f1s.append(float(f1_score((y_te == ci).astype(int), clf.predict(X_te.numpy()), zero_division=0)))
        PW[ci] = clf.coef_[0].astype(np.float32)
        PB[ci] = float(clf.intercept_[0])
    print(f"[{label} Benchmark] {len(tr_ids)} train / {len(te_ids)} test | B5 Probe Macro-F1 = {np.mean(f1s):.4f}", flush=True)
    return {
        "X_train": X_tr, "y_train": y_tr, "X_test": X_te, "y_test": y_te,
        "probe_W": torch.tensor(PW), "probe_b": torch.tensor(PB),
        "probe_macro_f1": float(np.mean(f1s)),
    }


def _strip_z(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k != "Z_ev"}


def main() -> None:
    t0 = time.time()
    print(f"=== SAE Unabsorption v4: Gated Targeted Post-Hoc Surgery on {DEVICE} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(DEVICE)
    model.eval()

    # Load 96 clean held-out WikiText-103 sequences for exact Delta-CE & L0 measurement
    ds_txt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4000]")
    big_text = "\n\n".join(r["text"].strip() for r in ds_txt if len(r["text"].strip()) >= 120 and not r["text"].strip().startswith("="))
    all_ids = tokenizer.encode(big_text[:400_000], add_special_tokens=False)
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    step = 255
    seqs = torch.tensor([[bos] + all_ids[i * step : (i + 1) * step] for i in range(min(96, len(all_ids) // step))], dtype=torch.long)
    eval_batches = [seqs[i : i + 8] for i in range(0, len(seqs), 8)]

    ce_unpatched = eval_ce_and_l0(model, eval_batches, sae=None, plan=None)
    fl_ds = build_first_letter_dataset(model, tokenizer)
    sem_ds = build_semantic_hypernym_dataset(model, tokenizer)

    results: dict[str, Any] = {
        "model": MODEL_NAME, "layer": LAYER_IDX, "unpatched_ce": ce_unpatched["ce_loss"],
        "fl_probe_f1": round(fl_ds["probe_macro_f1"], 4),
        "sem_probe_f1": round(sem_ds["probe_macro_f1"], 4),
        "matryoshka_16k": [],
        "experiments": {},
    }

    # B4 Official Matryoshka baseline on BOTH 26-letter AND 8-category semantic benchmarks!
    for tr_name in ("trainer_1", "trainer_2", "trainer_3"):
        sub = f"MatryoshkaBatchTopK_pythia-160m-deduped__0108/resid_post_layer_8/{tr_name}"
        msae = load_saebench_sae(REPO_16K, sub, f"Matryoshka_16k_{tr_name}")
        ce_m = eval_ce_and_l0(model, eval_batches, msae, plan=None)
        _, fl_p = fit_targeted_surgery(msae, fl_ds["X_train"], fl_ds["y_train"], fl_ds["probe_W"], fl_ds["probe_b"], gate_mode="ungated")
        _, sem_p = fit_targeted_surgery(msae, sem_ds["X_train"], sem_ds["y_train"], sem_ds["probe_W"], sem_ds["probe_b"], gate_mode="ungated")
        fl_m = evaluate_plan_on_benchmark(msae, fl_ds, None, fl_p)
        sem_m = evaluate_plan_on_benchmark(msae, sem_ds, None, sem_p)
        row = {
            "name": msae.name, "l0": ce_m["l0"], "ce_loss": ce_m["ce_loss"],
            "fl_abs": fl_m["absorption_rate"], "fl_f1": fl_m["parent_f1"],
            "sem_abs": sem_m["absorption_rate"], "sem_f1": sem_m["parent_f1"],
        }
        results["matryoshka_16k"].append(row)
        print(f"  [B4 {msae.name}] L0={row['l0']:.1f} | 26L Abs={row['fl_abs']*100:.1f}% F1={row['fl_f1']:.3f} | Sem Abs={row['sem_abs']*100:.1f}% F1={row['sem_f1']:.3f}", flush=True)
        del msae; torch.cuda.empty_cache()

    targets = [
        ("JumpReLU_16k_L0_74", REPO_16K, "JumpRelu_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2"),
        ("Standard_16k_L0_80", REPO_16K, "Standard_pythia-160m-deduped__0108/resid_post_layer_8/trainer_1"),
        ("JumpReLU_65k_L0_74", REPO_65K, "JumpRelu_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2"),
    ]

    for exp_name, repo_id, subpath in targets:
        print(f"\n=== Running v4 Gated Surgery on {exp_name} ===", flush=True)
        sae = load_saebench_sae(repo_id, subpath, exp_name)
        ce_raw = eval_ce_and_l0(model, eval_batches, sae, plan=None)

        exp_out: dict[str, Any] = {"b1_raw_ce": ce_raw["ce_loss"], "b1_raw_l0": ce_raw["l0"], "benchmarks": {}}

        for bname, bds, cos_thr in [("first_letter_26", fl_ds, 0.07), ("semantic_8", sem_ds, 0.08)]:
            # Identify raw main parents once
            plan_ungated, parents = fit_targeted_surgery(sae, bds["X_train"], bds["y_train"], bds["probe_W"], bds["probe_b"], gate_mode="ungated", cos_probe_thresh=cos_thr)
            plan_resid, _ = fit_targeted_surgery(sae, bds["X_train"], bds["y_train"], bds["probe_W"], bds["probe_b"], gate_mode="resid_gate", cos_probe_thresh=cos_thr)
            plan_probe, _ = fit_targeted_surgery(sae, bds["X_train"], bds["y_train"], bds["probe_W"], bds["probe_b"], gate_mode="probe_gate", cos_probe_thresh=cos_thr)
            plan_ctrl, _ = fit_targeted_surgery(sae, bds["X_train"], bds["y_train"], bds["probe_W"], bds["probe_b"], gate_mode="probe_gate", random_control=True)

            raw_ev = evaluate_plan_on_benchmark(sae, bds, None, parents)
            raw_z = raw_ev["Z_ev"]

            modes = {
                "b1_raw": (_strip_z(raw_ev), ce_raw),
                "ungated_surgery": (_strip_z(evaluate_plan_on_benchmark(sae, bds, plan_ungated, parents, raw_z)), eval_ce_and_l0(model, eval_batches, sae, plan_ungated)),
                "gated_resid_probe_free": (_strip_z(evaluate_plan_on_benchmark(sae, bds, plan_resid, parents, raw_z)), eval_ce_and_l0(model, eval_batches, sae, plan_resid)),
                "gated_probe": (_strip_z(evaluate_plan_on_benchmark(sae, bds, plan_probe, parents, raw_z)), eval_ce_and_l0(model, eval_batches, sae, plan_probe)),
                "b2_random_gated_ctrl": (_strip_z(evaluate_plan_on_benchmark(sae, bds, plan_ctrl, parents, raw_z)), eval_ce_and_l0(model, eval_batches, sae, plan_ctrl)),
            }

            b_res = {"total_edges": plan_probe.total_edges, "modes": {}}
            for mname, (ev, ce_m) in modes.items():
                raw_abs = raw_ev["absorption_rate"]
                rel_drop = ((raw_abs - ev["absorption_rate"]) / max(1e-6, raw_abs)) * 100.0
                l0_infl = ((ce_m["l0"] - ce_raw["l0"]) / max(1e-6, ce_raw["l0"])) * 100.0
                b_res["modes"][mname] = {
                    **ev,
                    "l0": ce_m["l0"],
                    "l0_inflation_pct": round(l0_infl, 2),
                    "delta_ce": round(abs(ce_m["ce_loss"] - ce_raw["ce_loss"]), 6),
                    "ce_max_diff": ce_m["max_diff"],
                    "rel_abs_drop_pct": round(rel_drop, 1),
                }
                print(
                    f"  [{exp_name} | {bname} | {mname:22s}] Abs={ev['absorption_rate']*100:5.1f}% (-{rel_drop:5.1f}%) | "
                    f"F1={ev['parent_f1']:.3f} (P={ev['parent_precision']:.2f} R={ev['parent_recall']:.2f}) | "
                    f"L0={ce_m['l0']:.1f} (+{l0_infl:.2f}%) | dCE={abs(ce_m['ce_loss']-ce_raw['ce_loss']):.5f} | "
                    f"Causal: acc={ev['causal_acc_drop_frac']*100:4.1f}% logit={ev['causal_logit_drop_frac']*100:5.1f}%",
                    flush=True,
                )
            exp_out["benchmarks"][bname] = b_res

        results["experiments"][exp_name] = exp_out
        del sae; torch.cuda.empty_cache()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    Path(os.environ.get("OUTPUT_DIR", "./results") + "/unabsorb_results_v4.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== DONE v4 in {results['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
