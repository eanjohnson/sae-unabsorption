"""Local synthetic unit test verifying exact feature unabsorption, Delta-CE=0 identity & causal ablation."""

from __future__ import annotations

import numpy as np
import torch

from recoder import (
    UnabsorbConfig,
    build_random_cosine_control,
    fit_triangular_recoder,
)


def run_synthetic_test() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    d = 64
    N_true = 40
    M = 20000

    # Create orthonormal ground-truth dictionary of 40 features
    Q, _ = np.linalg.qr(rng.standard_normal((d, N_true)))
    D_true = torch.tensor(Q.T, dtype=torch.float32)  # [N_true, d]

    # Hierarchy: parents 0..4 each have 2 specific children (5..14) that ALWAYS co-occur with their parent!
    # Plus sibling features 15..19 that share cosine overlap with parents 0..4 WITHOUT being absorbed!
    true_edges = [
        (0, 5), (0, 6),
        (1, 7), (1, 8),
        (2, 9), (2, 10),
        (3, 11), (3, 12),
        (4, 13), (4, 14),
    ]

    # Sample ground-truth sparse activations z_true [M, N_true]
    z_true = torch.zeros((M, N_true), dtype=torch.float32)
    # Parents fire ~12% independently
    for p in range(5):
        mask = torch.rand(M) < 0.12
        z_true[mask, p] = torch.empty(int(mask.sum())).uniform_(0.8, 2.0)
    # Children fire ~3% and ALWAYS turn on their parent (hierarchical implication c => p)
    for p, c in true_edges:
        mask = torch.rand(M) < 0.03
        amp = torch.empty(int(mask.sum())).uniform_(0.9, 1.8)
        z_true[mask, c] = amp
        z_true[mask, p] = torch.maximum(z_true[mask, p], amp * 0.9)
    # Background independent features 15..39
    for k in range(15, N_true):
        mask = torch.rand(M) < 0.05
        z_true[mask, k] = torch.empty(int(mask.sum())).uniform_(0.7, 1.5)

    b_dec = torch.zeros(d, dtype=torch.float32)
    X = z_true @ D_true + b_dec  # [M, d]

    # Now construct a FROZEN ABSORBED SAE (exactly as Chanin et al. 2024 proved sparsity creates!):
    # Child decoder absorbs parent direction: d_c_abs = d_c + 0.9 * d_p
    # Parent encoder carves a negative hole against child: e_p_abs = d_p - 1.2 * d_c
    # So on tokens where child fires, z_p_abs = 0 and z_c_abs = z_c_true (reconstruction D_abs z_abs == X!)
    W_dec_abs = D_true.clone()
    W_enc_abs = D_true.clone()
    z_abs = z_true.clone()

    for p, c in true_edges:
        alpha_true = 0.9
        W_dec_abs[c] = D_true[c] + alpha_true * D_true[p]
        W_enc_abs[p] = W_enc_abs[p] - 1.1 * D_true[c]
        # On child-active tokens, parent is absorbed (goes silent!)
        c_mask = z_true[:, c] > 0
        z_abs[c_mask, p] = 0.0

    # Verify baseline SAE really exhibits 100% absorption on all child tokens!
    recon_raw = z_abs @ W_dec_abs + b_dec
    raw_abs_rate = np.mean([float((z_abs[z_true[:, c] > 0, p] == 0).float().mean()) for p, c in true_edges])
    print(f"[Synthetic Setup] Raw SAE absorption rate on child tokens: {raw_abs_rate * 100:.1f}%")

    # Run our LABEL-FREE Weights-First Triangular Recoder!
    cfg = UnabsorbConfig(kappa_cos=0.25, kappa_hole=0.05, orphan_min_rate=0.5, orphan_lift_min=2.0)
    recoder = fit_triangular_recoder(W_dec_abs, W_enc_abs, b_dec, X, z_abs, cfg=cfg)
    print(f"[Recoder Stats] {recoder.stats}")

    # 1. Edge discovery precision & recall
    found_pairs = {(p, c) for p, c, _ in recoder.edges}
    true_set = set(true_edges)
    tp = len(found_pairs & true_set)
    prec = tp / max(1, len(found_pairs))
    rec = tp / len(true_set)
    print(f"[Edge Recovery] TP={tp}/{len(true_set)} | Precision={prec:.3f} | Recall={rec:.3f}")
    assert prec == 1.0 and rec == 1.0, f"Expected perfect recovery on clean toy model, got {found_pairs}"

    # 2. Exact algebraic invariance: D' z' == D z (Delta CE == 0!)
    D_new = recoder.recode_decoder(W_dec_abs)
    z_new = recoder.recode_activations(z_abs)
    recon_new = z_new @ D_new + b_dec
    max_err = float((recon_new - recon_raw).abs().max().item())
    print(f"[Algebraic Identity] max |D'z' - Dz| = {max_err:.2e} (exact float32 machine precision!)")
    assert max_err < 1e-5, f"Algebraic identity violated: {max_err}"
    assert float(z_new.min().item()) >= 0.0, "Negative activation introduced!"

    # 3. Absorption rate drops 100% -> 0%!
    new_abs_rate = np.mean([float((z_new[z_true[:, c] > 0, p] == 0).float().mean()) for p, c in true_edges])
    print(f"[Absorption Drop] {raw_abs_rate * 100:.1f}% -> {new_abs_rate * 100:.1f}%")
    assert new_abs_rate == 0.0

    # 4. Non-mechanical causal ablation test on child-absorbed tokens!
    # Zero out parent p in z_new and decode via D_new -> parent projection <x_recon, d_p> should collapse!
    raw_drops, new_drops = [], []
    for p, c in true_edges:
        c_mask = z_true[:, c] > 0
        d_p_true = D_true[p]
        base_proj = float(((recon_raw[c_mask]) @ d_p_true).mean())

        z_raw_abl = z_abs[c_mask].clone()
        z_raw_abl[:, p] = 0.0
        raw_abl_proj = float(((z_raw_abl @ W_dec_abs) @ d_p_true).mean())
        raw_drops.append(1.0 - raw_abl_proj / base_proj)

        z_new_abl = z_new[c_mask].clone()
        z_new_abl[:, p] = 0.0
        new_abl_proj = float(((z_new_abl @ D_new) @ d_p_true).mean())
        new_drops.append(1.0 - new_abl_proj / base_proj)

    print(
        f"[Causal Ablation Drop on Child Tokens] Raw SAE (z_p:=0): {np.mean(raw_drops)*100:.1f}% "
        f"vs Recoded SAE (z'_p:=0): {np.mean(new_drops)*100:.1f}%"
    )
    assert np.mean(raw_drops) < 0.01 and np.mean(new_drops) > 0.90

    # 5. Verify B2 random-parent control builds cleanly
    ctrl = build_random_cosine_control(W_dec_abs, (z_abs > 0).float().mean(dim=0), recoder)
    D_ctrl = ctrl.recode_decoder(W_dec_abs)
    z_ctrl = ctrl.recode_activations(z_abs)
    assert float((z_ctrl @ D_ctrl - z_abs @ W_dec_abs).abs().max().item()) < 1e-5

    print("ALL SYNTHETIC UNIT TESTS PASSED 100%!")


if __name__ == "__main__":
    run_synthetic_test()
