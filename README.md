# Post-Hoc Unabsorption of Frozen Sparse Autoencoders via Gated Algebraic Basis Surgery

**Author:** Ean Johnson (Independent Researcher · [eanjj.com](https://eanjj.com))

Code, raw experiment logs, and LaTeX source for *Post-Hoc Unabsorption of Frozen Sparse Autoencoders via Gated Algebraic Basis Surgery* ([paper PDF](paper/main.pdf)).

---

## Summary of Findings

Feature absorption occurs when sparsity penalties incentivize fine-grained child latents in a sparse autoencoder (SAE) to absorb a broader parent concept's decoder direction while suppressing the parent latent—causing silent false negatives in SAE-based safety monitors and circuit analyses. Rather than retraining new SAEs from scratch (e.g., Matryoshka SAEs), we show that absorption can be surgically reversed **post hoc** on already-frozen SAEs in seconds using an exact pointwise algebraic identity:

$$\bigl(z_p + g_p(x)\,\alpha_{p,c} z_c\bigr) d_p + z_c \bigl(d_c - g_p(x)\,\alpha_{p,c} d_p\bigr) \equiv z_p d_p + z_c d_c$$

where $\alpha_{p,c} = \mathrm{clip}(\langle d_c, d_p \rangle / \|d_p\|_2^2, 0, 1)$ and $g_p(x) \in \lbrace 0, 1 \rbrace$ is a per-token binary gate. Because $g_p(x)$ cancels identically on every token, reconstruction error is invariant to machine precision ($\max \|D'z' - Dz\|_\infty \le 4.6 \times 10^{-5}$ in float32; $\Delta \mathrm{CE} \le 0.0008$).

Across **5 verified frozen SAEs** spanning 3 architectures (`Standard`, `JumpReLU`, `TopK`), 2 dictionary widths (`16k` and `65k`), and 2 model scales (`Pythia-160M` and `DeepSeek-R1-Distill-Qwen-1.5B`):

1. **Two empirical failure modes of naive post-hoc recoding:** On `Pythia-160M` Layer 8 (370,770 WikiText-103 tokens), pairwise decoder cosine separates true absorbing edges with `0.886–0.912` AUROC, yet purely unsupervised global edge discovery is defeated by an `~0.1%` base rate (`+28%–139%` $L_0$ inflation), while ungated recoding collapses held-out parent F1 (`0.540 -> 0.123`) and spikes hard-negative FPR by `+0.24` to `+0.30` due to child polysemanticity.
2. **Pareto dominance over retrained Matryoshka SAEs (`Pythia-160M` L8):** Gated targeted post-hoc surgery reduces held-out absorption by **68.4%–90.3%** on `first_letter_26` (F1 `0.52–0.57 -> 0.57–0.63`) and **95.7%–100.0%** on `semantic_8` (F1 `0.71–0.77 -> 0.90–0.93`) at `+0.14%–0.53%` relative $L_0$ cost, strictly Pareto-dominating all three official retrained `MatryoshkaBatchTopK 16k` checkpoints. Even the **probe-free residual gate** on frozen `JumpReLU 65k` (`9.8%` abs, `0.843` F1) beats all three retrained Matryoshka SAEs on `semantic_8`.
3. **10× scale-up to full-sentence in-context safety monitoring (`DeepSeek-R1-Distill-Qwen-1.5B`, `65k` TopK L14 & L20):** Across 6 full-sentence tasks with matched hard negatives (`scope_refusal_chat`, `embedded_code`, `sycophancy_chat`, `epistemic_uncertainty`, `pii_identifiers`, `semantic_in_context`), probe-gated surgery cuts macro absorption by **95.5%** (L14) and **86.6%** (L20) with **+0.00** hard-negative FPR inflation, `+0.25%–0.55%` $L_0$ cost, and $\Delta \mathrm{CE} \le 0.00002$. Probe-free residual gating cuts macro absorption by **52.1%–54.2%** at `+0.01%–0.03%` $L_0$.
4. **Anti-shortcut causal ablation proof:** Zero-ablating only the patched parent latent $z'_p d_p$ on raw-absorbed held-out tokens causes `23.1%–40.2%` accuracy drop (`92%–226%` normalized logit drop) on `Pythia-160M` vs. `0.4%–4.5%` under `B2 Random Gated Ctrl` (using the exact same probe gate), and `34×–52×` larger macro causal logit drops (`451×` on L14 epistemic uncertainty) on `DeepSeek-1.5B`.

---

## Repository Structure

```text
sae-unabsorption/
├── paper/
│   ├── main.tex                              # LaTeX source (NeurIPS/ICLR preprint style)
│   ├── references.bib                        # Verified arXiv bibliography
│   ├── main.pdf                              # Compiled 12-page preprint PDF
│   └── figures/
│       ├── generate_figures.py               # Reproduces all 4 vector figures verbatim from data/
│       └── fig1..fig4.{svg,pdf,png}
├── scripts/
│   ├── recoder.py                            # Exact algebraic basis recoder & gated surgery core
│   ├── stage0_synthetic_witness.py           # Controlled 40-feature synthetic verification
│   ├── stage1_unsupervised_and_oracle.py     # Signal physics, unsupervised base-rate wall, oracle ungated
│   ├── stage2_gated_surgery_pythia.py        # Pythia-160M L8 gated surgery vs. Matryoshka + B2 control
│   └── stage3_deepseek_incontext_scale.py    # DeepSeek-1.5B 65k TopK 6-task in-context monitoring suite
├── data/
│   ├── unabsorb_results.json                 # Stage 1 pilot log
│   ├── unabsorb_results_v3.json              # Stage 1 WikiText-103 edge physics & unsupervised/oracle log
│   ├── unabsorb_results_v4.json              # Stage 2 Pythia-160M gated surgery & Matryoshka log
│   └── unabsorb_results_v5_scale.json        # Stage 3 DeepSeek-1.5B 6-task scale-up log
├── requirements.txt
└── LICENSE
```

---

## Quick Reproduction

### 1. Synthetic Algebraic Verification (CPU, <5 seconds)
```bash
pip install -r requirements.txt
python scripts/stage0_synthetic_witness.py
```

### 2. Regenerate All Figures from Saved Raw Logs (CPU, <3 seconds)
```bash
python paper/figures/generate_figures.py
```
*(Requires `rsvg-convert` from `librsvg2-bin` to export `.pdf` and `.png` from the generated `.svg` sources.)*

### 3. Re-run Full LLM + SAE Experiments (Single A100/L4 GPU)
```bash
python scripts/stage1_unsupervised_and_oracle.py
python scripts/stage2_gated_surgery_pythia.py
python scripts/stage3_deepseek_incontext_scale.py
```

---

## License

MIT License — see [LICENSE](LICENSE).
