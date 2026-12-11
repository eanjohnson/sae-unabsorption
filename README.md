# Post-Hoc Unabsorption of Frozen Sparse Autoencoders via Gated Algebraic Basis Surgery

**Author:** Ean Johnson (Independent Researcher · [eanjj.com](https://eanjj.com))

Code, raw experiment logs, and LaTeX source for *Post-Hoc Unabsorption of Frozen Sparse Autoencoders via Gated Algebraic Basis Surgery* ([paper PDF](paper/main.pdf)).

---

## Summary of Findings

Feature absorption occurs when sparsity penalties incentivize fine-grained child latents in a sparse autoencoder (SAE) to absorb a broader parent concept's decoder direction while suppressing the parent latent—causing silent false negatives in SAE-based safety monitors and circuit analyses. Rather than retraining new SAEs from scratch (e.g., Matryoshka SAEs), we show that absorption can be surgically reversed **post hoc** on already-frozen SAEs in seconds using an exact pointwise algebraic identity:

$$\bigl(z_p + g_p(x)\,\alpha_{p,c} z_c\bigr) d_p + z_c \bigl(d_c - g_p(x)\,\alpha_{p,c} d_p\bigr) \equiv z_p d_p + z_c d_c$$

where $\alpha_{p,c} = \mathrm{clip}(\langle d_c, d_p \rangle / \|d_p\|_2^2, 0, 1)$ and $g_p(x) \in \lbrace 0, 1 \rbrace$ is a per-token binary gate. Because $g_p(x)$ cancels identically on every token, reconstruction error is invariant to float32 precision ($\max \|D'z' - Dz\|_\infty \le 4.6 \times 10^{-5}$ at 160M and $\le 3.8 \times 10^{-6}$ at 7B–8B; $\Delta \mathrm{CE} \le 0.00003$ at 7B–8B).

Across **9 verified frozen SAEs** spanning **5 open-weight language models from 160M to 8.2B parameters** (`Pythia-160M`, `DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen2.5-7B-Instruct`, `DeepSeek-R1-Distill-Llama-8B`, and `Qwen3-8B-Base`), **4 SAE architectures** (`Standard ReLU`, `JumpReLU`, `TopK`, `BatchTopK`), and **widths from 16k to 131k**:

| Model / Frozen SAE | Width / Arch | Task Suite | Raw Abs / F1 / FPR | Ungated FPR | **Gated Resid (Probe-Free)** | **Gated Probe (Ours)** | $\Delta L_0$ / $\Delta\mathrm{CE}$ | Causal Logit (Ours vs B2) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B-Instruct** *(Retrained Matryoshka L20)* | 65k JumpReLU | 6 Safety Tasks | 10.4% / .888 / .15 | — | — | — | Retrained | — |
| **Qwen2.5-7B-Instruct** (L19) | 131k BatchTopK | 6 Safety Tasks | 10.7% / .873 / .16 | .58 (+0.42) | **6.7% / .893** *(beats Mat!)* | **0.0% / .931 / .16** | +0.57% / `.00000` | **8.3%** vs 3.0% |
| **DeepSeek-R1-Distill-Llama-8B** (L19) | 65k ReLU | 6 Safety Tasks | 15.7% / .852 / .13 | .68 (+0.55) | **4.1% / .916** | **0.0% / .938 / .13** | +0.24% / `.00003` | **9.1%** vs 1.1% |
| **Qwen3-8B-Base** (L18 Qwen-Scope) | 65k TopK | 6 Safety Tasks | 16.7% / .834 / .17 | .37 (+0.20) | **5.0% / .915** | **2.2% / .929 / .17** | +0.52% / `.00000` | **7.3%** vs 4.0% |
| **Qwen3-8B-Base** (L24 Qwen-Scope) | 65k TopK | 6 Safety Tasks | 18.0% / .844 / .14 | .59 (+0.45) | 10.2% / .888 | **1.0% / .933 / .15** | +0.32% / `.00000` | **5.4%** vs 1.6% |
| **DeepSeek-R1-Distill-Qwen-1.5B** (L14) | 65k TopK | 6 Safety Tasks | 26.7% / .644 / .49 | .79 (+0.30) | 12.2% / .739 | **1.2% / .805 / .49** | +0.55% / `.00002` | **10.5%** vs 0.2% |
| **DeepSeek-R1-Distill-Qwen-1.5B** (L20) | 65k TopK | 6 Safety Tasks | 14.6% / .767 / .44 | .67 (+0.24) | 7.0% / .804 | **2.0% / .824 / .44** | +0.25% / `.00000` | **3.4%** vs 0.1% |
| **Pythia-160M** (3 Frozen SAEs vs 3 Retr. Matryoshka) | 16k–65k Std/JReLU | `first_letter_26` / `semantic_8` | 13–22% / .52–.77 | F1 collapses | Beats Matryoshka on 65k `sem_8` | **0–5% / .57–.93** | +0.14–0.53% / `.0008` | **92–226%** vs 7–14% |

Key highlights:
1. **Two empirical failure modes of naive post-hoc recoding:** Purely unsupervised global edge discovery hits an `~0.1%` base-rate wall despite `0.89–0.91` decoder-cosine AUROC (`+28%–139%` $L_0$ inflation), while ungated surgery triggers a universal polysemantic precision trap (`+0.20` to `+0.55` hard-negative FPR spike on every 1.5B–8.2B SAE).
2. **Pareto dominance over official retrained Matryoshka SAEs at BOTH 160M and 7.6B:** On `Qwen2.5-7B-Instruct`, both probe-gated surgery (`0.0%` abs, `0.931` F1) and our **100% probe-free residual gate** (`6.7%` abs, `0.893` F1, `+0.01%` $L_0$, `ΔCE = 0.00000`) outperform David Chanin's official retrained 7B Matryoshka SAE (`10.4%` abs, `0.888` F1, `L0 = 118`).
3. **Anti-shortcut causal ablation proof:** At high $L_0$ (50–100), identical-gate random-child controls (`B2`) can mimic high binary F1—demonstrating why binary firing metrics alone cannot rule out probe smuggling. Zero-ablating only $z'_p d_p$ proves true surgery transfers **1.8×–52×** more causal concept logit mass onto the parent decoder direction across all 9 SAEs (`38×` on 7B refusal, `13.5×` on Llama-8B refusal, `451×` on DeepSeek-1.5B uncertainty).

---

## Repository Structure

```text
sae-unabsorption/
├── paper/
│   ├── main.tex                                 # LaTeX source (NeurIPS/ICLR preprint style)
│   ├── references.bib                           # Verified arXiv bibliography
│   ├── main.pdf                                 # Compiled 12-page preprint PDF
│   └── figures/
│       ├── generate_figures.py                  # Reproduces all 4 vector figures verbatim from data/
│       └── fig1..fig4.{svg,pdf,png}
├── scripts/
│   ├── recoder.py                               # Exact algebraic basis recoder & gated surgery core
│   ├── stage0_synthetic_witness.py              # Controlled 40-feature synthetic verification
│   ├── stage1_unsupervised_and_oracle.py        # Pythia-160M WikiText-103 edge physics & base-rate wall
│   ├── stage2_gated_surgery_pythia.py           # Pythia-160M L8 gated surgery vs. Matryoshka 16k
│   ├── stage3_deepseek_incontext_scale.py       # DeepSeek-1.5B 65k TopK 6-task safety monitoring
│   ├── stage4_qwen7b_131k_vs_matryoshka.py      # Qwen2.5-7B 131k BatchTopK vs. 7B Matryoshka 65k
│   └── stage5_8b_qwen3_and_llama8b.py           # Qwen3-8B Qwen-Scope L18/L24 + DeepSeek-Llama-8B L19
├── data/
│   ├── unabsorb_results.json                    # Stage 1 pilot log
│   ├── unabsorb_results_v3.json                 # Stage 1 WikiText-103 edge physics & oracle log
│   ├── unabsorb_results_v4.json                 # Stage 2 Pythia-160M gated surgery & Matryoshka log
│   ├── unabsorb_results_v5_scale.json           # Stage 3 DeepSeek-1.5B 6-task log
│   ├── unabsorb_results_v6_qwen7b.json          # Stage 4 Qwen2.5-7B 131k vs. 7B Matryoshka log
│   └── unabsorb_results_v6_8b_suite.json        # Stage 5 Qwen3-8B Qwen-Scope + DeepSeek-Llama-8B log
├── requirements.txt
└── LICENSE
```

---

## Quick Reproduction

### 1. Regenerate All 4 Figures from Saved Raw Logs (CPU, <3 seconds)
```bash
python paper/figures/generate_figures.py
```

### 2. Re-run Full LLM + SAE Experiments (Single L4 / A100 GPU)
```bash
pip install -r requirements.txt
python scripts/stage0_synthetic_witness.py
python scripts/stage1_unsupervised_and_oracle.py
python scripts/stage2_gated_surgery_pythia.py
python scripts/stage3_deepseek_incontext_scale.py
python scripts/stage4_qwen7b_131k_vs_matryoshka.py
python scripts/stage5_8b_qwen3_and_llama8b.py
```

---

## License

MIT License — see [LICENSE](LICENSE).
