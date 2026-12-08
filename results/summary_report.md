# Summary Report — Cross-Lingual Invariance of Plato's Key (`frontier_2026`)

- **Raw metrics:** [`results/metrics.json`](file://code/results/metrics.json) (6 directed pairs across `Qwen/Qwen3.6-27B`, `google/gemma-4-31B`, `mistralai/Mistral-Small-24B-Base-2501`)
- **Independent statistical audit:** [`results/verification_report.json`](file://code/results/verification_report.json) (132 paired McNemar+Holm tests, Wilson 95% score CIs, zero subject leakage)
- **Figures:** [`fig1_crosslingual_transfer.png`](file://code/results/figures/fig1_crosslingual_transfer.png), [`fig2_centroid_diagnosis.png`](file://code/results/figures/fig2_centroid_diagnosis.png), [`fig3_dark_memories_rescue.png`](file://code/results/figures/fig3_dark_memories_rescue.png), [`fig4_subspace_geometry.png`](file://code/results/figures/fig4_subspace_geometry.png)
- **Compiled PDF:** [`paper/main.pdf`](file://code/paper/main.pdf)

## Key Verified Findings
1. **Exp 0 (`en -> en`):** Median cross-model accuracy **54.8%** (`[52.4%, 57.2%]`) vs. **77.6%** self-swap (**70.2% median retention**, all 6/6 pairs $\ge 67.0\%$), including bidirectional transfer between hybrid Gated DeltaNet (`Qwen3.6-27B`) and dense Transformers (`Gemma-4-31B`, `Mistral-Small-24B`). Haar control median **5.2%**, permuted **4.5%**.
2. **Exp 1 (`en -> L` zero-shot with $R_{\text{en}}$):** Strict non-cognates (`0%` shared recipient subtokens, Levenshtein $< 0.40$) reach **34.1%** in `es` ($N=135$), **43.2%** in `ru` ($N=132$), and **62.1%** in `zh` ($N=277$; peaking at **74.1%** in `Gemma-4-31B -> Qwen3.6-27B`), all $p_{\text{Holm}} < 10^{-4}$ vs. Haar controls (4.6–6.1%).
3. **Exp 2 (Centroid vs. native rotation):** Raw English rotation $R_{\text{en}}$ (V1) outperforms target-centroid shifting (V2) in `ru` (**45.9% vs. 42.0%**, $p < 10^{-4}$) and `zh` (**61.8% vs. 56.7%**, $p < 10^{-3}$), and beats native cross-lingual Procrustes $R_{\text{en}\to L}$ (V4) by **14.6 pp** in `ru` (**31.3%**) and **20.0 pp** in `zh` (**41.8%**, both $p < 10^{-4}$).
4. **Exp 3 (*Dark memories* rescue):** Injecting English donor keys rescues **12.7%** of Spanish dark memories ($N=543$, $p < 10^{-3}$), **10.7%** of Russian dark memories ($N=610$, $p < 10^{-4}$ — and **21.4%** of *universal* dark memories where the recipient failed in both English and Russian), and **2.9%** in Chinese ($N=888$, $p = 0.025$; bounded by `Mistral-Small-24B`'s 1.6% Chinese baseline).
5. **Cloud Run GPU shutdown:** Both `platos-extract` and `platos-eval` jobs in `us-central1` were deleted immediately after downloading results; **0 Plato's Key GPU jobs remain**.
