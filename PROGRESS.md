# PROGRESS.md — Estado Vivo da Campanha `qualia-model`

Estado persistente fora da janela de contexto (para retomada limpa por qualquer sessão nova sem depender do histórico de chat). Decisões estáveis e invariantes arquiteturais ficam em `MEMORY.md`.

## Concluído (`done`)

- **Campanha Voltron 1.1 Mini v1–v5:** `M6` (2-trit balanceado, `H_2048`, `g32`, GPTAQ, 826 MB, 20/24 estrito / 21/24 semântico, PPL 59,93) + adaptador campeão `Butterfly QOFT v5` (0,89 MB, PPL 45,76 na L4, `val_KL` 0,2151, `SO(32)` 0,0708, `O3` 0,0664, Triton 3.539 mJ/tok).
- **Auditoria de rigor v6 (`T01-T12`, 12/12 PASS):** 8 gaps teóricos (`G1-G8`) formalizados em `trainer/src/categorical_phase_hybrid.py` + 6 correções (`C1-C6`) aplicadas em `voltron_v5_geometric.py`, `voltron_geometric_qat.py`, `rotations_ternary.py` e `balanced_ternary_2trit.py`.
- **Extensão v7 (`T13-T18`, 6/6 PASS):** 20/20 fontes lidas integralmente no original; `Spin(3)~=SU(2)->SO(3)` + Schur `O(3)`, cadeia XY quântica vs. XY clássica `S^1`, cota de Tierno + Manohar (2026), ponto fixo `int16` + ONN 16-estágios (`Abernot 2023`), Hodge discreto real nas 24 camadas do Voltron (`R-index` 0,4587) e benchmark `L17->L23` com `Lie-Muon C1+C6`.
- **Extensão v8 (`T19-T23`, 5/5 PASS, 23/23 total):** validados e implementados `PositiveOutputScale` (`diag(s>0)`, Xiaoyu Li et al. 2026 `arXiv:2610.12728`, `-74,1%` erro espectral e `1,7e-15` preservação angular), **Scale-Invariant CAGrad `K=2`** (`arXiv:2110.14048v2`, `-70,2%` em `f2`), **Margin-Gated FP32 `lm_head`** (`arXiv:2609.26621v1`, `46 -> 0` flips em `12,1%` dos tokens) e **OPQSpec Cosine+KL** (`arXiv:2612.16478v1`), empacotados no job 24L pronto para Qualia Cloud CPU/GPU (`trainer/cloud_job/run_cloud_v8_cagrad_margin_24l.py`).
- **Extensão v9 (`T24-T28`, 5/5 PASS, 28/28 total):** atualizada a seção intuitiva dos 6 pilares (conexões lineares e não-lineares) no `README.md`, auditados 4 pontos fracos reais entre pilares no código e integradas 5 fontes primárias orientais + ocidentais (`ThermodynamicLearningTracker` Ito–Dechant `2512.22890v1`, `FisherNaturalPreconditioner` Amari `1808.07172v1` corrigindo divergência `1/g` do empirical Fisher, limite discreto Vu–Saito `PRX 2023`, guarda angular MHE Liu `1805.09298`, e Energia de Dirichlet do feixe ortogonal Bodnar `2202.04579`).
- **Harness mecânico (`trainer/scripts/harness_gate.py`):** 6 gates com falha barulhenta (`exit 1`), `--self-test` 4/4, `28/28` testes (`v6+v7+v8+v9`) e trace JSONL em `trainer/results/harness_trace.jsonl`.

- **Campanha v8 Integral 24L na NVIDIA A100-SXM4-80GB (`voltron_v8_a100_gpu.ipynb`, `run_a100_v8_integral_24l.py`, corpus estritamente disjunto `336×256`):**
  - **Novo campeão absoluto (`v8_A100_24L_WarmV5_Butterfly_PosScale_w2`, `1,09M` params sobre `M6` congelado, `model/voltron_v8_a100_champion_24l_adapter.pt`, `2,24 MB`):** **`21/24` tarefas estritas** (supera `BF16` limpo `20/24`, zero regressões, `+1` em `math_2_linear`, `8/8` Python), held-out `KL = 0,2491` (recorde anterior `0,2651`), `Top-1 = 73,49%`, `PPL = 50,49` (abaixo de `BF16` `51,90`), **`SO(32) = 0,0633`** (`-10,6%` abaixo do gate `0,0708`), **`O3 = 0,0596`** (`-10,2%` abaixo do gate `0,0664`), Triton 2-trit `142/142` a **`18,32 tok/s`** na A100.
  - **Ablação causal (`v8_A100_24L_WarmRun1_NormConv_FrozenAlpha`, `1,38M` params, `alpha_T` congelado):** preservou `8/8` Python (`20/24` Margin-Gated FP32 / `21/24` semântico) e estabeleceu o recorde absoluto de coerência de feixe (**`SO(32) = 0,0583`**, **`O3 = 0,0562`**).
  - **Treino integral mutando `45,81M` escalas 2-trit `alpha_T` (`v8_A100_24L_FullIntegral_Alpha45M_Butterfly`, `47,19M` params, checkpoint empacotado standalone `model/voltron_v8_a100_integral_m6_packed.pt` 826,3 MB):** atingiu o menor `KL` held-out (**`0,2270`**) e maior `Top-1` (**`74,34%`**, `PPL = 49,82`), porém o desvio `±1,6%` em `alpha_T` degradou tarefas estritas para `18/24` (`code` `6/8`) e `O3` para `0,0690`, isolando causalmente a invariância da Energia Hiperesférica nas escalas 2-trit.
  - **Margin-Gated FP32 `lm_head` (`tau = 0,25`):** eliminou **100% dos flips aritméticos `BF16`** no teste held-out nas 4 runs (`167–187 -> 0`). As únicas 3 falhas do campeão `21/24` (`math_4_percent`, `logic_1_order`, `math_6_arith_series`) são exatamente as 3 falhas do professor `BF16` limpo (`20/24`), indicando teto de destilação pura.

## Em andamento (`current`)

- Campanha integral 24L v8 concluída na NVIDIA A100-SXM4-80GB com `harness_gate.py` 6/6 PASS (`23/23`); próximo passo para cruzar `>= 22/24` estrito é destilação de professor mais forte ou RLVR com verificadores (sem contaminar o benchmark de 24 tarefas).

## Decisões vivas (`decisions`)

- `README.md` público não contém tokens internos do Qualia (`[[claim:...]]`); esses tokens permanecem apenas em `docs/plano-geometrico-revisado.md`.
- No job Cloud CPU (`--device cpu`), usar `--cpu_dtype float32` por padrão para evitar emulação lenta de BF16 em CPUs sem AVX-512 BF16.
- Promoção de novo campeão exige gate conjunto: `tasks_strict >= 22/24` **E** `SO(32) <= 0,0708` **E** `O3 <= 0,0664`.
- Toda mudança em `trainer/src/` ou `README.md` só está pronta (`done_when`) após `python trainer/scripts/harness_gate.py` retornar `exit 0`.

## Becos sem saída já descartados (`dead_ends`)

- Simplético puro (`G=0`) para memória; acumulador modular `S^1` sem potencial confinador; Hard-STE acoplado a Cayley; 1-trit puro no Voltron (`4/24`, PPL 309); `lambda_ce=0.1` no QAT; hinge/top-k margin agressivo no treino (`T21` degradou `top1` held-out de `0,711` para `0,578`/`0,684` — substituído por `Margin-Gated FP32 lm_head` na inferência + OPQSpec cosseno no treino); CAGrad sem normalização de escala sob razão `10:1` (`<d, g2> < 0`, corrigido com `scale_invariant=True`); BF16 em CPU sem AMX/AVX-512 BF16; `write_file` com não-ASCII no Windows CP1252.

## Próximos passos verificáveis (`blocked` / `next`)

1. **Treino 24L no plano de CPU do Qualia Cloud:** rodar `trainer/cloud_job/run_cloud_v8_cagrad_margin_24l.py --device cpu --threads 32 --cpu_dtype float32 --use_positive_output_scale --cagrad_c 0.5 --lambda_cos 0.30 --lambda_margin 0.0` e validar contra o gate conjunto (`22/24` + `SO(32)` + `O3`).
2. **Kernel nativo `BT2_0 + FWHT` no `llama.cpp` (referência técnica BitNet.cpp `arXiv:2502.11880v1` / T-MAC) e síntese RTL ponto fixo:** benchmark real C++/AVX2 e FPGA física.
