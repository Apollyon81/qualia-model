# PROGRESS.md — Estado Vivo da Campanha `qualia-model`

Estado persistente fora da janela de contexto (para retomada limpa por qualquer sessão nova sem depender do histórico de chat). Decisões estáveis e invariantes arquiteturais ficam em `MEMORY.md`.

## Concluído (`done`)

- **Campanha Voltron 1.1 Mini v1–v5:** `M6` (2-trit balanceado, `H_2048`, `g32`, GPTAQ, 826 MB, 20/24 estrito / 21/24 semântico, PPL 59,93) + adaptador `Butterfly QOFT v5` (0,89 MB, PPL 45,76 na L4, `val_KL` 0,2151, `SO(32)` 0,0708, `O3` 0,0664, Triton 3.539 mJ/tok).
- **Campanha v8 Integral 24L na NVIDIA A100-SXM4-80GB (`run_a100_v8_integral_24l.py`, corpus disjunto `336×256`):**
  - **Campeão absoluto (`model/voltron_v8_a100_champion_24l_adapter.pt`, `2,24 MB`, 144 tensores sobre `M6` congelado, `adapt_w2=True` + `PositiveOutputScale`):** **`21/24` tarefas estritas** (+1 sobre `BF16` limpo `20/24`, zero regressões, `8/8` Python), held-out `KL = 0,2491`, `Top-1 = 73,49%`, `PPL = 50,49` (< `BF16` `51,90`), **`SO(32) = 0,0633`**, **`O3 = 0,0596`**, Triton `142/142` a **`18,32 tok/s`**.
  - **Ablação `+Norms/ShortConv` (`alpha_T` congelado):** `20/24` Margin-Gated (`8/8` Python) e recorde de feixe (**`SO(32) = 0,0583`**, **`O3 = 0,0562`**).
  - **Mutação de `45,81M` `alpha_T`:** menor `KL` (**`0,2270`**), mas degradou estrito para `18/24` (`code 6/8`) e `O3 = 0,0690`, provando causalmente a invariância MHE nas escalas 2-trit.
  - **Margin-Gated FP32 `lm_head` (`tau = 0,25`):** zerou **100% dos flips `BF16`** no WikiText-2 held-out (`167–187 -> 0`).
- **Suíte de rigor formal v6–v11.8 (`T01–T55`, 55/55 PASS):**
  - `v6` (`T01–T12`): D-LinOSS IMEX, Ames `R -> S^1`, POCS 3-bit, Hodge, ESL, EBM, EqProp, C1–C6.
  - `v7` (`T13–T18`): `Spin(3)~=SU(2)->SO(3)` + Schur `O(3)`, XY quântico vs. clássico, Manohar 2026 / Tierno, ponto fixo `int16` + ONN, Voltron 24L real.
  - `v8` (`T19–T23`): `PositiveOutputScale diag(s>0)`, Scale-Invariant CAGrad `K=2`, `Margin-Gated FP32`, OPQSpec.
  - `v9` (`T24–T28`): `ThermodynamicLearningTracker` (Ito–Dechant), `FisherNaturalPreconditioner` (Amari), Vu–Saito discreto, guarda MHE (Liu 2018), feixe Dirichlet ortogonal (Bodnar 2022).
  - `v10` (`T29–T33`): Half-Space MHE diferenciável (`-51,6%` deriva), Laplaciano Normalizado `Delta_F = D^{-1/2} L_F D^{-1/2}` (espectro `[0, 2]`), telemetria A100.
  - `v11–v11.4` (`T34–T43`): `UnitaryPhaseLayerSO2` (PAT calibrado + SLM inclinação irracional nos ramos residuais `phase_op`/`phase_ffn`), módulo de produção `trainer/src/phase_holonomy_runtime.py` (`HolonomicSU2GaugeLayer` `SU(2)^{D/4}->SO(4)^{D/4}` + QGL `||log_min U||_HS`, `OrthogonalOAMModeBank` 7D, `GaugeInvariantVectorOAMMonitor`, `PhaseInterferenceIOBridge`), integração nos dois treinadores 24L e em `infer_voltron_ternary.py`, e auditoria adversarial (`T42` corrigindo warm-start `adapt_w2` + 11 módulos, cache `_cached_R` de `ButterflyGivensFrame`, bypass FFN não-ternário, `balanced_readout` complexo, acumulação FP32 em `_PATUnitPhaseSO2Fn` BF16, `lr` por grupo no `FisherNaturalPreconditioner` e CLI de inferência M6 + adaptadores).
  - `v11.7` (`T44–T49`, 6/6 PASS): `trainer/src/formal_rigor_v117.py` + conexão retrocompatível nos 2 treinadores 24L (`--use_true_fisher_1sample`, `--mtl_method {cagrad,nash,pcgrad}`, MHE Monte Carlo, `BOFT` multi-fator, Laplaciano de Feixe 2-hop com graus exatos e obstrução `H^1 != 0`, `so_matrix_log` exato no Hodge, auditoria QGL completa `LHS <= RHS` por plaquetas `SU(2)`, e auditoria real QuIP# em 25 matrizes `M6` revelando redução de **`5,24x`** no pior caso `mu_W` via `RHT`: `30,10 -> 5,74`).
  - `v11.8` (`T50–T55`, 6/6 PASS): auditoria integral de Frady & Sommer (`PMC6731666`), Acker et al. (`2512.14869v2`) e NequIP (`s41467-022-29939-5`) + 5 fontes alternativas online (`AKOrN`, `e3nn`, Brody & Hughston, `CP^2` Fubini–Study, QGT); promoção de `trainer/src/spin_cp2_energy_runtime.py` (`AKOrNEnergyRotationLayer`, `SpinTowerEquivariantLayer` `l=0..3` `16|2048`, `CP2SU3KahlerLayer` `SU(3)->SO(6)`) nos ramos residuais de `CachedSheafQOFTLfm3Layer`, nos 2 treinadores 24L (`--use_spin_tower`, `--use_cp2_su3`, `--use_akorn_energy`) e em `infer_voltron_ternary.py` (M6 `D=2048` `-16,23%`, 24L `576` tensores `reload=0,0`).
- **Inferência E2E real validada na RTX 3050 4 GB (`infer_voltron_ternary.py --edge_cache`):** `M6` (`826 MB`, `H_2048` + `H_512` em `w2` via `load_sota_2trit_layers`) + campeão (`2,24 MB`, `144/144` tensores) + `voltron_11_edge_tensors_bf16.pt` (`1,05 GB`, sem `model.safetensors` de `3,98 GB`) + `Margin-Gated FP32 lm_head` rodou em **`1.354,7 MB` VRAM** (`12,15 s` load, `4,71 tok/s`) acertando `math_2_linear` (`x = 18`, 2/2 prompts verificáveis).
- **Harness mecânico (`trainer/scripts/harness_gate.py`):** 6/6 gates aprovados (`55/55` testes `v6..v11.8`, `UTF-8` estrito, higiene `README.md`, parede de modelo `M6`, `--self-test` 4/4) com trace JSONL.

## Em andamento (`current`)

- Base de código `v11.8` endurecida formalmente nos 6 pilares (`55/55` PASS, com `AKOrN`, `SpinTower l=0..3` e `CP^2 SU(3)->SO(6)` conectados aos treinadores 24L) e pronta para campanha de treino 24L (GPU A100 ou CPU) com `--use_unitary_phase --use_holonomic_su2` ou evolução do teto `21/24 -> >= 22/24` via professor mais forte / RLVR.

## Decisões vivas (`decisions`)

- `README.md` público não contém tokens internos do Qualia; tokens ficam apenas em `docs/plano-geometrico-revisado.md`.
- Fase unitária (`phase_op`/`phase_ffn`) e holonomia (`holo_op`/`holo_ffn`) ficam estritamente nos **ramos residuais** (nunca no residual stream `h`); leitura quadrática `|Ux|^2` fica restrita à fronteira I/O (`PhaseInterferenceIOBridge`).
- Em `run_cloud_v8_cagrad_margin_24l.py`, `--adapt_w2` é auto-ativado quando `--init_adapter` contém `frame_w2` (como o campeão `2,24 MB`), preservando todos os 11 slots de adaptadores.
- Promoção de novo campeão exige gate conjunto: `tasks_strict >= 22/24` **E** `SO(32) <= 0,0708` **E** `O3 <= 0,0664`.
- Toda mudança em `trainer/src/`, `trainer/cloud_job/` ou `README.md` só está pronta (`done_when`) após `python trainer/scripts/harness_gate.py` retornar `exit 0`.

## Becos sem saída já descartados (`dead_ends`)

- Simplético puro (`G=0`); acumulador modular `S^1` sem potencial confinador; Hard-STE acoplado a Cayley; 1-trit puro (`4/24`, PPL 309); `lambda_ce=0.1` no QAT; hinge/top-k margin agressivo no treino; CAGrad sem normalização de escala sob razão `10:1`; mutar `alpha_T` sem guarda Half-Space MHE; aplicar fase `SO(2)^k` diretamente no residual stream `h` (`6,8x` pior drift); injetar `|Ux|^2` em camadas ocultas (`100%` colapso de paridade P1); backward PAT sem gêmeo digital calibrado; BF16 em CPU sem AVX-512.

## Próximos passos verificáveis (`blocked` / `next`)

1. **Cruzar `>= 22/24` estrito em treino 24L na A100 com a pilha `v9–v11.4`:** rodar `run_a100_v8_integral_24l.py` (com `--use_unitary_phase --phase_bits 4 --use_holonomic_su2 --use_fisher_ng`) ou destilação de professor mais forte / RLVR com verificadores externos (sem contaminar o benchmark de 24 tarefas).
2. **Kernel nativo `BT2_0 + FWHT` no `llama.cpp` (BitNet.cpp `arXiv:2502.11880v1` / T-MAC) e síntese RTL ponto fixo:** benchmark C++/AVX2/CUDA e FPGA física.
