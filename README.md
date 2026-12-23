# Qualia Model — Voltron 1.1 Mini Geométrico Ternário

Repositório canônico da campanha de **ternarização geométrica** do **Voltron 1.1 Mini** (`Akahsizrr/voltron-1.1-mini`, `Lfm3ForCausalLM`, 1,991B parâmetros) e da ponte formal que integra **ternário, rotação de ângulo, spin, fase, energia, aprendizagem e Teoria das Categorias** nos regimes **linear** e **não-linear**.

A ideia central é simples: **congelar a grade discreta de 2 trits (amplitude) e treinar apenas o grau de liberdade contínuo — a rotação de ângulo e a fase acumulada entre camadas**, usando a energia livre como potencial de otimização e a Teoria das Categorias para garantir que composição, equivariância e transporte paralelo permaneçam consistentes.

---

## O que sabemos: mapa linear e não-linear dos seis pilares

Cada pilar possui um núcleo **linear** (exato, isométrico ou conservativo) e uma extensão **não-linear** (quantizada, curva, dissipativa ou híbrida). O rigor está no **invariante preservado** na passagem de um regime ao outro:

| Pilar | Regime linear (exato / isométrico) | Regime não-linear (curvo / discreto / dissipativo) | Invariante validado no projeto |
| --- | --- | --- | --- |
| **1. Ternário** | Multiplicação linear `y = W_rot (R^T x)` na base rotacionada (`H_2048`). | Projeção discreta 2-trit `3q1 + q2 in {-4..+4}` (9 níveis) + relaxação `C^inf` HESTIA/Tequila (`tau -> 0`) + escala adaptativa Lloyd-Max. | Bijectividade Base-9 (`9^5 = 59.049 < 2^16`, 0% RMSE); 20/24 tarefas preservadas (1-trit colapsa para 4/24). |
| **2. Rotação de ângulo e Spin** | Isometria linear `R in SO(d)` (`R^T R = I`, `det R = +1`); recobrimento duplo `pi: Spin(3) ~= SU(2) -> SO(3)` por produto sanduíche `U (x.sigma) U^dagger` e ação `Q_{l,p} (x) I_{2l+1}` em `O(3)`. | Otimização na variedade curva `SO(b)` via retração de Cayley FP64, momentum intrínseco na álgebra de Lie `so(b)` e filtro polar Tikhonov `C^inf`. | Energia hiperesférica preservada (`det = +1`, `ortho <= 4.2e-7`); `U(2pi) = -I_2` vs. `R(2pi) = +I_3` (`1.7e-16`); naturalidade Schur `1.9e-16` vs. quebra `320x-350x` em `m-mixing`. |
| **3. Fase e OAM** | Grupo abeliano `U(1) ~= SO(2)` e separação gauge-invariante entre OAM orbital e spin óptico `L_z^inv = l + w*sigma`, `S_z^inv = sigma`. | Levantamento ao recobrimento universal `R -> S^1` (phase unwrapping), projeções alternadas POCS em faixas quantizadas e malha DPLL Tipo II/III com detector circular `sin(phi_ref - phi_hat)`. | Elimina inversão por wrap-around modular (`2 -> 0`), corta erro L2 de fase 3-bit em **91,0%** e reproduz cancelamento de vórtices (`l_total = 0` com OAM intrínseco `+0,5201`). |
| **4. Energia e dissipação** | Oscilador harmônico conservativo (`G = 0`, `|lambda| = 1`, fronteira espectral de medida nula) e energia livre de equilíbrio. | Dinâmica dissipativa D-LinOSS IMEX (`G > 0`, passo `dt_k` variável self-timed), energia livre variacional `F = E - T*H`, limite epistêmico `Sigma >= W_2^2 / T` e trabalho em excesso em EBMs via métrica de Fisher `zeta = beta^-1 (tau^r * g)`. | Dissipação 100% monotônica (`E_f/E_0 = 0,0003` em FP64 e `int16`); cota de Tierno `H(A) <= E(A) <= H(A)+K` (-26,2% energia); `-77,6%` trabalho em excesso no EBM. |
| **5. Aprendizagem** | Projeção tangente linear no espaço `so(b)` e contraste local de primeira ordem. | Treino on-policy (OPD + Pure-KL + cobordo), Equilibrium Propagation em duas fases (`beta = 0` vs. `beta != 0`, exigindo `W` simétrico e Hessiana definida positiva) e Storkey em ONNs digitais. | **Menos energia bruta não é aprender:** exige KL/entropia ou contraste. EqProp bate gradiente exato em `9,18e-9`; Storkey supera Hebb em escala (`80%` vs. `45%` em `N=50` ONN 5-bit). |
| **6. Teoria das Categorias** | Funtor de perda de informação `FinProb -> (R>=0, +)`, naturalidade em `Rep(SO(d))`/`Rep(Spin(d))`, transporte paralelo `P_1(M) -> BG` e decomposição de Hodge discreta sobre feixes celulares `SO(k)`. | Composição de camadas como lentes em `Para(Diff)` / RDC (proibindo Hard-STE) e sistemas híbridos discreto-contínuos como objetos híbridos (Ames) e dupla categoria verticalmente cartesiana (Culbertson). | Lente `C^inf` satisfaz RDC em `7,12e-9` (Hard-STE viola em `100%` e colapsa EBM em `92,9%`); Hodge discreto ortogonal a `7,0e-17` com *R-index* real `0,4587` nas 24 camadas do Voltron; histerese Zenão-livre provada. |

### Distinções críticas que a auditoria de rigor separou

1. **Spin em `SO(d)` vs. `Spin(d)` vs. spin quântico de Pauli:** no LLM (`d = 2048`), "spin" designa a rotação ortogonal `SO(d)` e o transporte de fase entre camadas; o recobrimento duplo `Spin(3) ~= SU(2) -> SO(3)` e as irreps `O(3)` (`Q_{l,p} (x) I_{2l+1}`) regem potenciais geométricos equivariantes; já `arXiv:2512.23248v2` modela a cadeia **XY quântica de spin-1/2 de Pauli** (`C^{2^N}` via Jordan-Wigner/Bogoliubov), distinta do modelo XY clássico planar em `(S^1)^N`.
2. **Métrica de Wasserstein `W_2` vs. métrica de Fisher `g`:** o limite de velocidade epistêmica (`arXiv:2601.17607v2`) usa transporte `W_2` como ação epistêmica (não calor térmico), enquanto a mínima dissipação em EBMs (`arXiv:2510.03137v1`) usa a métrica termodinâmica de Fisher `zeta = beta^-1 (tau^r * g)`.
3. **2-trit digital vs. taxa de spikes:** conforme Manohar (2026, Sec. 3), codificação por contagem de `n` spikes reduz incerteza apenas em `O(1/sqrt(n))`, contra `O(1/2^n)` digital (penalidade de ~400x no MNIST); nosso formato **2-trit balanceado (`3^2 = 9` níveis)** + rotações `SO(d)` preserva precisão exponencial com aritmética leve.
4. **Energia informacional vs. energia elétrica:** `D_KL` e `L_sheaf` governam o aprendizado; `mJ/tok` mede custo físico de hardware. A redução de energia elétrica só é ganho real quando a capacidade verificável permanece intacta.

### Como os seis pilares se compõem

```text
ternário 2-trit (GPTAQ / HESTIA / Tequila C^inf / Lloyd-Max)
   -> projeção discreta não-injetiva (perda aditiva em FinProb)
rotação & spin (H_2048 / Butterfly SO(2)^k / Lie-Muon SO(64) / Spin(3)->SO(3))
   -> isomorfismo ortogonal + equivariância Schur (perda intrínseca zero)
fase & recobrimento (R -> S^1 / POCS / DPLL Tipo III / OAM gauge-invariante)
   -> rastreamento sem wrap-around e separação irrotacional vs. rotacional
energia & dissipação (F = E - T*H / D-LinOSS IMEX / Fisher EBM / cota de Tierno)
   -> estabilidade espectral |lambda| <= 1 e custo físico limitado por H(A)
categorias & feixes (Para/Lens RDC / Ames-Culbertson híbrido / Hodge + holonomia O3)
   -> composição diferenciável, histerese Zenão-livre e R-index entre camadas
aprendizagem (OPD + Pure-KL + L_sheaf / EqProp 2-fases / Storkey ONN)
```

---

## Resultados empíricos e validação

### Campanha Voltron 1.1 Mini (L4 24 GB e RTX 3050 4 GB)

| Artefato | Regime | Tamanho | PPL (teste) | 24 tarefas (`temp=0`) | Coerência / Energia |
| --- | --- | ---: | ---: | --- | --- |
| `voltron-1.1-mini-clean-IQ4_XS.gguf` | GGUF IQ4_XS limpo | 1,15 GB | — | 22/24 (`llama.cpp`) | Referência externa |
| `voltron_m6_g32_packed.pt` | 2-trit PTQ (`M6`, `H_2048`, `g32`) | 826 MB | 59,93 | 20/24 estrito · 21/24 sem · 8/8 Py | `SO(32)` 0,0732 · 9.571 mJ/tok (3050) |
| `M6` + `voltron_qoft_l12_23_adapters.pt` | **Butterfly QOFT v5 + `L_sheaf`** | 826 MB + **0,89 MB** | **45,76** (L4) · 45,69 (local) | **20/24 estrito · 21/24 sem · 8/8 Py** | `SO(32)` **0,0708** · `O3` **0,0664** · **3.539 mJ/tok** (L4 Triton, 14,75 tok/s) |
| `M6` + `Stiefel-Muon FP64` | Skewon `SO(64)` | 826 MB + 18,9 MB | 46,84 | 20/24 estrito | Recorde `test_KL` **0,2651** · Top-1 **72,9%** |

### Suíte de rigor formal v6 + v7 (**18/18 testes falsificáveis aprovados**)

- **v6 (`validate_unified_rigor_v6.py`, `T01-T12`, 12/12 PASS):** D-LinOSS IMEX com `dt_k` variável (`E_f/E_0`: `0,985 -> 0,0003`); Sistema Híbrido de Ames elimina wrap-around modular (`2 -> 0` inversões) e chattering (`3 -> 1`); POCS reduz erro L2 de fase 3-bit em **91,0%** (`0,225 -> 0,020`) e DPLL Tipo III trava em `0,0319 rad`; Hodge discreto (`ortho = 6,99e-17`, *R-index* `0,4717`) + contraexemplo OAM (`l_total = 0` com OAM `+0,5201`); Epistemic Speed Limit (`|Delta F - Sigma| = 1,03e-6`); mínima dissipação EBM (**-77,6%** `W_ex`); EqProp exato (`9,18e-9`); polar Tikhonov **C1** (`erro 0,479 -> 1e-6`, 479.000x); lente `Para`/RDC **C2** (`7,12e-9` vs. STE `1,00`); rotação trimodal HESTIA **C4** (`-59,7%` MSE); escala Lloyd-Max **C5**; momentum intrínseco em `so(b)` **C6**.
- **v7 (`validate_spin_and_limitations_v7.py`, `T13-T18`, 6/6 PASS):** recobrimento duplo `Spin(3) ~= SU(2) -> SO(3)` (`3,4e-16`, `U(2pi) = -I_2` vs. `R(2pi) = +I_3`) e naturalidade Schur `O(3)` (`1,9e-16` vs. `1,080`); cadeia XY quântica de Pauli vs. Eq. 5 Bogoliubov (`2,8e-14`, gap em `h_c` = `9,8e-17`); cota de Tierno de Manohar 2026 (`H(A) = 2,913 <= E_Huff = 2,952 < 4,000`, `-26,2%`) e superioridade **130,1x** (8-bit) / **3,72x** (2-trit) sobre spikes; simulador bit-exato **ponto fixo `int16`** (`Q2.13` D-LinOSS 100% monotônico, erro `4,69e-4`; `Q3.12` Ames `0` inversões; ONN digital 16-estágios 5-bit: `N=25` Hebb `0,85` / Storkey `1,00`, `N=50` Hebb `0,45` / Storkey `0,80`); **Voltron 1.1 Mini real (24 camadas)** com Hodge ortogonal a `7,0e-17`, *R-index* real `0,4587` (`SO(32)`), `O2/O3` **3,8x menores** em 2-trit vs. 1-trit, e otimização `L17 -> L23` (`SO(64)^32`) com Lie-Muon C1+C6 (`0,000603`, `ortho = 4,2e-7`, `det = 1,000000`).

---

## Fontes formais principais (auditadas no texto integral)

### Campanha Voltron v1–v5 (ternário, rotações, feixes, spin e categorias)

| Pilar | Fontes primárias | Contribuição ao projeto |
| --- | --- | --- |
| Ternário / PTQ / QAT | GPTAQ (`arXiv:2504.02692`); PT²-LLM (`arXiv:2510.03267`); HESTIA (`arXiv:2601.20745`); Tequila (`arXiv:2509.23809`) | Calibração assimétrica, grade ternária, recozimento `C^inf` e reativação suave da zona morta |
| Rotação / QOFT | QOFT/OFTv2 (`arXiv:2506.19847`); ButterflyQuant (`arXiv:2509.09679`); OSTQuant (ICLR 2025); PSOFT (`arXiv:2505.11235`); Stiefel-Muon/Skewon (`arXiv:2608.06218`) | Rotações `SO(d)`, borboleta de Givens, retração de Cayley e momentum na álgebra de Lie |
| Spin / Equivariância `O(3)` | CGENN (`arXiv:2305.11141`, NeurIPS 2023 Oral); GATr (`arXiv:2305.18415`); Revisão Geométrica (`arXiv:2610.30121`) | Grupo `Spin(d)`, produto sanduíche em álgebra de Clifford e limites de escala |
| Categorias / Feixes / OPD | Baez, Fritz & Leinster (`arXiv:1106.1791`); Cruttwell et al. (`arXiv:2103.01931`); Gavranović et al. (`arXiv:2402.15332`); Smithe (`2109.04461`, `2212.12538`, `2306.17009`); Schreiber & Waldorf (`0705.0452`); Barbero et al. (`2206.08702`); Do Sheaf NNs Use Holonomy? (`2607.19514`); Seely (`2511.11092`); OPD (`2609.26708`); QAD (`2601.20088`) | Funtor `FinProb`, lentes `Para`/RDC, naturalidade, lentes Bayesianas, transporte paralelo, Laplaciano de feixe, holonomia `O3` e treino on-policy |

### Revisão de rigor v6–v7 (20/20 fontes verificadas integralmente no original)

| Eixo | Fontes verificadas no texto completo | Equação / fato chave verificado |
| --- | --- | --- |
| Osciladores dissipativos e hardware self-timed | Boyer, Rusch & Rus, *D-LinOSS* (`arXiv:2505.12171v2`); Rajit Manohar, *Self-timed systems for energy-efficient computing* (*Phil. Trans. R. Soc. A* **384**(2315):20240512, 2026, CC-BY); Abernot, Azemard & Todri-Sanial (*Front. Neurosci.* **17**:1196796, 2023, PMC10308018) | IMEX `|lambda_i| = (1 + dt_i G_i)^(-1/2) <= 1` (`G=0` falha em memória); cota de Tierno `H(A) <= E(A) <= H(A)+K` e spikes `O(1/sqrt(n))` vs. digital `O(1/2^n)`; FPGA ONN 16 estágios (`22,5 deg`, 3/4/5-bit, teto 35 neurônios, Storkey > Hebb em Matlab HNN e empate em `N=25` FPGA) |
| Energia, termodinâmica e aprendizagem local | Scellier & Bengio, *Equilibrium Propagation* (`arXiv:1602.05179v5`); Kubo, Delanois & Bazhenov, *Lifelong EP* (`arXiv:2508.14081v1`); Okanohara, *Epistemic Speed Limit* (`arXiv:2601.17607v2`); Hnybida & Verret, *Minimal-Dissipation EBM* (`arXiv:2510.03137v1`); Ma, Jin & Ai, *QPTs in CIMs: XY Model* (`arXiv:2512.23248v2`); Parrondo et al. (*Nat. Phys.* 2015); Still et al. (*PRL* 2012); EBT (`arXiv:2507.02092`) | Contraste de 2 fases EqProp sob Hessiana SPD; separação estrita entre `W_2` epistêmico (`Delta F = Sigma >= W_2^2/T`) e métrica de Fisher `zeta` (`viés MLE = <W_ex>`); `2512.23248v2` trata da cadeia XY **quântica de spin-1/2 de Pauli** (não XY clássico `S^1`) |
| Sistemas híbridos e categorias | Aaron David Ames (*UCB/EECS-2006-165*, 2006); Culbertson, Gustafson, Koditschek & Stiller (`arXiv:1911.01267v2`); Shiebler, Gavranović & Wilson (`arXiv:2106.07032`) | Objetos híbridos discreto-contínuos e condição Zenão-livre; dupla categoria verticalmente cartesiana (spans e pushouts); categorias de aprendizado `Para`/RDC |
| Recuperação de fase e sincronização | Masuyama et al., *RPU* (`arXiv:2002.05832`); Sato, Ono, Kamamoto & Sagayama (*DAFx-12*, sub. 66, 2012); Quatieri & Oppenheim (*IEEE Trans. ASSP-29*(6), 1981); Emami & Horowitz (*Stanford EE371 Lect. 17 CDR*, 2001); *DSP StackExchange Q#74147* (API v2.3, ref. M. Rice Sec. 10.1) | Unwrapping por derivadas; reconstrução POCS restrita à célula `Delta phi = 2pi/2^p`; fase mínima sem unwrapping; CDR PLL/DLL; dois PLLs separados (symbol timing Gardner antes de carrier phase, após coarse sync) |
| Vórtices, OAM e Helmholtz-Hodge | Maliutina et al. (`arXiv:2610.40523v1`); Bahl et al. (`arXiv:2508.12973v1`); Liu et al. (`arXiv:2402.08167v1`); Razo-López et al. (`arXiv:2608.26445v1`) | OAM/SAM gauge-invariante (`L_z^inv = l + w*sigma`); *R-index* via Helmholtz-Hodge `F = f_IR + f_R` (isomorfo ao Hodge discreto de feixes); cancelamento de vórtices com OAM intrínseco não nulo; ambiguidade conjugada quando `H_1 = 0` |

O documento técnico completo com todas as derivações, tabelas e figuras está em [`docs/plano-geometrico-revisado.md`](docs/plano-geometrico-revisado.md) (Seções 1–8).

---

## Estrutura do repositório

```text
qualia-model/
├── README.md
├── AGENTS.md                                # contrato, mapa, paredes e 3 exits (Harness Engineering)
├── PROGRESS.md                              # estado vivo fora da janela de contexto
├── docs/plano-geometrico-revisado.md        # plano canônico v5-v7 + Seção 8 (rigor + 20 fontes)
├── figures/                                 # gráficos PNG/SVG da campanha (incl. v6 e v7)
├── model/                                   # artefatos locais ignorados no git (M6 826 MB, adaptador 0,89 MB)
└── trainer/
    ├── src/
    │   ├── balanced_ternary_2trit.py        # 2-trit Base-9 + escala adaptativa Lloyd-Max (C5)
    │   ├── rotations_ternary.py             # H_2048, rotações trimodais HESTIA C^inf (C4)
    │   ├── voltron_geometric_qat.py         # Cayley + HESTIA + Tequila C^inf Boltzmann (C2)
    │   ├── voltron_v5_geometric.py          # Polar Tikhonov (C1), Lie-Muon so(b) (C6), Hodge+R-index (C3)
    │   └── categorical_phase_hybrid.py      # D-LinOSS IMEX, Ames, DPLL, POCS, Hodge, OAM, Spin(3), XY, Manohar, FP16
    ├── scripts/
    │   ├── validate_unified_rigor_v6.py     # suíte reproduzível T01-T12 (12/12 PASS)
    │   ├── validate_spin_and_limitations_v7.py # suíte reproduzível T13-T18 (6/6 PASS)
    │   └── harness_gate.py                  # gate mecânico (sensores, paredes, self-test, trace JSONL)
    ├── cloud_job/                           # pacote OPD para Qualia Cloud + BudgetGuard
    └── results/                             # JSONs de baselines, ablações, auditoria e rigor v7
```

---

## Como reproduzir

### 1. Validação completa de rigor formal v6 + v7 (18/18 testes, CPU/GPU, < 10 s)

```bash
python trainer/scripts/harness_gate.py  # executa 6 gates (UTF-8, paredes, C1-C6) + v6 (12/12) + v7 (6/6)
python trainer/scripts/harness_gate.py --self-test  # prova que os sensores falham alto (exit 1)
```

### 2. Treino OPD-QOFT Butterfly + cobordo de feixe (Voltron 1.1 Mini)

```bash
cd trainer
python run_with_qualia_compat.py cloud_job/run_cloud_v5_opd_sheaf_qoft.py \
  --stages qoft_butterfly \
  --init_adapter ../model/voltron_qoft_l12_23_adapters.pt \
  --model_out_dir ../model \
  --cache_dir v5_cache \
  --results_dir results
```

A avaliação usa a bateria determinística de 24 tarefas (`temp=0`), PPL/KL no WikiText-2 held-out e NVML (`mJ/tok`).

---

## Limitações abertas e próximo passo verificável

1. **Treino OPD-QOFT 24L completo na L4 com C1+C6 ativos:** `T17-T18` já validaram o Hodge discreto nas 24 camadas reais e a estabilidade de `Lie-Muon C1+C6` em `L17 -> L23` (`SO(64)^32`), mas o re-treino completo de 24 camadas na GPU NVIDIA L4 (~US$ 0,25) permanece como próximo experimento controlado para testar se `lie_momentum=True` + polar Tikhonov supera o recorde atual de `test_KL = 0,2651`.
2. **Síntese RTL e kernel nativo `BT2_0 + FWHT` em `llama.cpp`:** `T16` provou que D-LinOSS IMEX, Ames e o ONN 16-estágios preservam estabilidade em aritmética inteira `int16` (`Q2.13`/`Q3.12`), mas falta a síntese física em FPGA/ASIC e o kernel C++/CUDA nativo `BT2_0 + FWHT` no `llama.cpp` (onde o `IQ4_XS` de 1,15 GB ainda lidera em throughput bruto e 22/24 tarefas).
3. **Fronteiras estruturais (não extrapoláveis):** Teoria das Categorias organiza composição e invariantes, mas não resolve otimização não-convexa nem fixa constantes físicas; 1-trit puro continua abaixo do piso de capacidade (4/24, PPL 309); e a correspondência CIM/XY quântico (`arXiv:2512.23248v2`) pertence a substratos fotônicos/quânticos, não a camadas digitais autoregressivas.
