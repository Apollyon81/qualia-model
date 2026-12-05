# Qualia Model — Voltron 1.1 Mini geométrico ternário

Este repositório documenta e reproduz a campanha de **ternarização geométrica** do **Voltron 1.1 Mini** (`Akahsizrr/voltron-1.1-mini`, `Lfm3ForCausalLM`, 1,991B parâmetros). O objetivo não é apenas comprimir o modelo: é **treinar a base ternária pelo seu grau de liberdade contínuo — o spin**, entendido como rotação de ângulo e fase acumulada, usando a **energia** como potencial de treino e o **aprendizado por energia** como critério de atualização, com a **teoria das categorias** descrevendo como relações entre spins e fases se formam e se compõem entre camadas. Os trits (2 por peso, 9 níveis) e as escalas permanecem congelados; o que se aprende são os ângulos das rotações `SO(d)` que transportam a fase ao longo da rede. Assim se preservam a **capacidade verificável** e a **coerência geométrica entre camadas**.

**As quatro relações em uma linha:**

- **Ternário → spin (rotação/fase):** os 9 níveis são a **amplitude discreta**; a rotação ortogonal fornece a **direção e a fase contínuas**. Como trits e escalas não mudam, o ternário é o suporte sobre o qual o spin atua: a fase acumulada é o produto ordenado dos ângulos de Givens ao longo das camadas, não uma alteração dos níveis.
- **Spin → energia:** `R ∈ SO(d)` é a variável contínua do potencial `F(q, θ) = E_q[E_θ(x)] − T·H(q)`. Sendo `R` isométrica, a energia hiperesférica é preservada — o gradiente só pode reduzir `F` alinhando direções. A perda de cobordo é uma energia de Dirichlet sobre o transporte `O_{v←u}`, penalizando fases inconsistentes entre camadas.
- **Energia → aprendizado:** aprender é baixar `F` sem destruir informação. Minimizar apenas `E` colapsa a distribuição (`E → −∞`); KL, entropia/temperatura e contraste transformam a queda de energia em aprendizado. `mJ/tok` é custo de hardware, não objetivo de otimização.
- **Rotação → categorias:** cada rotação é um isomorfismo (`R⁻¹ = Rᵀ`) e a composição de camadas é um funtor do grupoide de caminhos para `SO(d)`; a fase acumulada é transporte paralelo e a holonomia em ciclos mede a falha dessa composição (o que o cobordo audita). Lentes/`Para` descrevem o par forward/backward, e `Spin(d)` é o recobrimento duplo que torna a fase definida até sinal.

## O que o projeto demonstra

1. **Ternário sem perda de capacidade:** o checkpoint `M6` (2 trits balanceados `3q1 + q2`, Hadamard `H_2048`, `group_size=32`, GPTAQ assimétrico) iguala o BF16 nas 24 tarefas verificáveis (20/24 estrito, 21/24 semântico, 8/8 Python) com PPL 59,93 e 826 MB.
2. **Treino só nos ângulos:** mantendo 100% dos trits e escalas congelados, um adaptador Butterfly Givens de **0,89 MB** (0,44M ângulos) reduz a PPL para **45,76** — abaixo do BF16 (51,90) — sem perder nenhuma tarefa.
3. **Coerência de feixe:** uma perda ativa de cobordo sobre as transições de camada reduz causalmente o cisalhamento `SO(32)` e a holonomia `O3`, mesmo quando isso custa alguns décimos de PPL.
4. **Eficiência de hardware:** o kernel Triton 2-trit + Butterfly GPU-residente corta a energia de geração de 9.013 para **3.539 mJ/tok** e sobe de 6,01 para **14,75 tok/s** na NVIDIA L4.

## A cadeia conceitual em cinco elos

### 1. Ternário → rotação (spin)

O ternário é o **estado discreto** dos pesos: cada matriz rotacionada vale `W_rot = α · (3q1 + q2)`, com `q1, q2 ∈ {-1, 0, +1}`, produzindo os nove níveis `{-4, …, +4}` e uma escala `α` por grupo de 32 pesos. O subscrito “rot” não significa que o ternário gira: significa que a quantização ocorre **depois** de uma mudança de base ortogonal (`H_2048`).

A rotação é o **grau de liberdade contínuo** aplicado à entrada: `z = W_quantᵀ Rᵀ x`, com `R ∈ SO(d)`. Como `R` é ortogonal, normas e ângulos relativos entre neurônios (a **energia hiperesférica**) são preservados; por isso o QOFT evita o esquecimento catastrófico sem tocar nos trits. No LLM, “spin” é a intuição geométrica de uma conexão/frame em `SO(d)`; o spin físico `Spin(d)`/`O(3)` é usado apenas no Banco 2 (potenciais equivariantes), não no espaço latente de 2048 dimensões.

### 2. Rotação → treino por energia

A função objetivo é a **energia livre variacional**:

```
F(q, θ) = E_q[E_θ(x)] − T·H(q) = F_eq(θ) + T·D_KL(q ‖ p_θ)
```

No QAT do projeto, `λ_CE = 0` e a perda é `D_KL(p_BF16 ‖ p_θ)`: a rotação é o parâmetro contínuo que minimiza essa energia livre mantendo o esqueleto ternário congelado. A **perda de cobordo de feixe** é uma energia de Dirichlet sobre o grafo de camadas:

```
E_F(x) = xᵀ L_F x = Σ_{(u,v)} ‖O_{v←u} x_u − x_v‖²
```

Minimizar `L_sheaf` é minimizar a energia de coerência do transporte entre camadas. A ablação causal mostra o trade-off: sem `L_sheaf`, a PPL cai para 44,39 mas o transporte `SO(32)` piora (0,0732 → 0,0751) e a holonomia `O3` sobe (0,0699 → 0,0721); com `L_sheaf = 0,25`, a PPL é 45,76 mas `SO(32) = 0,0708` e `O3 = 0,0664`. A energia de saída e a energia de feixe não são a mesma coisa: a segunda compra coerência interna ao custo de alguns décimos de PPL.

### 3. Energia → aprendizado

Menos energia bruta **não** equivale a aprender. Se um algoritmo minimiza apenas `E_q[E_θ]` sem o termo entrópico `−T·H(q)` nem o controle da função de partição, a solução trivial é `E_θ → −∞` (ou colapsar `q` num ponto), e a informação mútua entre entrada e saída vai a zero. O aprendizado baseado em energia evita o colapso por três caminhos formais: **contraste** (EBMs/Energy-Based Transformers), **relaxamento com perturbação alvo** (Equilibrium Propagation) ou **eficiência preditiva** (dissipação ligada à informação que prevê o futuro).

No projeto, a KL contra o BF16 é a parte **informacional**; mJ/tok é a parte **física de hardware**. A quantização só é ganho útil quando preserva `D_KL` e as capacidades verificáveis — como no campeão Butterfly, que tem a menor `val_KL` (0,2151) e mantém 20/24 + 8/8 Python.

### 4. Rotação → teoria das categorias

Quatro construções formais conectam a rotação à composição de camadas:

- **Perda de informação como funtor** (`FinProb → (R≥0, +)`): a perda de entropia é aditiva sob composição. Uma rotação ortogonal é um isomorfismo (`R⁻¹ = Rᵀ`), com perda intrínseca zero; uma projeção ternária não-injetiva perde informação aditivamente ao longo das camadas.
- **`Para` / `Lens`**: cada camada é uma seta parametrizada `(P, f: P×A → B)`; a retropropagação é um funtor para **lentes** (forward + backward). O STE rígido do 1-trit viola a lente porque a seta backward postulada não é a derivada reversa verdadeira; a relaxação suave com recozimento `τ` restaura a lente.
- **Naturalidade / equivariância**: ações de grupo são funtores `ρ: G → C`; camadas equivariantes são transformações naturais que fazem `f ∘ ρ_A(g) = ρ_B(g) ∘ f` comutar. Em `O(3)`, o Lema de Schur impõe `Q_{l,p} ⊗ I_{2l+1}` e `bias=False` para `l ≥ 1`.
- **Lentes Bayesianas / Jogos Estatísticos**: a energia livre variacional é a perda contextual de uma lente aproximada; a regra da cadeia da entropia relativa emerge da composição horizontal por cópia.

O elo geométrico é o **transporte paralelo como funtor** `tra: P₁(M) → BG` e o **feixe celular** `F: P(G) → Vect`, cujos mapas de restrição ortogonais definem o Laplaciano `L_F`. A holonomia em ciclos (`H_C ≠ I`) mede a obstrução dessa composição — exatamente o que a perda de cobordo audita e penaliza.

### 5. Como os elos se conectam

```
ternário (GPTAQ/PT²/HESTIA)
   ↓ projeção não-injetiva (perde informação, funtor aditivo)
rotação (QOFT/Butterfly/Stiefel-Muon)
   ↓ isomorfismo ortogonal (não perde; preserva energia hiperesférica)
energia livre (KL + entropia; EP/EBT/Seely)
   ↓ custo informacional da inferência aproximada
feixe / categorias (Baez, Cruttwell, Gavranovic, Smithe, Schreiber, Barbero)
   ↓ coerência da composição (Laplaciano, holonomia, cobordo)
aprendizado (OPD + KL + perda de cobordo)
```

## Fontes formais principais

| Elo | Fonte | O que fornece |
| --- | --- | --- |
| Ternário / PTQ | GPTAQ (arXiv:2504.02692); PT²-LLM (arXiv:2510.03267); HESTIA (arXiv:2601.20745); Tequila (arXiv:2509.23809) | Calibração assimétrica, grade ternária, recozimento suave e reativação de zona morta |
| Rotação / QOFT | QOFT/OFTv2 (arXiv:2506.19847); ButterflyQuant (arXiv:2509.09679); OSTQuant (ICLR 2025); PSOFT (arXiv:2505.11235); Stiefel-Muon/Skewon (arXiv:2608.06218) | Rotações ortogonais, Givens borboleta, subespaço principal e retração intrínseca |
| Energia / aprendizado | Parrondo, Horowitz & Sagawa (Nature Physics 11, 2015); Still et al. (PRL 109, 2012); Scellier & Bengio (Front. Comput. Neurosci. 2017); Energy-Based Transformers (arXiv:2507.02092); LeCun et al. (2006) | Energia livre de não-equilíbrio, eficiência preditiva, equilíbrio com perturbação e contraste |
| Categorias / feixes | Baez, Fritz & Leinster (arXiv:1106.1791); Cruttwell et al. (arXiv:2103.01931); Gavranovic et al. (arXiv:2402.15332); Smithe (arXiv:2109.04461, 2212.12538, 2306.17009); Schreiber & Waldorf (arXiv:0705.0452); Barbero et al. (arXiv:2206.08702); Grant & Wang (arXiv:2610.17117); Do Sheaf NNs Use Holonomy? (arXiv:2607.19514) | Funtor de perda de informação, lentes/`Para`, naturalidade, lentes bayesianas, transporte paralelo, Laplaciano de feixe e holonomia |
| Coerência / OPD | Seely (arXiv:2511.11092); OPD (arXiv:2609.26708); QAD (arXiv:2601.20088) | Energia livre em codificação preditiva, treino on-policy do estudante quantizado |
| Spin / `O(3)` | CGENN (arXiv:2305.11141); GATr (arXiv:2305.18415); revisão geométrica (arXiv:2610.30121) | Rotores `Spin(d)`, ação sanduíche e limites de escala |

O documento canônico, com as 78+ referências, os resultados completos e as figuras, é [`docs/plano-geometrico-revisado.md`](docs/plano-geometrico-revisado.md).

## Estrutura

```text
qualia-model/
├── README.md
├── docs/plano-geometrico-revisado.md      # plano canônico v5 + assets
├── figures/                               # 14 gráficos PNG/SVG da campanha
├── model/
│   ├── voltron-1.1-mini-clean-IQ4_XS.gguf # referência limpa (1,15 GB)
│   ├── voltron_m6_g32_packed.pt           # M6 2-trit congelado (826 MB)
│   └── voltron_qoft_l12_23_adapters.pt    # adaptador Butterfly v5 (0,89 MB)
└── trainer/
    ├── src/                               # 12 módulos núcleo (ternário, rotações, feixes, Triton)
    ├── voltron_src/                       # implementação LFM3 (HF)
    ├── scripts/                           # 24 scripts de PTQ, QAT, QOFT, avaliação e plots
    ├── cloud_job/                         # pacote OPD para Qualia Cloud + BudgetGuard
    ├── data/                              # WikiText-2, splits e caches BF16
    └── results/                           # 41 JSONs de baselines, ablações e auditoria
```

## Modelos e resultados

| Artefato | Regime | Tamanho | PPL (teste) | 24 tarefas | Energia |
| --- | --- | ---: | ---: | --- | ---: |
| `voltron-1.1-mini-clean-IQ4_XS.gguf` | GGUF IQ4_XS limpo | 1,15 GB | — | 22/24 (llama.cpp) | — |
| `voltron_m6_g32_packed.pt` | 2-trit PTQ (`M6`) | 826 MB | 59,93 | 20/24 estrito · 21/24 sem | 9.571 mJ/tok (RTX 3050) |
| `voltron_m6_g32_packed.pt` + adaptador | Butterfly QOFT v5 | 826 MB + 0,89 MB | **45,76** (L4) · 45,69 (local) | 20/24 estrito · 21/24 sem · 8/8 Python | **3.539 mJ/tok** (L4, Triton) |

O adaptador v5 é o **campeão Pareto**: menor PPL, melhor `val_KL` (0,2151), melhor coerência de feixe (`SO(64)` 0,0684 · `SO(32)` 0,0708 · `O3` 0,0664) e 14,75 tok/s na L4. O `Stiefel-Muon` (18,9 MB) tem a maior fidelidade distribucional (`test_KL` 0,2651, Top-1 72,9%), e o `Cayley-HESTIA` (826 MB) é a variante sem adaptador.

## Como reproduzir

```bash
cd trainer
python run_with_qualia_compat.py cloud_job/run_cloud_v5_opd_sheaf_qoft.py \
  --stages qoft_butterfly \
  --init_adapter ../model/voltron_qoft_l12_23_adapters.pt \
  --model_out_dir ../model \
  --cache_dir v5_cache \
  --results_dir results
```

O treino é retomável a partir do adaptador existente; `--lowmem_corpus` reconstrói o corpus OPD para GPUs de 4 GB. A avaliação usa a bateria determinística de 24 tarefas (`temp=0`), PPL/KL no WikiText-2 held-out e NVML para energia.

## Limitações explícitas

- **Categorias não são lei física:** a estrutura de funtores/lentes organiza a composição, mas não determina constantes, não resolve otimização não-convexa e não modela custo de hardware.
- **“Menos energia” não é aprendizado:** a energia elétrica só conta como ganho quando `D_KL` e as capacidades verificáveis são preservadas.
- **O ternário não é 1-trit:** 2 trits (9 níveis) mantêm a capacidade; 1-trit puro colapsa (4/24, PPL 309).
- **O ganho residual de hardware** exige um kernel nativo `BT2_0 + FWHT` no `llama.cpp`; o caminho atual em PyTorch/Triton ainda paga despacho por camada.
- **O IQ4_XS de 1,15 GB** continua mais rápido e com mais tarefas no llama.cpp (22/24); o campeão v5 ganha em PPL e coerência, não em throughput bruto.
