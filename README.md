# Qualia Model — Voltron 1.1 Mini Geométrico Ternário

Repositório canônico da ternarização geométrica do **Voltron 1.1 Mini** (`Akahsizrr/voltron-1.1-mini`, `Lfm3ForCausalLM`, 1,991B parâmetros) e da ponte formal que integra **ternário, rotação/spin, fase/holonomia, energia, aprendizagem e Teoria das Categorias** nos regimes **linear** e **não-linear**.

A ideia central em uma frase: **congelar a amplitude discreta (2 trits) e treinar apenas a geometria contínua (rotações, fase unitária e escala positiva)**, usando **energia** para guiar o custo do aprendizado e **Teoria das Categorias** para garantir que todas as 24 camadas componham sem quebrar simetrias.

---

## Os 6 pilares: o que são, como funcionam, para que servem e por quê

Cada pilar combina um lado **linear** (exato, reversível, preserva normas e ângulos) e um lado **não-linear** (discreto, curvo ou dissipativo, onde surgem memória, decisão e aprendizado):

| Pilar | O que é | Como funciona (linear + não-linear) | Para que serve | Por que é necessário |
| --- | --- | --- | --- | --- |
| **1. Ternário** | Pesos discretos em base-3 balanceada (2 trits: 9 níveis `{-4..+4}`). | **Linear:** produto na base Hadamard `H_2048`. **Não-linear:** grade 2-trit `3q1+q2` congelada + relaxação suave `C^inf` (HESTIA/Tequila). | Comprimir o modelo ~4x (3,98 GB -> 826 MB) reduzindo memória e energia. | 1-trit puro colapsa raciocínio (`4/24` tarefas); 2-trit mantém capacidade intacta (`20-21/24`) e preserva paridade de sinal. |
| **2. Rotação e Spin** | Transformações ortogonais `SO(d)` (`det = +1`) e escala positiva `diag(s>0)`. | **Linear:** isometrias `Butterfly SO(64)` + `Spin(3) ~= SU(2) -> SO(3)`. **Não-linear:** curvas na variedade `SO(b)` (Cayley/Lie) + reescala `diag(s>0)` (Li 2026). | Alinhar representações e reparar normas/valores singulares com apenas 2,24 MB de adaptadores. | Mutar pesos/escalas `alpha_T` destrói ângulos hiperesféricos (MHE) e derruba código (`21/24 -> 18/24`); `SO(d) + diag(s>0)` preserva ângulos a `10^-15`. |
| **3. Fase, OAM e Holonomia** | Ângulo de fase `SO(2)^k`, vórtices OAM e memória holonômica contínua. | **Linear:** fase unitária `SO(2)^k` nos ramos residuais + OAM vetorial gauge-invariante `L_z^inv = l + w*sigma`. **Não-linear:** unwrapping `R -> S^1`, PAT em fase discreta/SLM com inclinação irracional, leitura I/O por interferência (`PSI`, `H_1`) e holonomia contínua `SU(2)`. | Controlar coerência de fase, suportar hardware físico/SLM sem STE cego e trocar bits rígidos `Z_2` por portas otimizáveis. | Sem fase bem tratada há *wrap-around*, vazamento de gauge em OAM e perda de hardware; colocar `|Ux|^2` interno ou rotacionar o stream residual quebra P1, P2 e P6. |
| **4. Energia** | Potencial físico-informacional que governa estabilidade e custo de mudança. | **Linear:** oscilador conservativo (`G = 0`, limite de referência). **Não-linear:** dissipação D-LinOSS (`G > 0`), energia livre `F = E - T*H`, métrica de Fisher (`excess` vs. *housekeeping*) e limite discreto `Sigma*M >= W_1^2`. | Estabilizar a dinâmica, medir a eficiência termodinâmica real de cada passo (`eta_thermo`) e limitar custo elétrico (`mJ/tok`). | Sistemas com `G = 0` não apagam nem aprendem; medir só perda escalar esconde desperdício de passo (*housekeeping*) e colapso de entropia. |
| **5. Aprendizagem** | Regras de atualização que movem o modelo sem conflito entre objetivos. | **Linear:** projeção tangente em `so(b)` e contraste local de 1ª ordem. **Não-linear:** OPD Pure-KL, Scale-Invariant CAGrad `K=2`, Fisher Natural Gradient, PAT (`f_p` forward / `f_m` backward) e Margin-Gated FP32 `lm_head`. | Treinar tarefa + geometria em conjunto sem interferência destrutiva e decodificar sem erros numéricos BF16. | Soma linear de gradientes gera conflito `10:1`; Hard-STE quebra energia/fase; BF16 na cabeça gera 167–187 flips evitáveis em tokens de margem pequena. |
| **6. Categorias e Feixes** | Contrato estrutural que compõe as 24 camadas sem quebrar invariantes. | **Linear:** funtor `FinProb`, naturalidade `Rep(G)` e transporte paralelo em feixes `SO(k)`. **Não-linear:** lentes `Para`/RDC, Laplaciano de Feixe Normalizado `Delta_F` (espectro `[0, 2]`), Hodge discreto (`O3`, *R-index*) e sistemas híbridos Ames. | Conectar todos os pilares com composição diferenciável, Zenão-livre e detecção geométrica de torção entre camadas. | Sem feixes e lentes formais, a perda `KL` final pode cair enquanto camadas internas acumulam cisalhamento e holonomia (`O3`) quebrando generalização. |

### Como os 6 pilares se conectam (sem quebrar)

```text
  [1. Ternário] <---(linear: H_2048; não-linear: 2-trit + C^inf)----------> [2. Rotação & Spin]
        |                                                                          |
  (perda aditiva                                                           (SO(k), diag(s>0) &
   em FinProb)                                                              recobrimento R -> S^1)
        v                                                                          v
  [6. Categorias] <---(lentes Para/RDC + Delta_F + Hodge O3)-------------> [3. Fase, OAM & Holon.]
        ^                                                                          |
  (composição sem                                                          (dissipação G > 0
   conflito)                                                                estabiliza fase)
        |                                                                          v
  [5. Aprendizagem] <---(F = E - T*H, Fisher NG, PAT, CAGrad)------------> [4. Energia]
```

**4 regras práticas do ciclo:**
1. **Caminho linear (preservação):** `1 -> 2 -> 3 -> 6` preserva normas, paridade de sinal, ângulos hiperesféricos (MHE) e transporte paralelo (`H_2048`, `SO(64)`, `diag(s>0)`, `phase_op/phase_ffn` nos ramos residuais e `Delta_F`).
2. **Caminho não-linear (capacidade):** `1 -> 4 -> 5` converte decisões discretas (2-trit / SLM) e dissipação (`G > 0`, `F = E - T*H`) em aprendizado estável (`OPD + CAGrad + PAT + Fisher NG`) sem Hard-STE.
3. **Alças de segurança:** `4 <-> 5` (Ito–Dechant + Amari medem desperdício de passo); `6 <-> 2,3` (`Delta_F` e holonomia `O3` capturam torção entre camadas); `1 <-> 2,3` (manter `M6` congelado, `phase_op/phase_ffn` nos ramos residuais e leitura quadrática `|Ux|^2` apenas na fronteira I/O evita quebra dos pilares).
4. **Distinções rigorosas:** no LLM (`d=2048`), "spin" é `SO(d)` (distinto de `Spin(3) ~= SU(2)` em `O(3)` e da cadeia XY quântica); `pi_1(SO(d)) = Z_2` para todo `d >= 3` (a contração de laços sem degenerescência ocorre ao ampliar o espaço de parâmetros/estados `CP^{n-1}`/`SU(N)`); `W_2` (velocidade epistêmica) difere da métrica de Fisher `g`; e `mJ/tok` difere de `D_KL`.

---

## Resultados empíricos e validação

### Campanha Voltron 1.1 Mini (A100 80 GB, L4 24 GB e RTX 3050 4 GB)

| Artefato | Regime | Tamanho | PPL (teste) | 24 tarefas (`temp=0`) | Coerência / Energia |
| --- | --- | ---: | ---: | --- | --- |
| `voltron-1.1-mini-clean-IQ4_XS.gguf` | GGUF IQ4_XS limpo | 1,15 GB | — | 22/24 (`llama.cpp`) | Referência externa |
| `Akahsizrr/voltron-1.1-mini` (BF16 limpo) | Professor BF16 | 3,98 GB | 51,90 | 20/24 estrito · 21/24 sem · 8/8 Py | Referência (`KL = 0,0015`) |
| `voltron_m6_g32_packed.pt` | 2-trit PTQ (`M6`, `H_2048`, `g32`) | 826 MB | 59,93 | 20/24 estrito · 21/24 sem · 8/8 Py | `SO(32)` 0,0732 · 9.571 mJ/tok (3050) |
| `M6` + `Butterfly QOFT v5` (L4) | Butterfly 24L (`op,w1,w3`) + `L_sheaf` | 826 MB + 0,89 MB | **45,76** (L4) | 20/24 estrito · 21/24 sem · 8/8 Py | `SO(32)` 0,0675 · `O3` 0,0615 · **3.539 mJ/tok** (L4 Triton, 14,75 tok/s) |
| **`M6` + `voltron_v8_a100_champion_24l_adapter.pt`** | **v8 A100 24L (`op,w1,w3,w2` + `diag(s>0)` + `CAGrad K=2` + `OPQSpec`, `M6` congelado)** | 826 MB + **2,24 MB** | **50,49** (< BF16) | **21/24 estrito** (+1 vs. BF16, 0 perdas, **8/8 Py**) | **`KL` 0,2491** · **Top-1 73,49%** · **`SO(32)` 0,0633** · **`O3` 0,0596** · **18,32 tok/s** (A100 Triton) |
| v8 Ablação `+Norms/ShortConv` (`alpha_T` congelado) | 24L + 48 RMSNorms + 18 ShortConv (1,38M) | 826 MB + 2,24 MB | 50,35 | 20/24 Margin-Gated · 8/8 Py | Recorde feixe: **`SO(32)` 0,0583** · **`O3` 0,0562** |
| v8 Integral `+45,81M alpha_T` mutado | 47,19M params (muta escalas 2-trit) | 826 MB + 2,24 MB | 49,82 | 18/24 estrito · 6/8 Py | Menor `KL` (**0,2270**) e Top-1 (**74,34%**), mas degrada código e `O3` (0,0690) |

- **Margin-Gated FP32 `lm_head` (`tau = 0,25`):** eliminou **100% dos flips aritméticos BF16** no WikiText-2 held-out em todas as 4 corridas A100 (`167–187 -> 0`). As únicas 3 falhas do campeão `21/24` são exatamente as 3 falhas do próprio professor BF16 (`20/24`).

### Suíte de rigor formal v6 + v7 + v8 + v9 + v10 + v11.2 + v11.7 + v11.8 (**55/55 testes falsificáveis aprovados**)

- **v6 (`T01–T12`, 12/12 PASS):** D-LinOSS IMEX (`dt_k` variável, `E_f/E_0: 0,985 -> 0,0003`); Ames elimina *wrap-around* (`2 -> 0`) e *chattering* (`3 -> 1`); POCS 3-bit (`-91,0%` erro L2) + DPLL Tipo III (`0,0319 rad`); Hodge (`6,99e-17`) + contraexemplo OAM; Epistemic Speed Limit (`1,03e-6`); EBM (`-77,6%` `W_ex`); EqProp (`9,18e-9`); polar Tikhonov **C1** (`479.000x`); lente `Para`/RDC **C2** (`7,12e-9`); HESTIA **C4** (`-59,7%`); Lloyd-Max **C5**; Lie-Muon **C6**.
- **v7 (`T13–T18`, 6/6 PASS):** recobrimento `Spin(3) ~= SU(2) -> SO(3)` (`3,4e-16`) e Schur `O(3)` (`1,9e-16`); cadeia XY quântica de Pauli (`2,8e-14`); cota de Tierno de Manohar 2026 (`-26,2%`, `130,1x`/`3,72x` sobre spikes); ponto fixo `int16` bit-exato (D-LinOSS, Ames, ONN 5-bit); Voltron 24L real (Hodge `7,0e-17`, `O2/O3` `3,8x` menores em 2-trit, Lie-Muon `L17->L23`).
- **v8 (`T19–T23`, 5/5 PASS):** Li 2026 `diag(s>0)` preserva ângulos a `1,7e-15` e corta erro espectral (`-74,1%`); Scale-Invariant CAGrad `K=2` corta conflito (`-70,2%`); `Margin-Gated FP32` zera flips (`46 -> 0`); dry-run 24L + gate conjunto.
- **v9 (`T24–T28`, 5/5 PASS):** Ito–Dechant (`ortho 1,9e-7`) + True Fisher NG Amari (`eta_thermo 0,432 -> 0,840`, *housekeeping* `40,9% -> 0,0%`); Vu–Saito discreto `Sigma*M >= W_1^2`; guarda angular MHE (`140.000x` separação); feixe Dirichlet ortogonal Bodnar (`-80,3%` `SO(32)`, `-22,9%` `O3`).
- **v10 (`T29–T33`, 5/5 PASS):** Half-Space MHE diferenciável (`arXiv:1805.09298v4`, corta deriva angular de `alpha_T` em **`-51,6%`**); Laplaciano Normalizado `Delta_F = D^{-1/2} L_F D^{-1/2}` (Bodnar Def. 2, simetria `0,0`, espectro `[-8,9e-16, 2,0000]` nos 8 checkpoints densos); contrato 24L sem quebra + wiring A100.
- **v11.2 (`T34–T43`, 10/10 PASS):** Rayleigh–Sommerfeld + PAT 4-bit não-linear ruidoso (**`-94,9%`** MSE vs. *in silico*, `ortho = 4,2e-16`) + SLM irracional (**`41,8x`**) + PDNN 5 tarefas (`min_corr = 0,919`); PSI 30 dB + Zernike ordem 6 (`0,0288 rad`), QPI *wrapping* (`0,909`), 2D `H_1` misto via Adam (`0,0332 rad`); gauge `A -> A + grad(chi)` (`1,351 -> 4,4e-16`), lei `R(z)` em 5 planos (`6,4e-9`) e catástrofe `N=4>6>12`; homotopia 4D `gap = 2,00` + 3 portas `SU(2)` sob QGL (`0,999999`, fragilidade `0,0936`); treino real 25 passos 24L (`-85,7%` perda, 0 quebra); prova dupla de segurança (`|Ux|^2` bloqueado + ramos residuais `6,8x` mais seguros); e treino PAT real em pesos **M6 `D=2048`** (`step0 = 0`, `-16,6%` em 5 passos, `M6_delta = 0`, `reload = 0`).

- **v11.7 (`T44–T49`, 6/6 PASS):** True Fisher 1-amostra imparcial `O(1)` (`0,0541` vs. `0,5087` Empirical Fisher e `0,6151` `|g|`) + anisotropia SGD (`0,7085` vs. `0,0868`); `Nash-MTL` exato (`res 1,1e-15`, `cos = 1,0`, `-53,9%` em `f2` vs. `-33,6%` `CAGrad-SI`); Laplaciano de Feixe 2-hop graus exatos (`[-0,0, 1,780]`, plano `dim H^0 = 8` vs. torcido `0`) + `so_matrix_log` (`1,85e-16` vs. `22,3%` `skew`); plaquetas Wilczek–Zee `SU(2)` QGL `LHS <= RHS` (`20/20`, gauge `4,0e-15`); auditoria QuIP# em **25 matrizes reais M6** (`RHT` corta pico `mu_W` de `30,10 -> 5,74`, **`5,24x`**, gap *rate-distortion* `+3,96 dB`); MHE Monte Carlo (`95,02%` vs. `3,12%` `linspace`) + `BOFT n_factors=2` (`4,18x` menor MSE) + dry-run 24L `nash + true_fisher` (`reload = 0,0`).
- **v11.8 (`T50–T55`, 6/6 PASS):** contraprovas negativas comprovando conflitos reais de TPAM (`grad = 0`, apaga escala `5x`), Kuramoto `arccos` (`paridade = 5,28`), `SiLU`/não-Schur (`0,153` / `1,35`) e quociente `CP^2` interno (`paridade = 1,0`, bloqueado); `AKOrNEnergyRotationLayer` em `S^{N-1}` (`paridade = 0,0`, `ortho = 9,4e-16`, `12/12` passos monotônicos de Lyapunov `-9,86`, anti-sela `0*0`); `SpinTowerEquivariantLayer` `l = 0, 1, 2, 3` (`16 | 2048`, Wigner-D `hom = 4,4e-16`, gate par `eq = 7,2e-8`, energia cúbica spin-1 x spin-2 `inv = 2,5e-16`, sep `1,2247`); `CP2SU3KahlerLayer` `SU(3) -> SO(6)` em `D = 2048` (`ortho = 4,0e-15`, `d_FS = 3,3e-16`, QGT gauge `9,4e-16`, Veronese `2s = {1, 2, 3, 4}`); treino real `M6 D = 2048` (`-16,23%`, `M6_delta = 0`, `ortho = 2,8e-15`) e dry-run 24L completo (`576` tensores, `reload = 0,0`, campeão `144` intacto).
---

## Fontes formais validadas (auditadas no texto integral)

| Eixo / Versão | Fontes primárias verificadas | Contribuição comprovada ao projeto |
| --- | --- | --- |
| **Ternário, Rotação, Spin e Categorias (`v1–v5`)** | GPTAQ (`2504.02692`); PT²-LLM (`2510.03267`); HESTIA (`2601.20745`); Tequila (`2509.23809`); QOFT/OFTv2 (`2506.19847`); ButterflyQuant (`2509.09679`); PSOFT (`2505.11235`); Stiefel-Muon (`2608.06218`); CGENN (`2305.11141`); GATr (`2305.18415`); Baez–Fritz–Leinster (`1106.1791`); Cruttwell (`2103.01931`); Gavranović (`2402.15332`); Smithe (`2109.04461`, `2212.12538`, `2306.17009`); Barbero (`2206.08702`); Holonomy (`2607.19514`); Seely (`2511.11092`); OPD (`2609.26708`); QAD (`2601.20088`) | Grade 2-trit `H_2048`, adaptadores `Butterfly SO(64)`, recobrimento `Spin(3)`, lentes `Para`/RDC, feixes `SO(k)`, holonomia `O3` e destilação on-policy |
| **Osciladores, Energia, Híbridos e Fase (`v6–v7`)** | D-LinOSS (`2505.12171v2`); Manohar (*Phil. Trans. R. Soc. A* 2026); Abernot ONN (*Front. Neurosci.* 2023); EqProp (`1602.05179v5`, `2508.14081v1`); Epistemic Speed Limit (`2601.17607v2`); Minimal-Dissipation EBM (`2510.03137v1`); Quantum XY (`2512.23248v2`); Ames (2006); Culbertson (`1911.01267v2`); RPU (`2002.05832`); Sato POCS (DAFx-12); Quatieri & Oppenheim (1981); Stanford EE371 (2001) | Estabilidade IMEX `G > 0`, cota de Tierno e aritmética `int16`, separação `W_2` vs. Fisher e XY quântico vs. clássico, sistemas híbridos Zenão-livres e recuperação de fase 3-bit |
| **PEFT Categórico, Conflito e Decodificação (`v8`)** | Xiaoyu Li et al. (`2610.12728`); Bo Liu et al. CAGrad (`2110.14048v2`); Du et al. (`2609.26621v1`); Ma et al. OPQSpec (`2612.16478v1`) | `diag(s>0)` preservando ângulos e reparando espectro (`-74,1%`), Scale-Invariant CAGrad `K=2` (`-70,2%`), `Margin-Gated FP32 lm_head` (0 flips BF16) e OPQSpec cosseno |
| **Pontes Termodinâmica, MHE e Feixes (`v9–v10`)** | Ito et al. (`2512.22890v1`, `2209.00527v9`); Amari, Karakida & Oizumi (`1808.07172v1`); Vu & Saito (*PRX* **13**:011013, `2206.02684`); Weiyang Liu et al. Half-Space MHE (`1805.09298v4`); Bodnar et al. (`2202.04579` Def. 2) | Decomposição pitagórica *excess/housekeeping*, True Fisher NG, limite discreto `Sigma*M >= W_1^2`, guarda diferenciável Half-Space MHE (`-51,6%` deriva) e `Delta_F = D^{-1/2} L_F D^{-1/2}` (espectro `[0, 2]`) |
| **Fase Difrativa, SLM, PAT e Leitura I/O (`v11`)** | Huang et al. (`2212.09975`); Tian et al. PDNN (`2601.17742`); Mengu & Ozcan QPI (`2201.08964`); Qiu et al. DON (`2212.11278v3`); Bhattacharya, Petz & Tutsch PSI/SLM (`2506.10602`); Harrison et al. Irrational Slopes (`2211.10311`); Wright et al. PAT (*Nature* 2022, `2104.13386`); Razo-López et al. Spatiotemporal (`2608.26445v1`) | `UnitaryPhaseLayerSO2` nos ramos residuais (`phase_op`/`phase_ffn`), ganho `41,8x` por inclinação irracional, PAT com gêmeo calibrado (`-94,9%` MSE), PDNN 5 tarefas, PSI + Zernike ordem 6, QPI *wrapping*, 2D `H_1` por intensidade e detecção balanceada |
| **OAM Vetorial e Transição `Z_2 ->` Holonomia Contínua (`v11`)** | Maliutina et al. (`2610.40523v1`); Bahl et al. *R-index* (`2508.12973v1`); Liu et al. Catastrophe (`2402.08167v1`); Zanardi & Rasetti (`quant-ph/9904011`); `1212.1782v1`; Zhang–Sjöqvist–Tong (*Phys. Rep.* 2023, `2110.03602`); Liang–Xue (`2306.16667`); Impens & Guéry-Odelin QGL (`2605.28754v1`); Paolo Zanardi (`2609.28662`) | OAM vetorial gauge-invariante (`4,4e-16`), lei `R(z)` (`6,4e-9`), catástrofe `N=4>6>12`, homotopia 4D `gap = 2,00` (`F=0 -> I`), limite QGL `||log_min U||_HS <= int ||F||_HS dS` e tradeoff rigidez `Z_2` vs. portas `SU(2)` otimizáveis (`0,999999`) |
| **Hardening Formal dos 6 Pilares (`v11.7`, 25 fontes canônicas)** | Kunstner (`1905.12558v3`); Martens (`1412.1193`); Chaudhari–Soatto (`1710.11029v2`); Wolpert (`1905.05669`); Seifert (`1205.4176`); Navon `Nash-MTL` (`2202.01017v2`); Yu `PCGrad` (`2001.06782v4`); Momeni (`2304.12925`); Hansen & Ghrist (`1808.01513v2`, `1908.05372`); Singer & Wu (`1102.0075`); Cockett `RDC` (`1910.07065v1`); Bolte–Pauwels (`2202.13744`); Simon (`PRL 51:2167`, 1983); Berry (`1984`); Wilczek–Zee (`PRL 52:2111`, 1984); Arjovsky (`1511.06464`); Trabelsi (`1705.09792`); Chee `QuIP` (`2307.13304`); Tseng `QuIP#`/`QTIP` (`2402.04396`, `2406.11235`); Ashkboos `QuaRot` (`2404.00456`); Lybrand–Saab (`2010.15979`); Edelman (`physics/9806030`); Qiu `OFT` (`2306.07280`); Liu `BOFT` (`2311.06243v2`) | True Fisher 1-amostra, anisotropia SGD, `Nash-MTL`/`PCGrad`, feixe 2-hop `H^1 != 0` + `so_matrix_log`, QGL completo `LHS <= RHS`, auditoria QuIP# RHT (`5,24x` no M6 real), MHE Monte Carlo e `BOFT` multi-fator |
| **Energia, Rotação, Spin `l = 0..3+` e `CP^2` (`v11.8`, 8 fontes primárias)** | Frady & Sommer TPAM (*PNAS* 2019, `PMC6731666` / `1901.07718`); Acker et al. Wien-Bridge (`2512.14869v2`); Batzner et al. NequIP (*Nat. Commun.* `s41467-022-29939-5` / `2101.03164`); Miyato et al. AKOrN (*ICLR 2025*, `2410.13821v1`); Geiger & Smidt `e3nn` (`2207.09453v1`); Brody & Hughston (`quant-ph/9906086`); `CP^2` Fubini–Study (`2411.09521v3`); QGT (`1012.1337`) | Contraprovas de conflito (TPAM, `arccos`, `SiLU`/não-Schur, quociente `CP^2` interno), `AKOrNEnergyRotationLayer` (`S^{N-1}` Lyapunov), `SpinTowerEquivariantLayer` (`l = 0..3`, `16 | 2048`, energia cúbica `1 x 2 x 1 -> 0`) e `CP2SU3KahlerLayer` (`SU(3) -> SO(6)`, `d_FS`, QGT e Veronese `2s`) |

O registro técnico completo com todas as derivações, matrizes de não-quebra e figuras está em [`docs/plano-geometrico-revisado.md`](docs/plano-geometrico-revisado.md) (Seções 1–8.11).

---

## Estrutura do repositório

```text
qualia-model/
├── README.md
├── AGENTS.md                                # contrato, mapa, paredes e 3 exits (Harness Engineering)
├── PROGRESS.md                              # estado vivo fora da janela de contexto
├── docs/plano-geometrico-revisado.md        # plano canônico v5-v11.8 (Seções 1-8.11)
├── figures/                                 # gráficos PNG/SVG da campanha (v5, v6, v7 e v8 A100)
├── model/                                   # voltron_v8_a100_champion_24l_adapter.pt (2,24 MB versionado); base M6 (826 MB) local
└── trainer/
    ├── src/
    │   ├── balanced_ternary_2trit.py        # 2-trit Base-9 + escala adaptativa Lloyd-Max (C5)
    │   ├── rotations_ternary.py             # H_2048, rotações trimodais HESTIA C^inf (C4)
    │   ├── voltron_geometric_qat.py         # Cayley + HESTIA + Tequila C^inf Boltzmann (C2)
    │   ├── voltron_v5_geometric.py          # C1/C3/C6, PosScale, CAGrad, MarginGate, ThermoTracker, FisherNG, Half-Space MHE, Delta_F, UnitaryPhaseLayerSO2 (PAT+SLM)
    │   ├── phase_holonomy_runtime.py        # HolonomicSU2GaugeLayer (SU(2)->SO(4)+QGL), OrthogonalOAMModeBank 7D, GaugeInvariantVectorOAMMonitor, PhaseInterferenceIOBridge
    │   ├── formal_rigor_v117.py             # hardening v11.7: True Fisher 1-sample, SGD anisotropy, Nash-MTL/PCGrad, 2-hop H^1 + so_matrix_log, plaquette QGL, QuIP# RHT
    │   ├── spin_cp2_energy_runtime.py       # runtime v11.8: AKOrNEnergyRotationLayer (S^{N-1}), SpinTowerEquivariantLayer (l=0..3, 16|2048), CP2SU3KahlerLayer (SU(3)->SO(6))
    │   └── categorical_phase_hybrid.py      # verificadores formais v6-v11.7 (D-LinOSS, Ames, OAM gauge-invariante, PSI/H1, QGL Z2->SU(2), não-quebra 24L)
    ├── scripts/
    │   ├── validate_unified_rigor_v6.py            # T01-T12 (12/12 PASS)
    │   ├── validate_spin_and_limitations_v7.py     # T13-T18 (6/6 PASS)
    │   ├── validate_v8_peft_cagrad_margin.py       # T19-T23 (5/5 PASS)
    │   ├── validate_v9_pillar_bridges.py           # T24-T28 (5/5 PASS)
    │   ├── validate_v10_source_audit_nonbreaking.py # T29-T33 (5/5 PASS)
    │   ├── validate_v11_phase_holonomy_pat.py      # T34-T43 (10/10 PASS, M6 D=2048 + phase_holonomy_runtime.py + regressões BF16/reload)
    │   ├── validate_v117_formal_hardening.py       # T44-T49 (6/6 PASS, True Fisher, Nash-MTL, 2-hop H^1, QGL plaquetas, QuIP# M6 real, MHE MC/BOFT)
    │   ├── validate_v118_spin_cp2_energy.py        # T50-T55 (6/6 PASS, contraprovas conflitos, AKOrN, SpinTower l=0..3, CP^2 SU(3), M6 D=2048 + 24L prod)
    │   └── harness_gate.py                         # gate mecânico (6 gates, 55/55 testes, self-test, trace JSONL)
    ├── cloud_job/
    │   ├── run_cloud_v5_opd_sheaf_qoft.py          # campanha v5 L4
    │   ├── run_cloud_v8_cagrad_margin_24l.py       # treino 24L CPU/GPU (diag(s>0)+CAGrad+FisherNG+UnitaryPhase PAT)
    │   └── run_a100_v8_integral_24l.py             # treino integral 24L A100 (+ThermoTracker, Half-Space MHE, Delta_F denso, UnitaryPhase PAT)
    └── results/                                    # JSONs de baselines, ablações, rigor v6-v11.2 e campanha A100
```

---

## Como reproduzir

### 1. Validação completa de rigor formal v6–v11.8 (**55/55 testes**, CPU/GPU)

```bash
python trainer/scripts/harness_gate.py               # 6 gates + v6..v11.8 = 55/55 PASS
python trainer/scripts/harness_gate.py --self-test   # prova que os sensores falham alto (exit 1)
python trainer/cloud_job/run_cloud_v8_cagrad_margin_24l.py --dry_run  # smoke 24L + save/reload PAT+SU(2) (< 2 s)
python trainer/scripts/infer_voltron_ternary.py --dry_run             # smoke inferência M6 + adaptador + Margin-Gated FP32
```

### 2. Treino 24 camadas completo em CPU ou GPU (`v8–v11.8`)

```bash
cd trainer
python run_with_qualia_compat.py cloud_job/run_cloud_v8_cagrad_margin_24l.py \
  --device cuda --m6_ckpt ../model/voltron_m6_g32_packed.pt \
  --init_adapter ../model/voltron_v8_a100_champion_24l_adapter.pt \
  --use_positive_output_scale --use_fisher_ng --use_true_fisher_1sample --mtl_method nash --lambda_cos 0.30 \
  --use_unitary_phase --phase_bits 4 --phase_subpixels 16 --use_holonomic_su2 \
  --use_spin_tower --spin_l_max 3 --use_cp2_su3 --use_akorn_energy \
  --epochs 2 --lr 6e-4 --grad_accum 4 \
  --save_adapter ../model/voltron_v11_24l_adapter.pt
```

*(Para rodar em CPU, use `--device cpu --threads 32 --cpu_dtype float32`. Omita `--use_unitary_phase` para reproduzir exatamente o campeão `2,24 MB`.)*

---

## Limitações abertas e próximo passo verificável

1. **Cruzar `>= 22/24` estrito em treino completo A100 com a pilha `v9–v11.2`:** o campeão atual (`21/24`) já supera o professor BF16 (`20/24`), errando apenas as 3 tarefas que o próprio professor erra; o próximo ganho requer combinar a pilha `v9–v11.2` (`Delta_F` denso, `Fisher NG`, `phase_op/phase_ffn` PAT) com professor mais forte ou RLVR com verificadores externos.
2. **Síntese RTL e kernel nativo `BT2_0 + FWHT` em `llama.cpp` (referência pendente: BitNet.cpp `arXiv:2502.11880v1` / T-MAC LUT AVX2):** `T16` validou estabilidade `int16`, mas falta implementação C++/CUDA nativa no `llama.cpp`.
3. **Fronteiras estruturais:** Teoria das Categorias garante composição e invariantes, mas não torna otimização não-convexa trivial; 1-trit puro segue abaixo do piso de capacidade (`4/24`); leitura quadrática `|Ux|^2` permanece restrita à fronteira I/O (`T39`); e modelos quânticos/fotônicos exigem substrato físico dedicado.
