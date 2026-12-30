# MEMORY.md — Decisões e Estado Canônico de `qualia-model`

Memória local persistente (0 schema MCP, indexada via `context-mode` CLI FTS5). Substitui nuvem de memória externa mantendo privacidade total e menor latência.

## Modelo e Checkpoints Ativos (`model/`)

- **Base quantizada congelada:** `model/voltron_m6_g32_packed.pt` (826,25 MB, `sha256=673093ac5be5777b...`) — Voltron 1.1 Mini (`Lfm3ForCausalLM`, 1,991B, 24 camadas híbridas), 2-trit balanceado (`3*q1 + q2`), Hadamard `H_2048`, `group_size=32`, GPTAQ assimétrico.
- **Adaptador campeão atual (v8 A100 24L, versionado no Git):** `model/voltron_v8_a100_champion_24l_adapter.pt` (2,24 MB, 144 tensores: Butterfly `op,w1,w3,w2` `block_size=64` + `PositiveOutputScale diag(s>0)`, `L0..L23`). Na NVIDIA A100 80 GB: **21/24 estrito** (+1 sobre BF16 `20/24`, 8/8 Python), test PPL **50,49** (< BF16 `51,90`), held-out KL **0,2491**, Top-1 **73,49%**, `SO(32) = 0,0633`, `O3 = 0,0596`, Triton `18,32 tok/s`, e `Margin-Gated FP32 lm_head` zerando 100% dos flips BF16.
- **GGUF limpo (referência externa local):** `model/voltron-1.1-mini-clean-IQ4_XS.gguf` (1.150,43 MB, 22/24 em `llama.cpp`).

## Regras Arquiteturais Confirmadas

- **Congelar sempre** os pesos `M6` e escalas `alpha_T` por padrão (mutar `alpha_T` sem guarda Half-Space MHE derruba código `21/24 -> 18/24`); manter `conv.conv` e `gate_proj` congelados e `lambda_ce=0.0` (Pure-KL / Variational Free Energy).
- **Ramos residuais e fronteira I/O (`v11–v11.4`):** aplicar `UnitaryPhaseLayerSO2` (`phase_op`/`phase_ffn`) e `HolonomicSU2GaugeLayer` (`holo_op`/`holo_ffn`) exclusivamente dentro dos ramos residuais antes da soma `h = h + ...`; restringir leitura quadrática `|Ux|^2` à fronteira I/O (`PhaseInterferenceIOBridge`).
- **Descartados (não repetir):** SmoothQuant `beta=0.5` antes de Hadamard W-only; `H_512+g128` (M5); GPTAQ em `w2=7680` com damping `0.01` (OOM); Cayley + Hard-STE em 2ª ordem; `lambda_ce=0.1`; `QOFT lr=1.5e-3`; fase no residual stream `h`; `|Ux|^2` interno; CAGrad sem normalização de escala.
- **Hardware local:** Windows 10/11, RTX 3050 Laptop 4 GB VRAM (~1,08 GiB utilizável/processo sob WDDM), 16 CPUs, 15,6 GB RAM.
- **Hardening formal `v11.7` (`trainer/src/formal_rigor_v117.py`, `49/49` PASS):** usar `--use_true_fisher_1sample` (estimador imparcial `O(1)` de Kunstner `1905.12558v3` Eq. 38) sempre que avaliar `eta_thermo` ou `Fisher NG` no 24L; `Nash-MTL` (`--mtl_method nash`) entrega invariância à escala exata com prova; próxima base quantizada (`M7`) deve aplicar Randomized Hadamard `S_U H_2048 S_V` (corta pico `mu_W` real do `M6` de `30,10` para `5,74`, `5,24x`).
- **Energia, Spin `l = 0..3+` e `CP^2` (`v11.8`, `trainer/src/spin_cp2_energy_runtime.py`, `55/55` PASS):** nunca aplicar quociente projetivo `CP^2` (`Z -> Z Z^dag / ||Z||^2`), degrau de Heaviside TPAM, `arccos(2x-1)` ou `SiLU` bruto em camadas ocultas (quebram paridade P1 / RDC / MHE); atuar internamente por ramos residuais com `CP2SU3KahlerLayer` (`SU(3) -> SO(6)`), `SpinTowerEquivariantLayer` (`l = 0..3`, `16 | 2048`, gate par suave) e `AKOrNEnergyRotationLayer` (`S^{N-1}`, `gamma = 0,1`, `Omega = J = 0` anti-sela `0*0`).
- **Plano canônico único:** `docs/plano-geometrico-revisado.md` (Seções 1–8.11); auditoria do stack Neon: `docs/auditoria-eficiencia-neon-5-links.md`.

## Perfil Windows Híbrido v2 (`C:\Users\Taiwue`)

- `ai-memory.exe` (`http://127.0.0.1:49374`) já reside nos hooks do usuário (`~/.gemini/config/hooks.json` e `~/.gemini/settings.json`): **preservar sempre ao mesclar configurações**.
- `graphify` real: `C:\Users\Taiwue\.local\bin\graphify.exe`; shims legados `@sentropic/graphify` desativados com backup `.legacy-sentropic.bak`.
- `fastsh` CLI compilado do `main` em `%LOCALAPPDATA%\fastsh\fastsh.exe` (UTF-8 + `FASTSH_FALLBACK_ENCODING=cp1252`).
