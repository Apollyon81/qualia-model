# MEMORY.md — Decisões e Estado Canônico de `qualia-model`

Memória local persistente (0 schema MCP, indexada via `context-mode` CLI FTS5). Substitui nuvem de memória externa mantendo privacidade total e menor latência.

## Modelo e Checkpoints Ativos (`model/`)

- **Base quantizada congelada:** `model/voltron_m6_g32_packed.pt` (826,25 MB, `sha256=673093ac5be5777b...`) — Voltron 1.1 Mini (`Lfm3ForCausalLM`, 1,991B, 24 camadas híbridas), 2-trit balanceado (`3*q1 + q2`), Hadamard `H_2048`, `group_size=32`, GPTAQ assimétrico.
- **Adaptador campeão v5 instalado:** `model/voltron_qoft_l12_23_adapters.pt` (0,91 MB, `sha256=9015c554fe60b845...`, origem `voltron_v5_opd_sheaf_butterfly_qoft_24l.pt`) — 72 tensores Butterfly Givens (`block_size=64`, `L0..L23`). Na NVIDIA L4 (24 GB): test PPL 45,76 (vs BF16 51,90), Val KL 0,2151, 20/24 estrito / 21/24 semântico (8/8 Python), Triton 3.539 mJ/tok (-60,7% vs M6 T-MAC).
- **Backup/arquivo morto:** `model_archive_20261204_125808/` (contém adaptador v4 de 6,30 MB, QAT e ablações).
- **GGUF limpo:** `model/voltron-1.1-mini-clean-IQ4_XS.gguf` (1.150,43 MB).

## Regras Arquiteturais Confirmadas

- **Congelar sempre** `conv.conv` e `gate_proj` em QAT/QOFT; usar `lambda_ce=0.0` (Pure-KL / Variational Free Energy) para não sobreajustar WikiText-2.
- **Descartados (não repetir):** SmoothQuant `beta=0.5` antes de Hadamard W-only; `H_512+g128` (M5); GPTAQ em `w2=7680` com damping `0.01` (OOM); Cayley + Hard-STE em 2a ordem; `lambda_ce=0.1`; `QOFT lr=1.5e-3`.
- **Hardware local:** Windows 10/11, RTX 3050 Laptop 4 GB VRAM (~1,08 GiB utilizável/processo sob WDDM), 16 CPUs, 15,6 GB RAM.
- **Plano canônico único:** `docs/plano-geometrico-revisado.md`; auditoria do stack Neon: `docs/auditoria-eficiencia-neon-5-links.md`.

## Perfil Windows Híbrido v2 (`C:\Users\Taiwue`)

- `ai-memory.exe` (`http://127.0.0.1:49374`) já reside nos hooks do usuário (`~/.gemini/config/hooks.json` e `~/.gemini/settings.json`): **preservar sempre ao mesclar configurações**.
- `graphify` real: `C:\Users\Taiwue\.local\bin\graphify.exe` (`graphifyy 0.9.107`); shims legados `@sentropic/graphify` em `AppData\Roaming\npm` desativados com backup `.legacy-sentropic.bak`.
- `fastsh` CLI compilado do `main` em `%LOCALAPPDATA%\fastsh\fastsh.exe` (UTF-8 + `FASTSH_FALLBACK_ENCODING=cp1252`).
