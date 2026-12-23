# PROGRESS.md — Estado Vivo da Campanha `qualia-model`

Estado persistente fora da janela de contexto (para retomada limpa por qualquer sessão nova sem depender do histórico de chat). Decisões estáveis e invariantes arquiteturais ficam em `MEMORY.md`.

## Concluído (`done`)

- **Campanha Voltron 1.1 Mini v1–v5:** `M6` (2-trit balanceado, `H_2048`, `g32`, GPTAQ, 826 MB, 20/24 estrito / 21/24 semântico, PPL 59,93) + adaptador campeão `Butterfly QOFT v5` (0,89 MB, PPL 45,76 na L4, `val_KL` 0,2151, `SO(32)` 0,0708, `O3` 0,0664, Triton 3.539 mJ/tok).
- **Auditoria de rigor v6 (`T01-T12`, 12/12 PASS):** 8 gaps teóricos (`G1-G8`) formalizados em `trainer/src/categorical_phase_hybrid.py` + 6 correções (`C1-C6`) aplicadas em `voltron_v5_geometric.py`, `voltron_geometric_qat.py`, `rotations_ternary.py` e `balanced_ternary_2trit.py`.
- **Extensão v7 (`T13-T18`, 6/6 PASS, 18/18 total):** 20/20 fontes lidas integralmente no original (incl. Manohar 2026 CC-BY e DSP SE Q#74147 API v2.3); validação numérica de `Spin(3)~=SU(2)->SO(3)` + Schur `O(3)`, cadeia XY quântica de Pauli vs. XY clássica `S^1`, cota de Tierno + spikes vs. digital (Manohar 2026), simulador ponto fixo bit-exato `int16` + ONN 16-estágios (`Abernot 2023`), Hodge discreto real nas 24 camadas do Voltron (`R-index` 0,4587) e benchmark `L17->L23` com `Lie-Muon C1+C6`.
- **Harness mecânico (`trainer/scripts/harness_gate.py`):** 6 gates com falha barulhenta (`exit 1`), `--self-test` falsificável e trace JSONL em `trainer/results/harness_trace.jsonl`.
- **Documentação:** `README.md` (mapa linear/não-linear dos 6 pilares + 20 fontes + limitações) e `docs/plano-geometrico-revisado.md` (Seções 1–8.5) sincronizados em UTF-8 estrito.

## Em andamento (`current`)

- Commit limpo e push para `https://github.com/Apollyon81/qualia-model` (`origin/main`) após `harness_gate.py` 100% verde.

## Decisões vivas (`decisions`)

- `README.md` público não contém tokens internos do Qualia (`[[claim:...]]`); esses tokens permanecem apenas em `docs/plano-geometrico-revisado.md`.
- Toda mudança em `trainer/src/` ou `README.md` só está pronta (`done_when`) após `python trainer/scripts/harness_gate.py` retornar `exit 0`.
- Regra de saída (Exits): se o mesmo erro ocorrer 2 vezes seguidas, parar o loop, anotar em `dead_ends` ou `blocked` abaixo e escalar com diagnóstico objetivo.

## Becos sem saída já descartados (`dead_ends`)

- Simplético puro (`G=0`) para memória (autovalores em `|lambda|=1`, falha em D-LinOSS); acumulador modular `S^1` sem potencial confinador (wrap-around inverte polaridade); Hard-STE acoplado a Cayley (viola lente RDC em 100% e colapsa EBM em 92,9%); 1-trit puro no Voltron (4/24, PPL 309); `lambda_ce=0.1` no QAT (overfit WikiText-2); `write_file` com caracteres não-ASCII diretos no Windows CP1252.

## Próximos passos verificáveis (`blocked` / `next`)

1. **Treino OPD-QOFT 24L na NVIDIA L4 com `lie_momentum=True` + Polar Tikhonov (C1+C6):** requer GPU Cloud L4 (~US$ 0,25) para testar ganho em `test_KL` sobre `0,2651`.
2. **Kernel nativo `BT2_0 + FWHT` no `llama.cpp` e síntese RTL ponto fixo:** requer toolchain C++/CUDA do `llama.cpp` ou FPGA física para medir throughput/W reais além da simulação `int16` (`T16`).
