# PROGRESS.md — Estado Vivo da Campanha `qualia-model`

Estado persistente fora da janela de contexto (para retomada limpa por qualquer sessão nova sem depender do histórico de chat). Decisões estáveis e invariantes arquiteturais ficam em `MEMORY.md`.

## Concluído (`done`)

- **Campanha Voltron 1.1 Mini v1–v5:** `M6` (2-trit balanceado, `H_2048`, `g32`, GPTAQ, 826 MB, 20/24 estrito / 21/24 semântico, PPL 59,93) + adaptador campeão `Butterfly QOFT v5` (0,89 MB, PPL 45,76 na L4, `val_KL` 0,2151, `SO(32)` 0,0708, `O3` 0,0664, Triton 3.539 mJ/tok).
- **Auditoria de rigor v6 (`T01-T12`, 12/12 PASS):** 8 gaps teóricos (`G1-G8`) formalizados em `trainer/src/categorical_phase_hybrid.py` + 6 correções (`C1-C6`) aplicadas em `voltron_v5_geometric.py`, `voltron_geometric_qat.py`, `rotations_ternary.py` e `balanced_ternary_2trit.py`.
- **Extensão v7 (`T13-T18`, 6/6 PASS):** 20/20 fontes lidas integralmente no original; `Spin(3)~=SU(2)->SO(3)` + Schur `O(3)`, cadeia XY quântica vs. XY clássica `S^1`, cota de Tierno + Manohar (2026), ponto fixo `int16` + ONN 16-estágios (`Abernot 2023`), Hodge discreto real nas 24 camadas do Voltron (`R-index` 0,4587) e benchmark `L17->L23` com `Lie-Muon C1+C6`.
- **Extensão v8 (`T19-T23`, 5/5 PASS, 23/23 total):** validados e implementados `PositiveOutputScale` (`diag(s>0)`, Xiaoyu Li et al. 2026 `arXiv:2610.12728`, `-74,1%` erro espectral e `1,7e-15` preservação angular), **Scale-Invariant CAGrad `K=2`** (`arXiv:2110.14048v2`, `-70,2%` em `f2`), **Margin-Gated FP32 `lm_head`** (`arXiv:2609.26621v1`, `46 -> 0` flips em `12,1%` dos tokens) e **OPQSpec Cosine+KL** (`arXiv:2612.16478v1`), empacotados no job 24L pronto para Qualia Cloud CPU/GPU (`trainer/cloud_job/run_cloud_v8_cagrad_margin_24l.py`).
- **Harness mecânico (`trainer/scripts/harness_gate.py`):** 6 gates com falha barulhenta (`exit 1`), `--self-test` 4/4, `23/23` testes (`v6+v7+v8`) e trace JSONL em `trainer/results/harness_trace.jsonl`.

## Em andamento (`current`)

- Pronto para o usuário disparar o treino completo de 24 camadas no plano de CPU do Qualia Cloud com `trainer/cloud_job/run_cloud_v8_cagrad_margin_24l.py` (repositório local e GitHub `Apollyon81/qualia-model` 100% alinhados).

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
