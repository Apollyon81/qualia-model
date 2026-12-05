# Qualia Model — Voltron 1.1 Mini Geométrico Ternário (Centralizado)

Todos os modelos, documentos, figuras, código de treino/avaliação, dados de calibração e resultados da campanha do **Voltron 1.1 Mini** (`Akahsizrr/voltron-1.1-mini`, `Lfm3ForCausalLM`, 1,991B) estão centralizados nesta pasta, sem cópias duplicadas na raiz do workspace.

## Estrutura de pastas

```text
qualia-model/
├── README.md                                       # Este guia
├── docs/                                           # Documento único de planejamento consolidado + .assets/
│   └── plano-geometrico-revisado.md                # Plano canônico v4 (E1/E2, 3 bancos, GGML BT2, 78+ links, QOFT + Feixe O(64))
├── model/                                          # Modelos finais + checkpoints de ablação
│   ├── voltron-1.1-mini-clean-IQ4_XS.gguf          # Referência limpa oficial GGUF IQ4_XS (1,15 GB)
│   ├── voltron_m6_g32_packed.pt                    # Campeão PTQ sem perda (M6 H_2048 + g32 + GPTAQ, 826 MB)
│   ├── voltron_qoft_l12_23_adapters.pt             # Adaptador QOFT SO(64) sobre M6 congelado (6,3 MB -> PPL 52,15)
│   ├── voltron_qat_purekl_cayley_hestia_packed.pt  # Campeão PPL/energia (Pure-KL + Cayley + HESTIA, 826 MB)
│   └── checkpoints_ablation/                       # 7 checkpoints intermediários das ablações (M5, BlockRec, E2E, etc.)
├── figures/                                        # Gráficos PNG/SVG e sidecars .qualia.json
└── trainer/                                        # Código, scripts, nuvem, dados e resultados
    ├── requirements.txt
    ├── src/                                        # 10 módulos Python núcleo + ggml_bt2_ref.h
    ├── voltron_src/                                # Implementação base LFM3 (HF)
    ├── scripts/                                    # 21 scripts de ternarização, QAT, QOFT, avaliação e plots
    ├── cloud_job/                                  # Pacote on-policy para Qualia Cloud + BudgetGuard + smoke_report
    ├── data/                                       # WikiText-2, splits de calibração e caches BF16 h_final
    └── results/                                    # 33 arquivos JSON (baselines, ablações, QAT, QOFT e auditoria de feixe)
```

## Comparativo dos modelos principais em `model/`

| Artefato | Regime | Tamanho | Held-out WikiText-2 PPL | 24 tarefas verificáveis (temp=0) | Energia NVML (RTX 3050) |
| --- | --- | --- | --- | --- | --- |
| `voltron-1.1-mini-clean-IQ4_XS.gguf` | GGUF `IQ4_XS` oficial limpo (referência) | 1,15 GB | — | 19/24 (79,2%) | — |
| `voltron_m6_g32_packed.pt` | Ternário 2-trit PTQ sem perda (`M6`) | 826,3 MB | 59,93 | **20/24 estrito (21/24 semântico, 0 regressões)** | 9.571 mJ/tok (-44,0% vs BF16) |
| `voltron_m6_g32_packed.pt` + `voltron_qoft_l12_23_adapters.pt` (**v4**) | **QOFT Cayley-Neumann `SO(64)` sobre `M6` congelado** | 826,3 + 6,3 MB | **52,15 (+0,37% vs BF16)** | **19/24 estrito (20/24 semântico, 8/8 Python, 0 regressões)** | 10.353 mJ/tok |
| `voltron_qat_purekl_cayley_hestia_packed.pt` | Ternário 2-trit QAT geométrico (`Pure-KL` + Cayley + HESTIA) | 826,3 MB | **49,50 (< BF16 51,96)** | 18/24 estrito (19/24 semântico) | **7.468 mJ/tok (-56,3% vs BF16)** |
