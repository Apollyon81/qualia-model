# AGENTS.md — qualia-model (Plano Híbrido v2 · Harness Engineering · Windows)

Mapa curto e contrato operacional de baixa latência e alta confiabilidade para agentes trabalhando neste repositório.

## 1. Mapa do Repositório (carregue detalhes sob demanda)

- **Visão pública (GitHub):** `README.md` (mapa linear/não-linear dos 6 pilares, resultados e fontes — **sem** tokens internos).
- **Estado vivo entre sessões:** `PROGRESS.md` (`done`, `current`, `decisions`, `dead_ends`, `next`).
- **Invariantes estáveis e checkpoints:** `MEMORY.md` (caminhos, hashes, hardware local e descartados).
- **Plano técnico canônico:** `docs/plano-geometrico-revisado.md` (Seções 1–8.9).
- **Código-fonte geométrico:** `trainer/src/` (`voltron_v5_geometric.py`, `phase_holonomy_runtime.py`, `voltron_geometric_qat.py`, `rotations_ternary.py`, `balanced_ternary_2trit.py`, `categorical_phase_hybrid.py`).
- **Treino 24L e inferência:** `trainer/cloud_job/run_a100_v8_integral_24l.py`, `trainer/cloud_job/run_cloud_v8_cagrad_margin_24l.py` e `trainer/scripts/infer_voltron_ternary.py`.
- **Sensores / validação mecânica:** `trainer/scripts/harness_gate.py` (6 gates: UTF-8, higiene `README`, zero temporários, parede `M6`, invariantes `C1–C6` + símbolos `v6–v11`, e suítes `v6..v11` = **43/43 testes PASS**).

## 2. Contrato, Paredes e Saídas (Harness Engineering)

- **`done_when` obrigatório:** nenhuma edição em `trainer/src/`, `trainer/cloud_job/`, `README.md` ou `docs/` é dada como concluída sem `python trainer/scripts/harness_gate.py` retornar `HARNESS_GATE=PASS` (`exit 0`) e gravar o trace em `trainer/results/harness_trace.jsonl`.
- **Paredes (`never_touch` / integridade):**
  - Nunca sobrescrever checkpoints completos (`model/voltron_m6_g32_packed.pt`, ~826 MB) com adaptadores (~2,24 MB); usar `trainer/scripts/sync_cloud_model.py`.
  - Nunca deixar arquivos temporários (`_tmp_*.py`, `*.preview.png`) ou tokens internos Qualia no `README.md` público.
  - Manter todos os arquivos de código e documentação em **UTF-8 estrito** (no Windows, usar `PYTHONIOENCODING=utf-8` e `FASTSH_FALLBACK_ENCODING=cp1252`).
- **Três saídas explícitas (Exits):**
  1. `harness_gate.py` verde (`exit 0`) → atualizar `PROGRESS.md` e seguir para o próximo marco/commit.
  2. Mesmo erro 2 vezes seguidas → parar retries, registrar o bloqueio/beco sem saída em `PROGRESS.md` e diagnosticar a causa raiz (ou escalar).
  3. Orçamento de tempo/VRAM/cota atingido (`BudgetGuard` na nuvem ou limite local) → parar, salvar checkpoint/trace e reportar.

## 3. Ferramentas e Eficiência de Cota (Plano Híbrido v2)

- **MCPs leves ativos:** `fastsh` (`run`/`run_batch` com `compact: true` e `max_output_bytes` 4000–8000) e `agy-fast` (`minimal`/`lazy`). Não habilitar MCPs pesados (`chrome-devtools-mcp`, `genai-toolbox`, `context-mode` MCP, `antigravity-supermemory`).
- **CLIs sob demanda (0 schema MCP):** `graphify.exe` (`graphify-out/graph.json`) antes de varrer `trainer/src/`, e `context-mode` FTS5 antes de ler `docs/` extensos.
- **Fallback imediato no Windows:** em qualquer `shell parse error` ou comando complexo (`git`, `python`, `node`), usar PowerShell nativo sem loop de retry; evitar encadeamentos longos com `&&`.
- **Roteamento:** Gemini 4 Neon (`medium`, `high` só para arquitetura/debug difícil) para planejamento/síntese e workers econômicos/verificador curto para edições mecânicas.
