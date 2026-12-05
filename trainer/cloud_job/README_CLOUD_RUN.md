# Pacote de Execução no Qualia Cloud: Piloto QAT Geométrico On-Policy (Voltron 1.1 Mini M6)

## 1. Diagnóstico de acesso ao Qualia Cloud nesta sessão local

O acesso direto ao portal `https://app.quadrillion.cloud` a partir do Qualia Desktop local foi testado no navegador integrado e registrado em `cloud_job/cloud_access_audit.json`: o portal redirecionou para `https://app.quadrillion.ai/` e em seguida para o formulário Google OAuth (`accounts.google.com/v3/signin/identifier` -> `signin.quadrillion.io/sso/oauth/google/...`) sem sessão autenticada ativa. Nenhuma integração MCP ou API local de provisionamento remoto existe no ambiente Desktop. Por isso, o piloto completo foi empacotado, verificado por smoke test real ponta a ponta na RTX 3050 local (`cloud_job/smoke_report.json`: **PASSED** em 86,1 s, export 826,25 MB) e deixado pronto para execução imediata assim que você abrir sua sessão autenticada no Qualia Cloud.

## 2. Orçamento, armazenamento e limites rígidos (teto <= 25 créditos)

Segundo `https://quadrillion.ai/pricing` e `https://docs.quadrillion.ai/account-and-organization.md`, o plano Pro inclui **25 compute credits/mês** (acúmulo de 90 dias) e **100 GB de armazenamento**; as tarifas horárias exatas por GPU (`L4`, `A10G`, `L40S`, `A100`, `H100`) são exibidas somente dentro do seletor autenticado no portal.

- **Pico total de disco do job**: **~6,0 GB** (`0,85 GB` de upload do pacote em `job_manifest.json` + `3,98 GB` do checkpoint `BF16` baixado do Hugging Face + `~1,15 GB` do checkpoint final e cache de rollouts), cabendo com folga dentro da franquia de **100 GB** do plano Pro (custo adicional de armazenamento = **$0**; o script reserva `--storage_budget_usd 0.50` por segurança caso rode no plano Free de 10 GB).
- **Trava automática no código (`BudgetGuard`)**: o script rejeita qualquer `--max_budget_usd > 25.0`, converte automaticamente o orçamento em teto de tempo real (`max_wall_minutes`) com margem de 12% para avaliação/exportação e salva o melhor checkpoint por KL de validação antes de encerrar.
- **Piloto recomendado (L4 24 GB, A10G 24 GB ou L40S 48 GB)**: ~15–30 minutos de execução total (40 rollouts *on-policy* longos do professor `BF16` + 40 sequências WikiText-2, Stage 1 Pure-KL `L12–23` + Stage 2 Cayley `SO(64)` + HESTIA + Tequila `L18–23` + avaliação held-out e 24 tarefas), com teto sugerido de **5 créditos** (preservando ~20 créditos do saldo de 25).

## 3. Como executar no Qualia Cloud em 3 passos

1. **Autenticar e abrir um workspace no Qualia Cloud** (`https://app.quadrillion.cloud`) com uma GPU de 24 GB+ (`L4`, `A10G`, `L40S` ou `A100`), anotando o preço horário exibido na interface (`<TAXA_GPU>`).
2. **Enviar os arquivos listados em `cloud_job/job_manifest.json`** (~845 MB no total, com SHA-256 verificado) e executar no terminal do workspace:

```bash
pip install -q torch safetensors transformers huggingface_hub tqdm nvidia-ml-py
python cloud_job/run_cloud_onpolicy_geometric_qat.py \
  --max_budget_usd 5.0 \
  --gpu_hourly_rate_usd <TAXA_GPU> \
  --storage_budget_usd 0.50 \
  --max_wall_minutes 90 \
  --n_rollouts 40 \
  --n_wiki 40
```

3. **Encerrar a GPU imediatamente após a conclusão**: baixe `cloud_job/cloud_job_report.json` e `artifacts/voltron_cloud_onpolicy_cayley_hestia_packed.pt`, desligue a instância de GPU no Qualia Cloud e anote em **Settings > My usage** o ID da execução, os créditos consumidos e o saldo restante.
