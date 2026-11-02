# Controles da reprodução de 25/10/2026

Scripts da investigação descrita em `docs/investigation-20261025.md`.
Executar na raiz do repositório, no ambiente WSL do projeto.
Os scripts efetivamente usados e suas saídas também ficam arquivados em
`diagnostics/investigation-20261025/`; esta cópia versionável evita perder os
procedimentos quando resultados grandes forem removidos do disco.

## Verificações sem treinamento

```bash
.venv/bin/python experiments/reproduction_audit_20261025/audit_seed_layout.py
.venv/bin/python experiments/reproduction_audit_20261025/audit_actual_losses.py
.venv/bin/python experiments/reproduction_audit_20261025/collect_results.py
```

Dependem das entradas e dos checkpoints documentados no relatório. O primeiro
confere ensaios e rótulos; o segundo usa o checkpoint original recuperado e
executa três lotes de perdas sem atualizar parâmetros; o terceiro exige que
os quatro controles estejam concluídos. As saídas JSON vão para
`diagnostics/investigation-20261025/`, sem tocar nos datasets.

O diagnóstico BatchNorm usa CPU e um novo diretório de saída:

```bash
.venv/bin/python experiments/reproduction_audit_20261025/audit_bn_policies.py \
  --run-dir diagnostics/reproduction/deap-to-seed-original-seed8-deap-recovered-v1 \
  --output diagnostics/bn-control-nova-execucao
```

## Repetir os dois treinamentos completos

O comando abaixo inicia treinamentos longos, sequenciais, e recusa diretórios
de execução existentes. Usar um identificador novo para cada repetição:

```bash
.venv/bin/python -u experiments/reproduction_audit_20261025/run_controls.py \
  --tag investigacao-repeticao-01
```

O par mantém semente 8; é repetição do controle, não avaliação multissemente.
Resultados e logs ficam em `diagnostics/investigacao-repeticao-01/`; checkpoints
em `diagnostics/reproduction/investigacao-repeticao-01-both-{native,aligned}/`.
O coletor desta investigação continua apontando para os experimentos datados,
não troca automaticamente suas referências por uma nova repetição.
