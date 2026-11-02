# Comparação principal v1 — desenho, não executor de treinamento

[Protocolo completo](../../docs/main-comparison-protocol-v1.md) e
[encerramento dos diagnósticos](../../docs/diagnostics-closure-20261026.md).

Arquivos:

- `protocol.json`: tarefa, dados, modelos, grades, métricas e regra de parada.
- `splits.json`: três folds explícitos por participante para cada dataset.
- `protocol-lock.json`: hashes dos artefatos do desenho e referência de inputs.
- `prepare_protocol.py`: gera uma única vez ou verifica os artefatos; nunca
  ajusta um modelo, escolhe hiperparâmetros ou calcula desempenho.

Na raiz do repositório, WSL:

```bash
# Verificar protocolo já congelado e inputs; não inicia treinamento:
.venv/bin/python experiments/main_comparison_v1/prepare_protocol.py
```

O modo `--freeze` foi usado apenas na criação inicial. Recusa sobrescrever
splits, lock ou pasta de evidências existentes. Não apagá-los para regenerar:
uma alteração material deve ter nova versão e sua justificativa.

As referências de inputs ficam em
`diagnostics/main-comparison-v1-plan/input-reference.json`. Apenas PSDs,
labels efetivos, manifesto recuperado e código de alinhamento/normalização
são lidos para hashing; não se inicia nova investigação ou pré-processamento.

O executor futuro deve seguir o JSON, usar pastas novas por execução e criar
um segundo bloqueio dos modelos após seleção/refit nas duas direções, antes
de pontuar o alvo. O lock atual congela o desenho, não modelos ainda inexistentes.
Não reutilizar checkpoints dos diagnósticos como resultados novos da comparação.

Status: diagnósticos encerrados; desenho v1 fixado; comparação ainda não executada.
