# Rodada exploratória FRA–GER, regressão logística

Execução de 06/11/2026, para reunião de 09/11. 24 ajustes convergidos, três classes,
quatro divisões por participante e seis condições predefinidas.

A mistura não superou a acurácia balanceada média do treino somente na própria
base em nenhum dos dois regimes. Efeitos individuais e intervalos são heterogêneos;
não há conclusão de significância ou impossibilidade geral de benefício.

- `relato-orientador-20261109.html`: relato com gráficos incorporados, pronto
  para abrir em navegador ou imprimir; funciona sem arquivos externos.
- `results.json`: métricas completas, incluindo pessoas, sessões, recalls,
  matrizes de confusão, proporções preditas e contrastes pareados.
- `metric-summary.csv`, `participant-metrics.csv`, `contrasts.csv`: resumos.
- `comparison.png/.svg`, `participant-differences.png/.svg`: figuras.
- `execution-summary.json`: tempos e iterações observados.
- `../../docs/fra-ger-logistic-v1-results-20261106.md`: interpretação completa.
- `../../experiments/fra_ger_logistic_v1/`: desenho congelado, código e testes.

Artefatos individuais e logs estão em `diagnostics/fra-ger-logistic-v1/`, ignorado
pelo Git. Eles precisam de backup junto das entradas originais para retomada
e inspeção. Este diretório contém somente resumos derivados e figuras.
