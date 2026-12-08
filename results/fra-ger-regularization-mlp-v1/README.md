# FRA–GER: regularização e rede pequena

Extensão exploratória de 07/11/2026, para reunião em 09/11. 432 ajustes aprendidos,
96 modelos finais, validação interna por participante e quatro divisões externas.
Os testes já tinham sido examinados na rodada anterior; não é validação externa inédita.

A regularização selecionada melhorou a regressão. A rede pequena também apresentou
ganhos, mas não superou todas as alternativas. O benefício da mistura depende de
base, modelo e volume: na rede, persistiu no FRA igualado e foi praticamente nulo no GER.

- `relato-orientador-20261109.html`: relato com figuras incorporadas, para abrir,
  compartilhar ou imprimir sem arquivos externos.
- `results.json`: métricas por pessoa/semente/sessão, resumos, escolhas e contrastes.
- `metric-summary.csv`, `participant-metrics.csv`, `participant-seed-means.csv`,
  `contrasts.csv`, `selected-configurations.csv`: exportações derivadas.
- `comparison.png/.svg`, `participant-differences.png/.svg`,
  `validation-curves.png/.svg`: figuras.
- `training-vs-heldout.json`, `execution-summary.json`: diagnóstico e execução.
- `../../docs/fra-ger-regularization-mlp-v1-results-20261107.md`: interpretação completa.
- `../../experiments/fra_ger_regularization_mlp_v1/`: desenho e código congelados.

Modelos, curvas completas, índices e previsões em
`diagnostics/fra-ger-regularization-mlp-v1/`, ignorado pelo Git. Fazer backup desses
artefatos junto das entradas de origem. Os resultados anteriores permanecem intactos.
