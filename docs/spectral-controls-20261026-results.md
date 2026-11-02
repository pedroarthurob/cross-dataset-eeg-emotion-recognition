# Resultados numéricos da comparação espectral — DEAP

Gerado por `experiments/spectral_controls_20261026/summarize.py`. Todos os percentuais abaixo se referem ao teste DEAP. Macro-F1 também é expresso em %.

Para redes, média ± desvio entre três sementes na mesma divisão. Para modelos lineares, média ± desvio entre três divisões sobrepostas; não representa incerteza entre observações independentes.

- **neural-minmax-published:** acurácia 55,59% ± 2,94; balanceada agregada 54,86% ± 1,70; macro-F1 53,25% ± 1,04; balanceada média por participante 52,79% ± 0,47.
- **neural-minmax-full:** acurácia 49,00% ± 2,60; balanceada agregada 52,49% ± 1,95; macro-F1 48,60% ± 2,38; balanceada média por participante 51,53% ± 0,48.
- **linear-minmax-published:** acurácia 57,98% ± 4,79; balanceada agregada 52,70% ± 4,14; macro-F1 51,07% ± 4,09; balanceada média por participante 50,60% ± 1,19.
- **linear-minmax-full:** acurácia 59,84% ± 4,45; balanceada agregada 54,10% ± 4,33; macro-F1 52,46% ± 5,34; balanceada média por participante 50,37% ± 1,51.
- **linear-log-published:** acurácia 44,21% ± 3,71; balanceada agregada 44,25% ± 1,78; macro-F1 43,01% ± 2,43; balanceada média por participante 48,28% ± 0,45.
- **linear-log-full:** acurácia 45,64% ± 6,12; balanceada agregada 45,97% ± 3,70; macro-F1 44,24% ± 4,23; balanceada média por participante 48,24% ± 0,54.

## Diferenças pareadas: completa menos publicada

- neural/minmax, divisão 20261026, semente 8: teste -1.05 p.p.; validação +0.58 p.p.
- neural/minmax, divisão 20261026, semente 18: teste -1.15 p.p.; validação +0.44 p.p.
- neural/minmax, divisão 20261026, semente 28: teste -1.58 p.p.; validação +0.82 p.p.
- linear/minmax, divisão 20261026, semente None: teste +0.27 p.p.; validação -0.05 p.p.
- linear/log, divisão 20261026, semente None: teste +0.09 p.p.; validação +0.35 p.p.
- linear/minmax, divisão 20261027, semente None: teste -0.11 p.p.; validação +0.46 p.p.
- linear/log, divisão 20261027, semente None: teste +0.27 p.p.; validação +0.53 p.p.
- linear/minmax, divisão 20261028, semente None: teste -0.86 p.p.; validação +0.64 p.p.
- linear/log, divisão 20261028, semente None: teste -0.47 p.p.; validação +1.18 p.p.

As métricas individuais estão em `diagnostics/spectral-controls-20261026/participant-metrics.csv`; matrizes de confusão em `results.json`; previsões em cada diretório de execução. `trial-results.json` inclui a avaliação secundária por trial (média das probabilidades das 58 janelas).

Não houve carregamento ou avaliação do SEED. Nenhuma representação foi escolhida pelo alvo. Os testes por participante são exploratórios, pois o projeto já analisou esses participantes anteriormente.
