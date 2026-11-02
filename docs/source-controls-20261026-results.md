# Resultados numéricos — controles de origem de 26/10/2026

Gerado por `experiments/source_controls_20261026/write_results.py` a partir de `diagnostics/source-controls-20261026-v2/summary.json`.

Média ± desvio-padrão das três sementes para redes; uma solução determinística para cada regressão logística. Todos os percentuais incluem macro-F1 expresso em %. As métricas agregadas são por janela; a média por participante aparece separadamente.

[Interpretação e protocolo](source-controls-20261026.md). Nenhuma variante foi escolhida pelo resultado alvo.

## Teste DEAP: seis participantes reservados

- **Objetivo original / PSD:** acurácia 55,59% ± 2,94 p.p.; balanceada 54,86% ± 1,70 p.p.; macro-F1 53,25% ± 1,04 p.p.; balanceada média por participante 52,79% ± 0,47 p.p..
- **CE / PSD:** acurácia 56,75% ± 2,49 p.p.; balanceada 53,40% ± 0,19 p.p.; macro-F1 53,05% ± 0,38 p.p.; balanceada média por participante 51,44% ± 0,78 p.p..
- **CE / log-PSD:** acurácia 56,69% ± 1,60 p.p.; balanceada 53,72% ± 0,10 p.p.; macro-F1 53,44% ± 0,25 p.p.; balanceada média por participante 50,84% ± 1,44 p.p..
- **Logística / PSD:** acurácia 55,45%; balanceada 57,28%; macro-F1 54,90%; balanceada média por participante 51,83%.
- **Logística / log-PSD:** acurácia 40,66%; balanceada 42,47%; macro-F1 40,39%; balanceada média por participante 47,77%.

## SEED negativo/positivo: transferência direta

- **Objetivo original / PSD:** acurácia 51,18% ± 0,99 p.p.; balanceada 50,40% ± 1,31 p.p.; macro-F1 41,93% ± 7,36 p.p.; balanceada média por participante 50,40% ± 1,31 p.p..
- **CE / PSD:** acurácia 51,88% ± 0,66 p.p.; balanceada 51,53% ± 0,86 p.p.; macro-F1 48,23% ± 5,16 p.p.; balanceada média por participante 51,53% ± 0,86 p.p..
- **CE / log-PSD:** acurácia 50,83% ± 0,45 p.p.; balanceada 49,96% ± 0,37 p.p.; macro-F1 40,34% ± 4,41 p.p.; balanceada média por participante 49,96% ± 0,37 p.p..
- **Logística / PSD:** acurácia 53,16%; balanceada 52,65%; macro-F1 50,25%; balanceada média por participante 52,65%.
- **Logística / log-PSD:** acurácia 49,62%; balanceada 50,64%; macro-F1 36,36%; balanceada média por participante 50,64%.

## SEED negativo/positivo: alinhamento de covariância transdutivo

- **Objetivo original / PSD:** acurácia 51,47% ± 0,74 p.p.; balanceada 51,02% ± 1,15 p.p.; macro-F1 46,85% ± 7,17 p.p.; balanceada média por participante 51,02% ± 1,15 p.p..
- **CE / PSD:** acurácia 51,54% ± 0,36 p.p.; balanceada 51,03% ± 0,55 p.p.; macro-F1 47,77% ± 3,90 p.p.; balanceada média por participante 51,03% ± 0,55 p.p..
- **CE / log-PSD:** acurácia 53,43% ± 0,86 p.p.; balanceada 52,57% ± 0,88 p.p.; macro-F1 44,16% ± 1,53 p.p.; balanceada média por participante 52,57% ± 0,88 p.p..
- **Logística / PSD:** acurácia 52,72%; balanceada 52,41%; macro-F1 51,56%; balanceada média por participante 52,41%.
- **Logística / log-PSD:** acurácia 52,99%; balanceada 52,95%; macro-F1 52,95%; balanceada média por participante 52,95%.

## Reavaliação de treino e unidade trial

Treino é ressubstituição nos 20 participantes usados para aprender, não validação. Trial DEAP agrega probabilidades de 58 janelas; continua sendo teste em seis participantes, com unidade distinta da janela.

- **Objetivo original / PSD:** treino, balanceada média por participante 53,81% ± 0,73 p.p.; teste por trial, balanceada média por participante 55,91% ± 0,70 p.p..
- **CE / PSD:** treino, balanceada média por participante 53,94% ± 1,70 p.p.; teste por trial, balanceada média por participante 54,36% ± 2,98 p.p..
- **CE / log-PSD:** treino, balanceada média por participante 54,49% ± 0,40 p.p.; teste por trial, balanceada média por participante 52,17% ± 3,05 p.p..
- **Logística / PSD:** treino, balanceada média por participante 53,47%; teste por trial, balanceada média por participante 52,18%.
- **Logística / log-PSD:** treino, balanceada média por participante 54,55%; teste por trial, balanceada média por participante 47,20%.

## Comparador majoritário

A classe positiva é escolhida pela maioria do treino DEAP. No teste DEAP: acurácia 65,00%, balanceada 50,00%, macro-F1 39,39%. No SEED: 51,10%, 50,00% e 33,82%, respectivamente.

## Resultados individuais e verificação

`diagnostics/source-controls-20261026-v2/participant-metrics.csv` contém 616 linhas com métricas por participante, modelo, semente e etapa. `results.json` inclui matrizes de confusão. As previsões estão nos NPZ de cada execução.

`verification.json` confirma recálculo de 44 avaliações, nove escolhas de época e nove checkpoints finitos, além dos hashes das cópias de código. `paired-descriptive.json` mantém diferenças pareadas por participante e intervalos descritivos de bootstrap; eles não corrigem estímulos compartilhados nem substituem novas divisões.
