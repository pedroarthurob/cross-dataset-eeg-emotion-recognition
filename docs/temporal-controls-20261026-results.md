# DEAP temporal — resultados numéricos

Médias com peso igual por participante. Todas as condições usam as mesmas apresentações finais 31–40 para teste. Macro-F1 em %. As faixas dos controles são descritivas, não intervalos de confiança.

## published

**first5**

- window: acurácia 58.70%; balanceada 53.64%; macro-F1 50.20%; balanceada nula 50.03% (5–95%: 49.35–50.91%); maioria BA 50.00%; n=32.
- trial: acurácia 62.50%; balanceada 56.85%; macro-F1 49.09%; balanceada nula 50.16% (5–95%: 47.06–52.94%); maioria BA 50.00%; n=32.
- Calibração com classe única: 01, 20.

**first10**

- window: acurácia 56.65%; balanceada 53.92%; macro-F1 50.54%; balanceada nula 49.91% (5–95%: 48.82–51.76%); maioria BA 50.00%; n=32.
- trial: acurácia 58.44%; balanceada 56.69%; macro-F1 48.03%; balanceada nula 50.52% (5–95%: 46.97–53.82%); maioria BA 50.00%; n=32.
- Calibração com classe única: nenhuma.

**first20**

- window: acurácia 56.61%; balanceada 54.44%; macro-F1 51.43%; balanceada nula 49.99% (5–95%: 48.81–51.22%); maioria BA 50.00%; n=32.
- trial: acurácia 61.56%; balanceada 56.69%; macro-F1 50.95%; balanceada nula 50.10% (5–95%: 45.95–55.19%); maioria BA 50.00%; n=32.
- Calibração com classe única: nenhuma.

**first30**

- window: acurácia 57.80%; balanceada 55.95%; macro-F1 53.17%; balanceada nula 50.09% (5–95%: 49.25–51.28%); maioria BA 50.00%; n=32.
- trial: acurácia 64.69%; balanceada 59.12%; macro-F1 55.32%; balanceada nula 49.80% (5–95%: 47.01–53.16%); maioria BA 50.00%; n=32.
- Calibração com classe única: nenhuma.

**recent10**

- window: acurácia 56.97%; balanceada 53.95%; macro-F1 51.15%; balanceada nula 50.61% (5–95%: 49.06–51.81%); maioria BA 50.00%; n=32.
- trial: acurácia 63.13%; balanceada 58.35%; macro-F1 51.73%; balanceada nula 51.37% (5–95%: 47.31–55.15%); maioria BA 50.00%; n=32.
- Calibração com classe única: 12.

## full

**first5**

- window: acurácia 58.97%; balanceada 53.56%; macro-F1 49.63%; balanceada nula 50.07% (5–95%: 48.87–51.39%); maioria BA 50.00%; n=32.
- trial: acurácia 60.31%; balanceada 54.40%; macro-F1 45.98%; balanceada nula 49.87% (5–95%: 47.69–52.43%); maioria BA 50.00%; n=32.
- Calibração com classe única: 01, 20.

**first10**

- window: acurácia 57.75%; balanceada 54.75%; macro-F1 51.14%; balanceada nula 49.89% (5–95%: 47.93–51.62%); maioria BA 50.00%; n=32.
- trial: acurácia 61.25%; balanceada 59.91%; macro-F1 51.22%; balanceada nula 49.95% (5–95%: 45.66–53.02%); maioria BA 50.00%; n=32.
- Calibração com classe única: nenhuma.

**first20**

- window: acurácia 57.62%; balanceada 55.06%; macro-F1 52.01%; balanceada nula 50.10% (5–95%: 48.21–51.56%); maioria BA 50.00%; n=32.
- trial: acurácia 64.06%; balanceada 60.75%; macro-F1 53.48%; balanceada nula 49.77% (5–95%: 45.95–53.65%); maioria BA 50.00%; n=32.
- Calibração com classe única: nenhuma.

**first30**

- window: acurácia 57.52%; balanceada 55.38%; macro-F1 52.45%; balanceada nula 50.23% (5–95%: 49.27–51.46%); maioria BA 50.00%; n=32.
- trial: acurácia 64.69%; balanceada 61.04%; macro-F1 56.53%; balanceada nula 50.06% (5–95%: 47.43–54.00%); maioria BA 50.00%; n=32.
- Calibração com classe única: nenhuma.

**recent10**

- window: acurácia 57.86%; balanceada 55.26%; macro-F1 51.85%; balanceada nula 50.56% (5–95%: 49.48–52.44%); maioria BA 50.00%; n=32.
- trial: acurácia 60.31%; balanceada 56.68%; macro-F1 49.30%; balanceada nula 51.14% (5–95%: 47.72–54.54%); maioria BA 50.00%; n=32.
- Calibração com classe única: 12.

## Diferenças pareadas em balanceada

- published, window, first10 minus first5: +0.28 p.p.; 18 melhoraram, 14 pioraram, 0 empataram.
- published, trial, first10 minus first5: -0.17 p.p.; 8 melhoraram, 10 pioraram, 14 empataram.
- published, window, first20 minus first10: +0.52 p.p.; 20 melhoraram, 12 pioraram, 0 empataram.
- published, trial, first20 minus first10: -0.00 p.p.; 12 melhoraram, 10 pioraram, 10 empataram.
- published, window, first30 minus first20: +1.51 p.p.; 23 melhoraram, 8 pioraram, 1 empataram.
- published, trial, first30 minus first20: +2.44 p.p.; 15 melhoraram, 7 pioraram, 10 empataram.
- published, window, recent10 minus first10: +0.03 p.p.; 16 melhoraram, 16 pioraram, 0 empataram.
- published, trial, recent10 minus first10: +1.67 p.p.; 11 melhoraram, 9 pioraram, 12 empataram.
- published, window, first30 minus recent10: +2.00 p.p.; 23 melhoraram, 9 pioraram, 0 empataram.
- published, trial, first30 minus recent10: +0.77 p.p.; 11 melhoraram, 12 pioraram, 9 empataram.
- full, window, first10 minus first5: +1.19 p.p.; 19 melhoraram, 13 pioraram, 0 empataram.
- full, trial, first10 minus first5: +5.51 p.p.; 14 melhoraram, 7 pioraram, 11 empataram.
- full, window, first20 minus first10: +0.31 p.p.; 19 melhoraram, 13 pioraram, 0 empataram.
- full, trial, first20 minus first10: +0.84 p.p.; 11 melhoraram, 11 pioraram, 10 empataram.
- full, window, first30 minus first20: +0.32 p.p.; 18 melhoraram, 13 pioraram, 1 empataram.
- full, trial, first30 minus first20: +0.28 p.p.; 12 melhoraram, 13 pioraram, 7 empataram.
- full, window, recent10 minus first10: +0.52 p.p.; 16 melhoraram, 16 pioraram, 0 empataram.
- full, trial, recent10 minus first10: -3.23 p.p.; 11 melhoraram, 17 pioraram, 4 empataram.
- full, window, first30 minus recent10: +0.12 p.p.; 16 melhoraram, 16 pioraram, 0 empataram.
- full, trial, first30 minus recent10: +4.35 p.p.; 14 melhoraram, 9 pioraram, 9 empataram.

Resultados individuais: `diagnostics/temporal-controls-20261026/participant-metrics.csv`. Probabilidades float64, rótulos deslocados e correspondência apresentação/vídeo nos NPZ por pessoa. Nenhum resultado SEED foi usado.
