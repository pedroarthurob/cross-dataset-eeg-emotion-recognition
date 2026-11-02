# Diagnóstico individual DEAP — resultados numéricos

Médias de métricas por participante: primeiro média das três divisões dentro de cada pessoa, depois média das 32 pessoas. Não são métricas agregadas de todas as janelas. Macro-F1 expresso em %.

Os intervalos abaixo são percentis descritivos de 19 médias globais de permutação, não intervalos de confiança nem teste confirmatório. As divisões e janelas são dependentes.

## published

**window**

- accuracy: real 56.12%; permutado 51.90% (faixa 5–95%: 50.91–52.58%); diferença +4.22 p.p.; maioria 64.69%.
- balanced_accuracy: real 54.70%; permutado 49.93% (faixa 5–95%: 49.24–50.81%); diferença +4.77 p.p.; maioria 50.00%.
- macro_f1: real 53.17%; permutado 48.80% (faixa 5–95%: 48.03–49.52%); diferença +4.37 p.p.; maioria 39.08%.

**trial**

- accuracy: real 63.85%; permutado 55.32% (faixa 5–95%: 51.97–57.78%); diferença +8.53 p.p.; maioria 64.69%.
- balanced_accuracy: real 59.78%; permutado 49.93% (faixa 5–95%: 46.70–52.49%); diferença +9.86 p.p.; maioria 50.00%.
- macro_f1: real 57.33%; permutado 48.00% (faixa 5–95%: 45.07–50.47%); diferença +9.33 p.p.; maioria 39.08%.

## full

**window**

- accuracy: real 57.04%; permutado 52.17% (faixa 5–95%: 51.07–53.07%); diferença +4.87 p.p.; maioria 64.69%.
- balanced_accuracy: real 55.55%; permutado 49.85% (faixa 5–95%: 48.89–50.67%); diferença +5.70 p.p.; maioria 50.00%.
- macro_f1: real 53.94%; permutado 48.77% (faixa 5–95%: 47.79–49.51%); diferença +5.17 p.p.; maioria 39.08%.

**trial**

- accuracy: real 63.75%; permutado 54.91% (faixa 5–95%: 52.18–58.33%); diferença +8.84 p.p.; maioria 64.69%.
- balanced_accuracy: real 59.54%; permutado 49.44% (faixa 5–95%: 46.88–52.56%); diferença +10.10 p.p.; maioria 50.00%.
- macro_f1: real 57.07%; permutado 47.43% (faixa 5–95%: 45.41–50.68%); diferença +9.64 p.p.; maioria 39.08%.

## Comparações nas mesmas pessoas e mesmos trials de teste

within: modelo com 30 trials rotulados da própria pessoa; cross: modelo congelado treinado em 20 outras pessoas. Mesma regressão e representação, mas volumes e distribuição de treino diferentes. Resultados são descritivos, não um efeito causal isolado.

- 20261026, published, window: individual 56.59%; entre pessoas 53.48%; diferença +3.11 p.p.
- 20261026, published, trial: individual 67.02%; entre pessoas 52.61%; diferença +14.42 p.p.
- 20261026, full, window: individual 59.18%; entre pessoas 53.33%; diferença +5.85 p.p.
- 20261026, full, trial: individual 67.77%; entre pessoas 53.54%; diferença +14.23 p.p.
- 20261027, published, window: individual 54.40%; entre pessoas 49.15%; diferença +5.25 p.p.
- 20261027, published, trial: individual 59.89%; entre pessoas 47.35%; diferença +12.54 p.p.
- 20261027, full, window: individual 54.62%; entre pessoas 48.96%; diferença +5.66 p.p.
- 20261027, full, trial: individual 53.37%; entre pessoas 48.54%; diferença +4.82 p.p.
- 20261028, published, window: individual 52.14%; entre pessoas 50.46%; diferença +1.68 p.p.
- 20261028, published, trial: individual 54.25%; entre pessoas 50.12%; diferença +4.14 p.p.
- 20261028, full, window: individual 52.53%; entre pessoas 49.97%; diferença +2.56 p.p.
- 20261028, full, trial: individual 53.75%; entre pessoas 49.65%; diferença +4.09 p.p.

Evidências: `diagnostics/individual-controls-20261026/`; métricas detalhadas em `participant-split-metrics.csv`, médias por pessoa em `participant-summary.csv`, todos os rótulos permutados e probabilidades nos NPZ por pessoa.
