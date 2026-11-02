# Confirmação temporal DEAP — resultados numéricos

Todos os resultados são médias por pessoa. Em “all”, primeiro se calcula a média dos blocos elegíveis dentro da pessoa; depois a média das pessoas. Macro-F1 em %. Nenhuma configuração é selecionada.

## development

- **published, 5 trials, média dos blocos:** acurácia 61.88%; balanceada 52.58%; macro-F1 44.81%; BA controle 50.24% (faixa descritiva 5–95% 47.28–51.86%); pessoas 16.
  - Bloco 11-20: balanceada 52.36%; controle 49.30%; pessoas elegíveis 15.
  - Bloco 21-30: balanceada 54.84%; controle 50.69%; pessoas elegíveis 15.
  - Bloco 31-40: balanceada 53.06%; controle 50.61%; pessoas elegíveis 16.
- **published, 10 trials, média dos blocos:** acurácia 60.00%; balanceada 54.59%; macro-F1 47.13%; BA controle 49.67% (faixa descritiva 5–95% 46.42–52.92%); pessoas 16.
  - Bloco 11-20: balanceada 52.72%; controle 48.91%; pessoas elegíveis 15.
  - Bloco 21-30: balanceada 56.72%; controle 49.55%; pessoas elegíveis 15.
  - Bloco 31-40: balanceada 54.71%; controle 50.78%; pessoas elegíveis 16.
- **full, 5 trials, média dos blocos:** acurácia 61.88%; balanceada 51.97%; macro-F1 44.10%; BA controle 50.80% (faixa descritiva 5–95% 48.62–53.31%); pessoas 16.
  - Bloco 11-20: balanceada 51.67%; controle 50.34%; pessoas elegíveis 15.
  - Bloco 21-30: balanceada 53.00%; controle 51.20%; pessoas elegíveis 15.
  - Bloco 31-40: balanceada 52.56%; controle 50.81%; pessoas elegíveis 16.
- **full, 10 trials, média dos blocos:** acurácia 61.04%; balanceada 55.30%; macro-F1 48.14%; BA controle 49.63% (faixa descritiva 5–95% 46.70–52.37%); pessoas 16.
  - Bloco 11-20: balanceada 52.26%; controle 49.40%; pessoas elegíveis 15.
  - Bloco 21-30: balanceada 58.55%; controle 49.71%; pessoas elegíveis 15.
  - Bloco 31-40: balanceada 56.38%; controle 49.95%; pessoas elegíveis 16.

## confirmation

- **published, 5 trials, média dos blocos:** acurácia 63.54%; balanceada 59.67%; macro-F1 52.47%; BA controle 50.44% (faixa descritiva 5–95% 47.44–52.74%); pessoas 16.
  - Bloco 11-20: balanceada 62.40%; controle 51.35%; pessoas elegíveis 16.
  - Bloco 21-30: balanceada 55.97%; controle 49.55%; pessoas elegíveis 16.
  - Bloco 31-40: balanceada 60.65%; controle 50.43%; pessoas elegíveis 16.
- **published, 10 trials, média dos blocos:** acurácia 61.04%; balanceada 59.55%; macro-F1 51.25%; BA controle 49.77% (faixa descritiva 5–95% 47.68–52.32%); pessoas 16.
  - Bloco 11-20: balanceada 64.95%; controle 50.57%; pessoas elegíveis 16.
  - Bloco 21-30: balanceada 55.04%; controle 49.05%; pessoas elegíveis 16.
  - Bloco 31-40: balanceada 58.67%; controle 49.67%; pessoas elegíveis 16.
- **full, 5 trials, média dos blocos:** acurácia 62.29%; balanceada 58.84%; macro-F1 50.79%; BA controle 50.39% (faixa descritiva 5–95% 47.17–53.88%); pessoas 16.
  - Bloco 11-20: balanceada 60.92%; controle 50.84%; pessoas elegíveis 16.
  - Bloco 21-30: balanceada 59.35%; controle 49.94%; pessoas elegíveis 16.
  - Bloco 31-40: balanceada 56.24%; controle 50.40%; pessoas elegíveis 16.
- **full, 10 trials, média dos blocos:** acurácia 63.12%; balanceada 60.71%; macro-F1 53.23%; BA controle 50.04% (faixa descritiva 5–95% 46.93–53.13%); pessoas 16.
  - Bloco 11-20: balanceada 63.47%; controle 51.00%; pessoas elegíveis 16.
  - Bloco 21-30: balanceada 55.22%; controle 49.30%; pessoas elegíveis 16.
  - Bloco 31-40: balanceada 63.44%; controle 49.82%; pessoas elegíveis 16.

## Contrastes de orçamento

- development, published, window, 10 menos 5: +0.21 p.p.; 8 melhoraram, 7 pioraram, 1 empataram.
- development, published, trial, 10 menos 5: +2.01 p.p.; 8 melhoraram, 4 pioraram, 4 empataram.
- development, full, window, 10 menos 5: +1.10 p.p.; 10 melhoraram, 6 pioraram, 0 empataram.
- development, full, trial, 10 menos 5: +3.33 p.p.; 8 melhoraram, 4 pioraram, 4 empataram.
- confirmation, published, window, 10 menos 5: +0.05 p.p.; 9 melhoraram, 7 pioraram, 0 empataram.
- confirmation, published, trial, 10 menos 5: -0.12 p.p.; 8 melhoraram, 7 pioraram, 1 empataram.
- confirmation, full, window, 10 menos 5: +0.61 p.p.; 9 melhoraram, 7 pioraram, 0 empataram.
- confirmation, full, trial, 10 menos 5: +1.87 p.p.; 7 melhoraram, 6 pioraram, 3 empataram.

Faixas de controles são descritivas, não intervalos de confiança. Participantes e dados já foram analisados anteriormente; confirmação é interna e exploratória. Probabilidades, métricas por pessoa/janela/trial, elegibilidade e hashes em `diagnostics/temporal-confirmation-20261026/`.
