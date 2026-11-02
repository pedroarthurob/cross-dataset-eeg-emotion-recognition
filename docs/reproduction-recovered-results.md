# Reprodução com DEAP recuperado — resultados

Execuções realizadas em 24/10/2026; conclusão verificada em 25/10/2026.
Horários em America/Fortaleza (UTC−03:00).

**As duas execuções completas terminaram normalmente. O desempenho do artigo ainda não foi reproduzido de forma convincente.**

Foram usados os 32 participantes DEAP, os 15 participantes SEED, os rótulos
`recovered-labels-v1`, semente 8, classificadores `original`, canais `native`
e entrada SEED PC-TTA `filtered`. Os algoritmos não foram alterados durante
as execuções. Os rótulos efetivamente utilizados nos dois experimentos coincidem,
arquivo por arquivo, com os 32 arquivos da versão recuperada.

**SEED → DEAP**

Início do treinamento: 24/10 às 19:21:20. Conclusão: 19:32:18.
Pré-treino: 20 épocas / 32.060 atualizações.
Agrupamento: 10 épocas / 16.030 atualizações.
Adaptação: 11.620 atualizações, com gradiente alvo confirmado.
Avaliação completa: 74.240 janelas de 32 participantes.

- Sem PC-TTA: acurácia 61,7497%; balanceada 49,9641%; macro-F1 0,42346.
- Com PC-TTA: acurácia **61,7699%**; balanceada **49,9763%**; macro-F1 **0,42343**.
- Média da acurácia balanceada por participante: 50,2069%.
- Baseline que sempre prevê a classe positiva: **63,125%**.
- Matriz de confusão com PC-TTA, linhas reais negativa/positiva:
  (1.382, 25.994) e (2.388, 44.476).

A acurácia supera numericamente os 59,68% reportados no manuscrito, mas fica
abaixo do baseline majoritário e apresenta acurácia balanceada próxima de 50%.
O modelo prevê positivo em aproximadamente 94,9% dos exemplos. Isso não
demonstra transferência útil ou reprodução bem-sucedida do desempenho.
O efeito do PC-TTA sobre a acurácia foi +0,0202 ponto percentual.

**DEAP → SEED**

Início do treinamento: 24/10 às 19:32:37. Conclusão: 19:45:55.
Pré-treino: 20 épocas / 23.200 atualizações.
Agrupamento: 10 épocas / 11.600 atualizações.
Adaptação: 12.120 atualizações, com gradiente alvo confirmado.
Avaliação completa: 102.600 janelas binárias de 15 participantes.

- Sem PC-TTA: acurácia 50,4727%; balanceada 49,9524%; macro-F1 0,47220.
- Com PC-TTA: acurácia **50,4669%**; balanceada **49,9455%**; macro-F1 **0,47201**.
- Média da acurácia balanceada por participante: 49,9455%.
- Baseline majoritário: **51,0965%**.
- Matriz de confusão com PC-TTA: (13.131, 37.044) e (13.777, 38.648).

O resultado fica 16,9731 pontos percentuais abaixo dos 67,44% do manuscrito.
O PC-TTA alterou a acurácia em −0,0058 ponto percentual.

Referência de comparação: [manuscrito dos autores](https://arxiv.org/html/2411.12852v1).
A correspondência exata com o protocolo publicado continua limitada pelas
diferenças já documentadas em [reproduction.md](reproduction.md), incluindo
a contagem SEED de 102.600 versus 99.630 janelas, detalhes da FFT,
atualização dos classificadores e estatísticas. Uma semente não permite
estimar a variabilidade entre execuções.

**Estado atual e interpretação**

Os dois `latest.pt` registram estágio `complete`. Ambos possuem
`results.json` e evento final `complete` nos logs. Na verificação não
havia treinamento Python ativo e a GPU estava ociosa. Portanto, a pausa no
acompanhamento pelo chat não impediu a conclusão desses processos locais.

A recuperação dos rótulos continua validada. Os resultados mostram que ela
não era suficiente para resolver a generalização entre datasets.
A diferença de desempenho não deve ser atribuída automaticamente a novos
problemas dos sinais.

O próximo passo recomendado é analisar separadamente a qualidade do modelo
após pré-treino e o efeito da adaptação, retomando as evidências da auditoria
anterior e controlando uma diferença de implementação por vez. Não foram
iniciados novos treinamentos, buscas de hiperparâmetros ou experimentos de
mesclagem durante a conferência de conclusão.

**Arquivos preservados**

Resultados completos, configurações, código da execução, checkpoints e logs:

- `diagnostics/reproduction/seed-to-deap-original-seed8-deap-recovered-v1/`
- `diagnostics/reproduction/deap-to-seed-original-seed8-deap-recovered-v1/`

Consolidação e verificação:
`diagnostics/reproduction-recovered-20261024/summary.json` e
`completion-verification.json`.

As execuções antigas permanecem em seus diretórios originais.

**Acompanhamento pelo terminal Ubuntu/WSL**

```bash
cd /home/dell-pedro/tcc/EmotionRecognitionUDA
tail -n 5 -f diagnostics/reproduction-seed-to-deap-recovered-v1.log \
  diagnostics/reproduction-deap-to-seed-recovered-v1.log
```

Os logs já terminaram, então o comando ficará esperando novas linhas.
Ctrl+C encerra somente esse acompanhamento. Não é necessário retomar essas
execuções. Para uma futura execução interrompida, o [guia](deap-recovery.md)
documenta `--resume` com o mesmo diretório e a mesma configuração.

