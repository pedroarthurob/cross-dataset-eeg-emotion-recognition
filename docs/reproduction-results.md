# Primeira execução completa SEED → DEAP

Nota posterior: a [auditoria](audit-20261018.md) encontrou divergência dos rótulos
DEAP locais em relação a duas cópias públicas dos metadados. Os números abaixo
preservam a execução original com os rótulos locais; não são uma comparação
certificada com o dataset oficial. A auditoria apresenta as reavaliações separadas.

Execução autorizada e concluída em 18/10/2026. Os eventos do treinamento vão de
18:56:39 a 19:08:00 (America/Fortaleza): 11 min 21 s, sem incluir a conferência
inicial. Os oito testes de avaliação passaram antes da execução, incluindo a
comparação numérica do espectro na GPU. A máquina tinha uma RTX 4060 Laptop
de 8 GB; uma observação durante o pré-treino mostrou 147 MiB de memória GPU
ocupada. Esse valor não é uma medição do pico da execução inteira.

## Configuração executada

```bash
.venv/bin/python -u reproduce.py --start \
  --direction seed-to-deap \
  --adapt-classifiers original \
  --run-dir diagnostics/reproduction/seed-to-deap-original-seed8
```

Foram usados os 15 participantes SEED como origem e os 32 DEAP como alvo,
semente 8, batch size 64, Adam, taxa 0,001 e weight decay 0,0005.
O modo `original` preserva a política dos autores: C2 não recebe passos do
otimizador durante a adaptação. As diferenças conhecidas em relação ao
manuscrito continuam documentadas em [reproduction.md](reproduction.md).

O pré-treino teve 20 épocas e 32.060 atualizações; o agrupamento, 10 épocas e
16.030 atualizações. A adaptação teve 11.620 atualizações em três rodadas,
com 10 épocas em cada uma. Das 74.240 janelas DEAP, as seleções aceitaram
68.959, depois 5.278, depois 3. Não restaram janelas para as outras duas
rodadas possíveis. A contribuição dos exemplos alvo ao gradiente foi
confirmada durante a execução.

## Resultado observado

Avaliação transdutiva nas 74.240 janelas DEAP, incluindo os lotes finais.
Os rótulos DEAP foram usados para pontuar as previsões, não para treinar.

| Métrica | Sem PC-TTA | Com PC-TTA |
|---|---:|---:|
| Acurácia | 32,0595% | 32,0474% |
| Acurácia balanceada | 50,1852% | 50,1869% |
| F1 macro | 0,27633 | 0,27607 |

PC-TTA aumentou 1.850 janelas e mudou a acurácia em −0,0121 ponto percentual.
A média de acurácia por participante também foi 32,0474%, pois todos têm o
mesmo número de janelas.

Matriz de confusão com PC-TTA (linhas = classe real, colunas = previsão):

| | Previsto negativo | Previsto positivo |
|---|---:|---:|
| Real negativo | 2.703 | 49.381 |
| Real positivo | 1.067 | 21.089 |

O modelo previu positivo em 94,92% das janelas. Acertou 5,19% dos negativos e
95,18% dos positivos. Nesta coleção, prever sempre negativo daria 70,1563%
de acurácia, por ser a classe majoritária; esse é um comparador calculado
com a distribuição real, não um modelo adicional treinado.

A referência SEED → DEAP do manuscrito é 59,68%, conforme a referência
registrada no guia. Esta tentativa ficou bem abaixo dela e do comparador
majoritário. A acurácia balanceada próxima de 50% e a concentração das
previsões em uma classe indicam que não houve discriminação útil no alvo.
Terminar sem falha de memória ou valores inválidos valida a execução técnica,
mas não demonstra que a transferência entre datasets funcionou.

## Artefatos e limites da conclusão

Os arquivos locais estão em
`diagnostics/reproduction/seed-to-deap-original-seed8/`:
`results.json`, `progress.jsonl`, `latest.pt`, `config.json`, `preflight.json`,
`source/` e `preprocessing-source/`. A saída completa está em
`diagnostics/reproduction-seed-to-deap-original-seed8.log`.
O último checkpoint está marcado como `complete`. Os artefatos e datasets
não são adicionados ao Git; este documento registra a execução no histórico.

Este é um experimento de uma direção, uma semente e uma configuração.
Não houve avaliação alvo intermediária antes da adaptação: os resultados
com/sem PC-TTA usam o mesmo modelo final e não medem o efeito da adaptação
isoladamente. O checkpoint rotativo preserva o estado final, sem guardar um
modelo separado por fase. Não podemos atribuir a concentração das previsões
a uma fase específica com os dados registrados nesta execução.

O próximo trabalho deve investigar o comportamento por fase e a coerência
dos dados/rótulos de origem, preservando este resultado. Uma comparação com
atualização dos dois classificadores ou com outra direção exige uma execução
separada, com configuração registrada; não devemos ajustar sobre os rótulos
alvo até atingir o número do artigo. A execução inversa autorizada está
registrada em [reproduction-deap-to-seed.md](reproduction-deap-to-seed.md).
