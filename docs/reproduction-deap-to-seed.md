# Primeira execução completa DEAP → SEED

Nota posterior: a [auditoria](audit-20261018.md) encontrou divergência dos rótulos
DEAP usados como origem e uma falha na entrada de PC-TTA SEED. Este documento
preserva os números históricos. A auditoria registra experimentos separados
com rótulos de referência e a reavaliação de PC-TTA com filtro contínuo.

Execução autorizada pelo usuário e concluída em 18/10/2026, após a conclusão
da direção SEED → DEAP. Os eventos vão de 19:09:27 a 19:20:47
(America/Fortaleza): 11 min 20 s, sem incluir a conferência inicial.
O processo terminou com código 0 e checkpoint `complete`, sem falha numérica.
O resultado foi 49,17% de acurácia com PC-TTA: esta tentativa também não
reproduziu o desempenho esperado.

## Configuração

```bash
.venv/bin/python -u reproduce.py --start \
  --direction deap-to-seed \
  --adapt-classifiers original \
  --run-dir diagnostics/reproduction/deap-to-seed-original-seed8
```

Origem supervisionada: os 32 participantes DEAP. Alvo: os 15 participantes
SEED, excluindo a classe neutra. Os rótulos SEED não entram no treinamento;
são usados para avaliar as previsões no final. O protocolo é transdutivo.
Não é uma continuação dos pesos da direção inversa: os modelos são treinados
do início, com semente 8 e a mesma política `original` dos classificadores.

Orçamento: 20 épocas de pré-treino, 10 de agrupamento e até 5 rodadas de
adaptação com 10 épocas por rodada. Batch size 64, Adam, taxa 0,001 e weight
decay 0,0005. As divergências conhecidas estão em [reproduction.md](reproduction.md).
Não foram alterados parâmetros em resposta aos resultados SEED → DEAP.

## Arquivos locais

- Diretório: `diagnostics/reproduction/deap-to-seed-original-seed8/`.
- Saída completa: `diagnostics/reproduction-deap-to-seed-original-seed8.log`.
- Progresso: `progress.jsonl`; checkpoint rotativo: `latest.pt`.
- Configuração e dados: `config.json`, `preflight.json`, `source/` e `preprocessing-source/`.
- Ao concluir: `results.json`, com métricas globais e por participante.

O [resultado SEED → DEAP](reproduction-results.md) continua preservado em seu
próprio diretório e documento. Os datasets e checkpoints ficam fora do Git.

## Execução e seleção

| Fase | Épocas | Atualizações |
|---|---:|---:|
| Pré-treino DEAP | 20 | 23.200 |
| Agrupamento DEAP | 10 | 11.600 |
| Adaptação ao SEED | 10 por rodada, 2 rodadas | 11.840 |

A primeira seleção aceitou 101.071 janelas e deixou 1.521; a segunda aceitou
as 1.521 restantes. Não houve mais candidatos para as outras três rodadas
possíveis. A contribuição alvo ao gradiente foi confirmada na primeira rodada.

Há duas limitações de cobertura do treinamento, preservadas da estrutura do
código dos autores:

- A preparação em lotes completos inclui 102.592 das 102.600 janelas binárias
  SEED; as oito últimas ficam fora do treinamento. A avaliação inclui todas.
- Cada época de adaptação usa o menor número de lotes entre origem e alvo.
  Na primeira rodada, foram usados 1.160 lotes alvo, isto é, 74.240 das
  101.071 janelas selecionadas por época. As mesmas posições de lote são
  percorridas nas dez épocas. Os exemplos selecionados além desse limite
  não entram nas rodadas seguintes, que recebem somente os rejeitados.
  Na segunda rodada foram usados os 24 lotes que contêm as 1.521 restantes.

Isso significa que selecionar todas as janelas candidatas ao longo das
rodadas não equivale a treinar com todas elas. Não alteramos esse comportamento
no meio do experimento; ele deve ser considerado em uma investigação futura.

## Resultados

Foram avaliadas as 102.600 janelas binárias dos 15 participantes SEED,
6.840 por participante, excluindo neutros. Os rótulos alvo foram consultados
apenas para pontuar as previsões.

| Métrica | Sem PC-TTA | Com PC-TTA |
|---|---:|---:|
| Acurácia | 49,0068% | 49,1735% |
| Acurácia balanceada | 49,1265% | 49,6547% |
| F1 macro | 0,48909 | 0,46862 |

PC-TTA aumentou 45.542 janelas. A acurácia subiu 0,1667 ponto percentual,
mas o F1 macro caiu. A média de acurácia por participante é igual à global,
pois todos têm o mesmo número de janelas.

Matriz de confusão com PC-TTA (linhas = classe real, colunas = previsão):

| | Previsto negativo | Previsto positivo |
|---|---:|---:|
| Real negativo | 35.925 | 14.250 |
| Real positivo | 37.898 | 14.527 |

O modelo previu positivo em 28,05% das janelas. Acertou 71,60% dos negativos
e 27,71% dos positivos. Há 50.175 negativos e 52.425 positivos: prever sempre
positivo daria 51,0965% de acurácia. Esse comparador é calculado a partir da
distribuição real, não é outro modelo treinado.

## Comparação entre as primeiras tentativas

| Direção | Acurácia sem PC-TTA | Acurácia com PC-TTA | Balanceada com PC-TTA | Comparador majoritário |
|---|---:|---:|---:|---:|
| SEED → DEAP | 32,06% | 32,05% | 50,19% | 70,16% |
| DEAP → SEED | 49,01% | 49,17% | 49,65% | 51,10% |

As referências do manuscrito registradas no guia são 59,68% e 67,44%,
respectivamente. Nenhuma direção chegou perto delas. Ambas ficaram abaixo
do respectivo comparador majoritário e próximas de 50% na acurácia balanceada.
Os alvos têm distribuições diferentes, portanto a acurácia bruta maior na
segunda direção não demonstra melhor transferência.

## O que foi confirmado e o que investigar

Os dois fluxos completos executaram na máquina, produziram parâmetros finitos,
confirmaram contribuição alvo ao gradiente e salvaram os resultados de todos
os participantes. A conferência final deste experimento verificou o checkpoint
`complete`, as contagens, as matrizes de confusão e os passos registrados.
Não foi necessário retomar de uma interrupção.

Essas verificações não demonstram aprendizado útil entre datasets. Há uma
única semente por direção, divergências de dados/implementação documentadas e
nenhuma avaliação intermediária por fase. O checkpoint rotativo contém o
modelo final; não há modelos separados antes/depois da adaptação para atribuir
o resultado ruim a uma fase específica. Comparar com/sem PC-TTA mede apenas
o efeito desse procedimento sobre o mesmo modelo final.

O próximo trabalho deve preservar estas duas tentativas e instrumentar
avaliações e checkpoints por fase. Deve conferir a aprendizagem na origem,
a distribuição das previsões antes/depois da adaptação, a procedência e
semântica dos rótulos e as diferenças já conhecidas entre artigo e código.
Uma mudança de cobertura dos lotes ou da atualização de C2 deve ser uma
execução separada e identificada. Não devemos escolher parâmetros usando os
rótulos alvo para forçar os números do artigo.

Nenhum terceiro treinamento foi iniciado. O código experimental de
pré-processamento continua fora dos commits, conforme a orientação anterior.
