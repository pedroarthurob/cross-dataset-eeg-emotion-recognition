# DEAP: aprendizado individual e permutação por trial

Protocolo fixado em `diagnostics/individual-controls-20261026/plan.json`
antes de ajustar os modelos. Sem acesso ao SEED, sem escolha de configuração
pelos rótulos alvo. O objetivo é diagnosticar associação útil dentro de pessoa,
separando-a da generalização entre pessoas.

## Execução

```bash
.venv/bin/python experiments/individual_controls_20261026/test_protocol.py
.venv/bin/python -u experiments/individual_controls_20261026/run.py
.venv/bin/python experiments/individual_controls_20261026/summarize.py
```

O executor recusa uma saída existente. Os resultados anteriores e os dados
não são alterados. Não há retomada automática: para repetir integralmente,
usar outro `OUT` explícito. O script usa atributos publicados e o cache da
extração convencional da rodada espectral, conferindo seus hashes.

## Modelos e divisões

- 32 participantes, 40 trials por pessoa, 58 janelas por trial, labels
  recuperados de valência >4,5. Participantes com menos de dois trials numa
  classe seriam excluídos com razão registrada.
- Para cada pessoa: 30 trials de treino e 10 de teste, divisão estratificada
  com sementes 8/18/28. Todas as janelas de um trial ficam do mesmo lado.
  Os mesmos trials são usados para as duas representações e suas permutações.
- PSD publicada e periodograma completo já calculado, ambos com min–max por
  janela e StandardScaler ajustado exclusivamente nos trials de treino.
- Regressão logística balanceada, C=1, lbfgs, max_iter=2000. Configuração fixa,
  sem seleção de hiperparâmetros ou épocas e sem necessidade de uma terceira
  partição de validação. Não são treinadas redes nesta rodada.
- Previsão por trial: média das probabilidades de suas 58 janelas, seguida de
  argmax. É diferente do voto majoritário usado no diagnóstico histórico de
  25/10; não anunciar a diferença de scores como efeito de uma única mudança.

São 192 ajustes reais (32 × 3 × 2) e 3.648 ajustes permutados (×19).

## Controle de permutação

Para cada pessoa/divisão, 19 permutações independentes são geradas por sementes
reproduzíveis, compartilhadas entre representações. Os rótulos de treino são
embaralhados entre os 30 trials de treino; os rótulos de teste são embaralhados
separadamente entre os dez trials de teste. Assim se preservam as proporções
exatas em cada partição, condicionadas à divisão estratificada original.

Cada rótulo permutado é repetido em TODAS as 58 janelas do trial. Não se
embaralham janelas, não se permutam rótulos dentro de um trial e não se
reutilizam os labels reais de teste para pontuar o modelo nulo. Todo modelo
permutado é retreinado e avaliado com os rótulos correspondentes à permutação.
O scaler pode ser reutilizado entre permutações porque não usa rótulos.

Este controle verifica a associação condicional entre características e
rótulos. Trials podem ter dependências temporais e de contexto, e o conjunto
não estabelece intercambiabilidade completa. Com 19 permutações, reportamos
distribuições/percentis descritivos; não um teste confirmatório nem alegações
de significância por pessoa ou corrigidas para múltiplas comparações.

## Comparação com generalização entre pessoas

Reutilizadas previsões congeladas dos modelos lineares/min–max da rodada
espectral (três divisões com 20 pessoas no treino e seis no teste). Para cada
pessoa ausente do treino entre pessoas, selecionamos exatamente os mesmos
dez trials reservados no diagnóstico individual e comparamos as métricas.
Labels, identidade e ordem dos trials são conferidos. Não há novo ajuste ou
seleção dos modelos entre pessoas.

Esse pareamento iguala o conjunto de teste, mas não o conjunto de treino:
o modelo individual recebe 30 trials rotulados da própria pessoa; o outro
recebe dados de 20 pessoas diferentes. É uma comparação diagnóstica entre
cenários de calibração, não uma estimativa causal isolada do efeito de identidade.
As três divisões entre pessoas e as três divisões de trials se sobrepõem.

## Métricas e verificações

Acurácia, balanceada e macro-F1 por pessoa, divisão e unidade (janela/trial).
Primeiro calculamos a média das três divisões por pessoa; depois damos o mesmo
peso às 32 pessoas. As 19 médias globais de permutação têm os mesmos pesos.
O intervalo percentil 5–95% descreve esses sorteios, não a incerteza populacional.
Não usamos o número de janelas como tamanho amostral independente.

Também são reportados ressubstituição de treino, baseline majoritário definido
no treino, diferenças real–permutado por pessoa e comparação entre cenários
nos mesmos trials. Preservamos hashes, versões, código, divisões, todos os
rótulos permutados, coeficientes reais e probabilidades reais/permutadas.

Três testes verificam separação de trials/janelas, integridade e reprodutibilidade
da permutação e cálculo por trial. A consolidação recalcula as métricas das
probabilidades salvas e confere hashes de entradas/código. Dados previamente
analisados e estímulos compartilhados limitam a interpretação a diagnóstico
exploratório. Desempenho individual não demonstra transferência DEAP → SEED.

## Precisão das probabilidades preservadas

O executor desta rodada salvou probabilidades nulas em float32, mas calculou
métricas em float64. A conferência identificou um único caso de decisão perto
de 0,5 arredondada para empate. `summarize.py` refaz deterministicamente esse
ajuste, exige igualdade exata com o arquivo float32 e com as métricas originais,
e salva a probabilidade float64 em `verification-repairs/`, preservando o NPZ
original. O detalhe fica em `precision-verification.json`. Esse reajuste é
verificação, não uma nova permutação ou mudança de resultado.
