# DEAP: aprendizado individual versus generalização entre pessoas

## Conclusão — 26/10/2026

**Há associação aproveitável entre atributos e rótulos dentro da própria
pessoa, mas a generalização entre pessoas continua mais fraca.** O diagnóstico
concluiu 192 modelos reais e 3.648 modelos com permutação de rótulos por trial,
nas 32 pessoas DEAP. Não houve uso do SEED ou seleção pelos rótulos alvo.

As métricas abaixo são médias com peso igual por pessoa, após média das três
divisões de trials. Na avaliação por janela:

- PSD publicada: acurácia **56,12%**, balanceada **54,70%**, macro-F1 **53,17%**.
  A balanceada permutada foi **49,93%**, diferença de **+4,77 p.p.**.
- Periodograma completo: acurácia **57,04%**, balanceada **55,55%**, macro-F1
  **53,94%**. A balanceada permutada foi **49,85%**, diferença de **+5,70 p.p.**.

Ao avaliar um trial pela média das probabilidades de suas 58 janelas:

- PSD publicada: acurácia **63,85%**, balanceada **59,78%**, macro-F1 **57,33%**.
  Controle permutado: balanceada **49,93%**, diferença **+9,86 p.p.**.
- Periodograma completo: acurácia **63,75%**, balanceada **59,54%**, macro-F1
  **57,07%**. Controle permutado: balanceada **49,44%**, diferença **+10,10 p.p.**.

A maioria definida no treino tem acurácia média de **64,69%**, balanceada
**50,00%** e macro-F1 **39,08%**. Portanto, os modelos não superaram essa
referência em acurácia simples; mostraram maior equilíbrio entre classes.
Não interpretar aproximadamente 64% de acurácia individual como desempenho
equivalente ao artigo ou como transferência bem-sucedida.

O desempenho real médio ficou acima das faixas descritivas de permutação.
Por trial, essas faixas 5–95% foram 46,70–52,49% para PSD publicada e
46,88–52,56% para periodograma. Não são intervalos de confiança nem testes
confirmatórios: são apenas 19 sorteios e trials dependem do contexto temporal.
Na média por pessoa, 26/32 participantes superaram sua própria média nula por
trial com PSD publicada, e 24/32 com periodograma; isso também não constitui
uma contagem de participantes com efeito estatisticamente significativo.

## Comparação pareada nos mesmos trials

Foram reutilizadas previsões dos modelos lineares/min–max da rodada espectral,
treinados em 20 outras pessoas. Para cada pessoa reservada naquelas divisões,
selecionamos exatamente os mesmos trials de teste do diagnóstico individual.
O conjunto de teste é igual; os conjuntos e volumes de treino são diferentes.

Com PSD publicada, a balanceada por trial individual versus entre pessoas foi:

- Divisão 20261026: **67,02% versus 52,61%**; diferença +14,42 p.p.
- Divisão 20261027: **59,89% versus 47,35%**; diferença +12,54 p.p.
- Divisão 20261028: **54,25% versus 50,12%**; diferença +4,14 p.p.

Com periodograma completo, as diferenças foram +14,23, +4,82 e +4,09 p.p.
Na avaliação por janela, também foram positivas nas três divisões para ambas
as representações: +1,68 a +5,25 p.p. na publicada; +2,56 a +5,85 p.p. na
completa. As divisões compartilham pessoas: não são replicações independentes.
É uma comparação de cenários com/sem calibração rotulada da própria pessoa,
não uma estimativa causal isolada da identidade do participante.

## O que a evidência permite concluir

A fraca transferência não implica ausência completa de informação nos dados.
Um modelo simples aproveita associações individuais acima do controle
permutado, sobretudo quando agrega as janelas do trial. Essa agregação muda
a unidade de avaliação e não deve ser comparada diretamente às métricas por
janela do artigo. O periodograma teve pequena vantagem por janela e nenhuma
vantagem por trial; não há motivo para declarar uma representação vencedora.

Persistem grande diferença entre treino e teste e variação entre pessoas.
Na ressubstituição por trial, a balanceada chegou a **94,14%** com PSD
publicada e **94,34%** com periodograma, frente a aproximadamente 60% no teste.
Isso mostra capacidade de ajustar os trials de treino, mas não alta
generalização. Associações com ordem temporal, estímulo e contexto de gravação
podem contribuir; permutar rótulos não prova que o sinal capturado seja
exclusivamente emocional.

**Recomendação:** priorizar a variabilidade entre pessoas e a estabilidade
temporal da calibração. Um próximo controle útil é reservar blocos temporais
de trials e comparar diferentes quantidades de calibração individual, com
regras fixadas na origem e controles de permutação adequados à dependência.
Esse próximo controle não foi executado nesta rodada. Não ampliar agora a
busca de protótipos ou filtros de confiança no SEED com base nesses resultados.
Calibração supervisionada individual deve permanecer separada da tarefa UDA,
na qual não se dispõe de rótulos do participante alvo.

## Protocolo e preservação

O [protocolo executável](../experiments/individual_controls_20261026/README.md)
foi fixado antes dos ajustes. Por pessoa: 30 trials de treino e dez de teste,
estratificados nas sementes 8/18/28. Todas as 58 janelas de um trial permanecem
na mesma partição. Modelo fixo: logística balanceada C=1, min–max por janela
e StandardScaler ajustado somente no treino. Labels: `recovered-labels-v1`.
Não houve seleção de hiperparâmetros; todos os resultados foram reportados.

Cada uma das 19 permutações embaralha rótulos de trials separadamente dentro
do treino e do teste, preservando as contagens das classes de cada partição.
Um rótulo permutado é compartilhado por todas as janelas do respectivo trial.
Os modelos são retreinados e pontuados contra os rótulos permutados, não
contra os reais. As mesmas divisões e sorteios são usados nas duas representações.
O controle é condicionado à divisão e não estabelece intercambiabilidade
completa dos trials. Janelas não são tratadas como observações independentes.

Esta rodada amplia o diagnóstico de 25/10 com três divisões, controle nulo e
comparação de cenários no mesmo teste. O diagnóstico antigo usava voto
majoritário por trial; aqui usamos probabilidade média. Os resultados não
devem ser tratados como uma comparação que muda um único fator.

## Evidências verificadas

- [Resultados numéricos completos](individual-controls-20261026-results.md).
- `diagnostics/individual-controls-20261026/`: plano, código, versões,
  hashes, divisões, rótulos permutados, modelos reais e probabilidades.
- `participant-split-metrics.csv`: 384 linhas de resultados reais por
  pessoa/divisão/representação/unidade. `participant-summary.csv`: médias
  por pessoa, diferenças real–nulo e ajuste de treino.
- `matched-cross-person.json`: 108 comparações nos mesmos trials;
  `matched-summary.json`: métricas por cenário e divisão entre pessoas.
- `verification.json`: 192 avaliações reais e 3.648 nulas recalculadas;
  hashes de código e dos 128 arquivos de entrada conferidos. Três testes
  de protocolo passaram. Os arquivos anteriores não foram modificados.

A primeira conferência detectou um caso de arredondamento das probabilidades
nulas salvas em float32: pessoa 26, PSD publicada, divisão 28, permutação 5.
Uma decisão de janela próxima de 0,5 virou empate após salvar; a métrica por
trial não mudou. Reajustamos apenas esse modelo com a mesma configuração.
Suas probabilidades, convertidas a float32, coincidem exatamente com o arquivo
original; em float64 recuperam exatamente as métricas originais do treino.
O NPZ original permanece intacto. A cópia float64 fica em
`verification-repairs/`, com explicação em `precision-verification.json`.
Os 3.648 modelos nulos originais mais um reajuste de conferência não devem ser
contados como 3.649 permutações independentes.

![Aprendizado individual versus permutação](../diagnostics/individual-controls-20261026/individual-vs-permutation.png)

O conjunto já foi analisado anteriormente, portanto este teste é exploratório.
Não houve nova investigação da procedência ou autenticação dos sinais.
