# DEAP: confirmação interna em outros blocos temporais

Protocolo fixado antes dos ajustes em
`diagnostics/temporal-confirmation-20261026/plan.json`. Todos os resultados
são mantidos, sem seleção de orçamento ou representação por desempenho.

## Execução

```bash
.venv/bin/python experiments/temporal_confirmation_20261026/test_protocol.py
.venv/bin/python -u experiments/temporal_confirmation_20261026/run.py
.venv/bin/python experiments/temporal_confirmation_20261026/summarize.py
```

O executor recusa saída existente. Para repetir, usar outro OUT explícito;
não há retomada automática. Dados e resultados anteriores ficam preservados.

## Separação por participante

Uma permutação de IDs com semente 20261027 define 16 pessoas de desenvolvimento
e 16 de confirmação, sem interseção. Os ajustes de desenvolvimento terminam
antes de carregar os arrays EEG/labels das pessoas de confirmação. Um arquivo
`confirmation-lock.json` registra o hash do plano, do código e dos resultados
de desenvolvimento antes da etapa de confirmação. O CSV compartilhado de
metadados é lido no início somente para mapear ordem de apresentação.

Não ocorre busca no desenvolvimento: modelos, duas representações, dois
orçamentos e métricas já estão fixados. A separação permite reportar a
consistência em pessoas distintas sem escolher condições na confirmação.
Todas as pessoas DEAP já apareceram em análises anteriores do projeto.
Portanto, trata-se de **confirmação interna exploratória**, não de coorte
externa intocada ou validação confirmatória sem exposição histórica.

## Calibração e blocos futuros

Calibração com apresentações 1–5 ou 1–10, e teste nos blocos 11–20, 21–30 e
31–40. O modelo não é atualizado entre os blocos. Não se acrescentam labels
de um bloco avaliado ao treino do seguinte. A ordem real vem de `Trial` no
CSV, com `Experiment_id` mapeando os atributos; `Start_time` crescente é
conferido. Nenhuma janela sobreposta atravessa a divisão.

Mesma logística C=1 balanceada, lbfgs, max_iter=2000, min–max por janela e
StandardScaler ajustado apenas nos trials de calibração. PSD publicada e
periodograma completo preservados. Treino de classe única usa modelo constante.
Calibração rotulada individual é permitida explicitamente; esse cenário não
equivale a UDA sem rótulos do participante alvo. Nenhum dado SEED é carregado.

## Controles e eficiência

19 pares de deslocamentos circulares não nulos por pessoa/orçamento/bloco,
iguais para ambas as representações. Deslocam labels de treino e teste
separadamente, mantendo juntos os labels das 58 janelas de cada trial.
Cada modelo de deslocamento do treino é ajustado uma vez e suas previsões
são reutilizadas em todos os blocos e pares que usam esse deslocamento.
Isso é exatamente equivalente a repetir o ajuste determinístico e não
envolve labels futuros no aprendizado. São 128 modelos reais e 832 modelos
de treino deslocado, incluindo constantes; 384 avaliações reais por bloco
e 7.296 avaliações nulas.

Reutilização não cria novas replicações independentes. Deslocamentos distintos
podem produzir labels iguais. Circularidade introduz junções artificiais e
não demonstra estacionariedade dos trials. Distribuições nulas são apenas
descritivas, sem p-valores ou afirmações confirmatórias de significância.

## Métricas

Principal: balanceada por trial, obtida por média das probabilidades das
58 janelas. Secundárias: métricas por janela, acurácia, macro-F1 com duas
classes e baseline majoritário da calibração. Por bloco, reportam-se os
participantes elegíveis; BA é ausente se o teste contém só uma classe.
Na média dos blocos, primeiro se calcula a média dos blocos elegíveis de cada
pessoa, depois a média com peso igual por pessoa. Outros escores permanecem
disponíveis mesmo para blocos de classe única. Comparações 10–5 são pareadas
nas mesmas pessoas e blocos. Não usar quantidade de janelas como n independente.

Todas as probabilidades são float64. Divisões, ordem temporal, código,
versões, modelos, previsões e hashes são preservados. A consolidação
recalcula todas as avaliações reais/nulas e verifica o arquivo de bloqueio
do protocolo e os hashes. Três testes conferem pessoas disjuntas, calibração
anterior a todos os blocos e sorteios reproduzíveis de deslocamentos válidos.
