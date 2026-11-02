# Investigação da discrepância com o artigo — 25/10/2026

**Atualização posterior:** a [auditoria do histórico SEED](historical-seed-protocol-20261025.md)
encontrou uma explicação concreta para a contagem do artigo: o carregador de
2024 selecionava negativo e neutro. As conclusões abaixo registram os controles
de negativo/positivo; não devem ser confundidas com essa outra tarefa.

## Resultado consolidado

Os dois novos treinamentos terminaram com código de saída zero, às 11h33 e
11h47 de 25/10/2026 (America/Fortaleza). Os checkpoints estão completos,
com parâmetros finitos e código correspondente às cópias registradas. A pausa
do chat não interrompeu a fila local. A consolidação foi feita na retomada.

Em DEAP → SEED, com PC-TTA filtrado:

- Código original, canais nativos: **50,47% de acurácia; 49,95% balanceada**.
- Código original, canais alinhados: **52,60%; 52,43%**, respectivamente.
- Dois classificadores atualizados, canais nativos: **51,63%; 51,17%**.
- Dois classificadores atualizados, canais alinhados: **52,35%; 52,00%**.

O artigo informa 67,44% de acurácia nessa direção. O melhor controle local
continua sendo o alinhamento sozinho, com diferença de **14,84 pontos
percentuais**. O controle original nativo estava 16,97 pontos abaixo: houve
aproximação de 2,13 pontos com o alinhamento, mas esse ganho já existia antes
dos dois novos treinamentos. Atualizar C2 não trouxe um novo melhor resultado.
Não reproduzimos a eficácia do artigo.

Para isolar os ajustes de treinamento, a comparação principal usa inferência
sem TTA: atualizar C2 melhorou a balanceada em 1,21 ponto na ordem nativa
(12/15 participantes melhoraram), mas reduziu 0,42 ponto no alinhado
(9/15 melhoraram, com pioras maiores em outros participantes). Portanto, os
efeitos não são simplesmente somáveis. A diferença por participante no
alinhado é compatível com ganho ou perda no intervalo descritivo de bootstrap.
Todos os treinamentos usam apenas uma semente; não há comprovação de
robustez entre inicializações. O bootstrap é condicionado a esses modelos,
agrupa por participante e não resolve a dependência de estímulos compartilhados.

O PC-TTA mudou a acurácia dos novos modelos em menos de 0,02 ponto percentual.
O gargalo não parece ser a ausência de aumento na avaliação. Antes da
adaptação, a transferência nativa já estava perto de 50% de balanceada.

### Decisão e próximos passos

Preservar o controle original e o controle com alinhamento como referências.
Não tornar `both` o padrão por supor que esteja validado: ele segue a descrição
de atualização dos classificadores, mas não resolveu o desempenho.

A próxima intervenção prioritária é uma **variante separada com perdas de
centros realmente conectadas às características da rede**, com testes de
gradientes e regras explícitas para classes ausentes. Apenas ativar
`requires_grad` no tensor reconstruído não o reconecta à rede. A definição
dos centros e de sua atualização precisa ser documentada; essa variante será
uma implementação da interpretação matemática, não reprodução literal do
código publicado. As perdas padrão não foram alteradas nesta investigação.

Antes de qualquer escolha de limiares ou épocas, reservar participantes da
origem para validação e confirmar o resultado em mais sementes. Não usar os
rótulos do alvo para escolher a configuração vencedora. A confirmação do
recorte dos dados e da versão de código dos autores deve ocorrer em paralelo,
usando o rascunho de perguntas preparado. A mesclagem de datasets continua
sendo uma etapa posterior, com protocolo próprio.

## Escopo e preservação

Continuação da reprodução com o DEAP recuperado. Os dados, algoritmos padrão,
adaptações de memória e resultados anteriores permanecem preservados. Os novos
treinamentos usam opções experimentais já existentes, em diretórios separados.
Não há mistura supervisionada de datasets nem uso dos rótulos alvo para ajustar
perdas, selecionar amostras ou escolher épocas.

Dois controles completos foram definidos antes de observar seus resultados:

1. DEAP → SEED, semente 8, dois classificadores atualizados, canais nativos.
2. Mesma configuração, com canais SEED na ordem anatômica DEAP.

Ambos mantêm 20 épocas de pré-treino, 10 de agrupamento, até 5 rodadas de 10
épocas de adaptação, lote 64, Adam, learning rate 0,001 e weight decay 0,0005.
Os controles são comparados às execuções anteriores com C2 congelado, tanto
na ordem nativa quanto alinhada. A seleção pode alterar o número efetivo de
passos, apesar de o orçamento configurado ser o mesmo.

## Novas verificações

### Dados e contagens

Os 45 arquivos SEED, 675 ensaios e os rótulos pré-processados dos 15
participantes foram reconciliados. A ordem das variáveis coincide com o número
do ensaio; todos os rótulos coincidem com a sequência esperada no `label.mat`;
os PSDs são finitos e os hashes por participante são distintos.

As 102.600 janelas binárias são explicadas integralmente pelas entradas e pelo
recorte do código. O participante 1 contém 6.840 janelas binárias. Seu arquivo
de rótulos tem exatamente o SHA-256 registrado no ponteiro LFS do repositório
dos autores (`85740924043a90b3c546ace94366567edca2ba63edd8eef901389dec9e7bf597`).
O próprio ponteiro foi confrontado com a árvore do commit publicado
`5d3d8056e7ce969100bcc18e11f2b824c257c010`.

Portanto, a diferença para as 99.630 janelas descritas no artigo **não foi
explicada como um erro das adaptações locais**. A confirmação do recorte exato
dos autores continua pendente. Não foram removidas janelas para forçar a soma.

Há um limite útil: mantendo as previsões do controle original e apenas
removendo 2.970 janelas, a acurácia possível ficaria entre 49,00% e 51,98%.
Logo, essa diferença de contagem isolada na avaliação não explica alcançar
67,44%. Esse limite não se aplica a retreinar o modelo com outras entradas.

O `model.py` também coincide com o blob do commit dos autores e contém os
mesmos 34.288 parâmetros descritos no artigo. Não reduzimos a arquitetura para
caber na GPU. As verificações numéricas anteriores do pré-processamento
continuam válidas; não demonstram equivalência completa de treinamento entre
uma RTX 4060 e uma Tesla T4, mas não sustentam culpar a economia de memória
como explicação principal.

### Gradientes: teste do bloco real de treinamento

Um diagnóstico extraiu por AST o bloco de perda de adaptação do `main.py` e o
executou em três lotes reais, com o checkpoint final anterior, na CPU. Não
executou passos de otimizador; os parâmetros permaneceram idênticos.

As perdas de separação dos centros da origem e do alvo, e a perda de
alinhamento entre centros dos dois domínios, não possuem gradiente. Removê-las
da soma produziu **diferença exatamente zero nos gradientes**, nos três lotes.
Elas usam centros convertidos de arrays NumPy, desconectados da rede.
As atribuições relevantes foram comparadas por AST e coincidem com o código
publicado. Isso não foi introduzido pela economia de VRAM.

As demais perdas não são todas inativas: classificação, compactação e centro
combinado podem propagar gradientes. Nestes três lotes não houve pseudo-rótulo
alvo aprovado; esse recorte não representa todos os passos do treinamento.

### Poucos pseudo-rótulos aproveitados

No log anterior DEAP → SEED nativo, 113 de 121 registros de adaptação não
tinham exemplos alvo aprovados pelos filtros de confiança. A média era 0,066
exemplo por lote registrado; o máximo, 1. No alinhado anterior, eram 107 de
122 registros sem aprovados; média 0,139 e máximo 2.

Os logs registram um lote a cada 100 passos: estes números são uma amostra
sistemática, não uma contagem de todos os passos. Eles ajudam a explicar por
que confirmar a existência de algum gradiente alvo não garante adaptação
efetiva ao longo do treino. O limiar publicado de confiança não foi reduzido
para melhorar a pontuação no alvo.

### BatchNorm: controles sem retreino

Foram comparadas cinco políticas fixadas previamente: estatísticas salvas,
recalibração na origem, recalibração no alvo, estatísticas de lotes embaralhados
e de lotes cronológicos. As duas últimas são diagnósticos dependentes da
composição dos lotes; recalibrar no alvo também é transdutivo. Nenhum rótulo
entrou na recalibração e nenhum parâmetro treinável mudou.

No checkpoint nativo anterior, as balanceadas sem TTA foram, respectivamente,
49,95%, 50,74%, 49,96%, 49,77% e 49,84%. No alinhado anterior: 52,44%, 50,72%,
51,24%, 51,26% e 50,20%. Não há suporte para adotar uma recalibração simples
como solução geral. O problema de transferência já aparece antes da adaptação.

## Evidências e execução

Diretório de evidências: `diagnostics/investigation-20261025/`.

- `run_controls.py`, `jobs.json`, `both-native.log`, `both-aligned.log`: comandos,
  horários e conclusão dos treinamentos.
- `audit_seed_layout.py`, `seed-layout.json`: ensaios, rótulos, contagens e hash
  do artefato publicado.
- `audit_actual_losses.py`, `actual-loss-graph.json`: execução das perdas reais
  sem atualizar parâmetros.
- `upstream-loss-comparison.json`: igualdade das atribuições relevantes com
  o código publicado.
- `target-confidence-log-audit.json`: amostragem dos pseudo-rótulos aprovados.
- `audit_bn_policies.py`, `bn-native-original/`, `bn-aligned-original/`:
  controles de BatchNorm e previsões preservadas.
- `source-phase-equivalence.json`: comparação dos estados anteriores à
  adaptação. Pré-treino e agrupamento do novo controle nativo coincidem bit
  a bit com o controle original anterior.
- `tests.log`: verificações automatizadas do projeto.
- `summary.json`: quatro condições, diferenças pareadas por participante,
  conferência dos checkpoints, código e igualdade das etapas de origem.
- `collect_results.py`: consolidação reproduzível. Os 42 testes do projeto
  passaram; os scripts versionáveis também passaram na verificação de sintaxe.

Os procedimentos também foram preservados em uma pasta versionável,
`experiments/reproduction_audit_20261025/`, com instruções de execução.
O segundo controle reutiliza por link simbólico o cache SEED filtrado e
validado da reprodução anterior. A política, entradas e arquivos são
conferidos pelo mesmo verificador; só evita refazer a filtragem. A origem do
link está registrada em `cache-reuse.json`.

As dúvidas sobre o protocolo foram preparadas em
[um rascunho para os autores](reproduction-questions-for-authors.md), sem
envio externo.

Os novos diretórios de execução são
`diagnostics/reproduction/investigation-20261025-both-native/` e
`diagnostics/reproduction/investigation-20261025-both-aligned/`.
Cada um preserva código, configuração, avaliações por etapa, checkpoint de
retomada e resultados finais quando concluído. Dados e checkpoints continuam
fora do Git.

Referência numérica principal:
[artigo no arXiv, versão 1](https://arxiv.org/html/2411.12852v1).
A publicação final está identificada pelo
[DOI 10.1016/j.compbiomed.2024.109394](https://doi.org/10.1016/j.compbiomed.2024.109394);
o texto integral da editora não ficou acessível nesta conferência (HTTP 403).
