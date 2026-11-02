# Encerramento dos diagnósticos e transição para a comparação principal

**Estado em 26/10/2026: diagnósticos encerrados por decisão do projeto.**
A próxima etapa é a [comparação principal de modelos, protocolo v1](main-comparison-protocol-v1.md).
As recomendações de “próximo diagnóstico” nos relatórios antigos são registros
históricos; este documento substitui aquelas recomendações como plano ativo.
Não será necessário alcançar a acurácia do artigo para concluir a comparação
ou sustentar um TCC cientificamente válido.

## Conclusão central

Há informação aproveitável no DEAP quando o modelo recebe calibração rotulada
da própria pessoa. Essa associação se manteve modestamente em blocos posteriores
no tempo, acima dos controles de rótulos permutados. A generalização entre
pessoas e entre DEAP/SEED, porém, continuou fraca nos modelos e condições
testados. As mudanças investigadas não recuperaram o desempenho do artigo.

Isso não prova ausência de informação emocional, impossibilidade de UDA ou
invalidade do artigo. Também não autoriza atribuir a diferença automaticamente
ao hardware ou a uma nova falha dos sinais. A conclusão é limitada às
implementações, dados e protocolos documentados.

## O que foi resolvido ou explicado

**Labels DEAP.** As alterações dos labels do espelho Kaggle foram corrigidas
com a correspondência participante/Experiment_id da planilha auditada.
`data/DEAP/recovered-labels-v1/` é a referência fixa: 1.280 trials e 74.240
janelas; 426 trials e 24.708 janelas mudaram de classe. Sinais e características
originais foram preservados. A recuperação dos rótulos não equivale à
autenticação integral dos sinais contra uma distribuição oficial.
[Evidência e procedimento](deap-recovery.md).

**Classes SEED.** O carregador histórico de novembro de 2024 selecionava
negativo/neutro, explicando exatamente as 99.630 janelas publicadas. A tarefa
negativo/positivo tem 102.600 janelas locais. O controle histórico deu 50,44%
de acurácia e 50,75% de balanceada e não recuperou os 67,44% do artigo.
São tarefas diferentes; negativo/neutro não é uma melhoria de negativo/positivo.
[Auditoria histórica](historical-seed-protocol-20261025.md).

**Código e execução.** A arquitetura original tem os 34.288 parâmetros
publicados. Auditorias numéricas do pré-processamento e da execução não
sustentaram as adaptações de memória como causa principal. Algumas perdas
de centros do código publicado não propagam gradientes para a rede. A variante
diferenciável testada não resolveu a transferência. Poucos exemplos alvo
passaram pelos filtros de confiança; recalibração isolada de BatchNorm e
PC-TTA também não explicaram a diferença.
[Investigação](investigation-20261025.md) e [controle de protótipos](prototype-control-20261025.md).

## Reprodução: resultado não alcançado nas condições locais

Com os rótulos recuperados, semente 8, canais nativos e PC-TTA:

- DEAP → SEED: **50,47% de acurácia; 49,95% de balanceada**.
- SEED → DEAP: **61,77% de acurácia; 49,98% de balanceada**. O baseline
  majoritário tinha 63,13% de acurácia, evidenciando o problema de interpretar
  acurácia simples em classes desbalanceadas.

Alinhar canais deu 52,60% / 52,43% em DEAP → SEED. Atualizar dois
classificadores deu 51,63% / 51,17% na ordem nativa e 52,35% / 52,00% na
alinhada. Protótipos diferenciáveis deram 51,20% / 51,30%. Esses controles
completos usam predominantemente uma semente e não demonstram robustez entre
inicializações. [Resultados completos recuperados](reproduction-recovered-results.md).

Manter três categorias no texto do TCC:

1. **Reprodução do código publicado:** código de referência e correções
   locais necessárias à execução, com versões e divergências explícitas.
2. **Interpretação do método descrito:** alterações motivadas pelo texto,
   como atualizar ambos os classificadores ou formular centros diferenciáveis;
   não presumir que correspondam à implementação usada pelos autores.
3. **Experimentos novos:** extrações, classificadores, validações e controles
   desenhados neste projeto. A comparação principal pertence a essa categoria.

## O que os controles na origem acrescentaram

**Treinamento e representação.** Na rodada de três sementes e uma divisão
DEAP, a balanceada média por pessoa no teste foi 52,79% com objetivo original,
51,44% com CE e 50,84% com CE/log-PSD. O periodograma com janela completa,
mantendo o objetivo original, deu 51,53%, contra 52,79% da PSD publicada.
Comparadores lineares em três divisões não mostraram vantagem consistente
da nova extração. Isso não estabelece a melhor representação possível;
encerra essas hipóteses como soluções demonstradas nesta investigação.
[Controles de origem](source-controls-20261026.md) e [comparação espectral](spectral-controls-20261026.md).

**Aprendizagem individual.** Reservando trials inteiros dentro de pessoa,
a balanceada por trial foi 59,78% na PSD publicada e 59,54% no periodograma,
contra 49,93% e 49,44% nos controles permutados. Modelos individuais também
superaram os treinados em outras pessoas nos mesmos trials avaliados.
As tarefas usam conjuntos de treino diferentes e o resultado não é UDA.
[Diagnóstico individual](individual-controls-20261026.md).

**Tempo e calibração.** Com 30 trials iniciais e teste nos dez finais,
as balanceadas por trial foram 59,12% e 61,04%, com controles próximos de 50%.
Na confirmação interna com participantes separados e três blocos futuros,
as médias ficaram em 59,67%/59,55% para cinco/dez trials na PSD publicada e
58,84%/60,71% na completa. Mais calibração não melhorou uniformemente todas
as pessoas. A divisão por participante foi feita nessa rodada, mas todos
os dados já haviam aparecido em análises anteriores: não é validação externa.
[Diagnóstico temporal](temporal-controls-20261026.md) e [confirmação interna](temporal-confirmation-20261026.md).

Esses números por trial não devem ser comparados diretamente com a acurácia
por janela do artigo. Tampouco demonstram transferência entre datasets.
As permutações foram controles exploratórios com dependência entre trials,
não testes confirmatórios que eliminem efeitos de tempo, estímulo ou sessão.

## Decisão de encerramento

Já há evidência suficiente para documentar a reprodução não alcançada e
justificar uma comparação controlada de classificadores. O retorno de novos
diagnósticos semelhantes tornou-se pequeno para a pergunta principal.

Ficam fora da próxima etapa: novas buscas de protótipos, limiares de confiança,
normalização alvo, extrações espectrais, calibração individual, permutações,
autenticação de datasets e tentativa de aproximar artificialmente o número
do artigo. Uma falha concreta de implementação poderá ser corrigida e
registrada; isso não é autorização para reabrir uma busca metodológica.

O trabalho anterior passa a sustentar os capítulos de dados, reprodução e
limitações. A etapa seguinte responderá: **como modelos de famílias diferentes
se comparam na mesma tarefa de transferência, com os mesmos atributos e sem
usar labels alvo para seleção?** Seu protocolo está congelado separadamente.
Nenhum novo treinamento foi iniciado nesta consolidação. O README principal,
dados, adaptações de hardware e resultados anteriores foram preservados.
