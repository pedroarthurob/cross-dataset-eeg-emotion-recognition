# SEED: o protocolo de 2024 selecionava negativo e neutro

## Resultado final — conferido em 26/10/2026

O treinamento terminou sem erro às 16h35 de 25/10 (America/Fortaleza).
O checkpoint está completo, seus tensores são finitos e os hashes do código
foram conferidos. Pré-treino e agrupamento da origem coincidem bit a bit com
o controle nativo anterior. Não há treinamento ativo após esta conferência.

Com PC-TTA, o controle negativo/neutro obteve **50,44% de acurácia**, **50,75%
de balanceada** e macro-F1 de 39,07%, nas 99.630 janelas. Sem TTA, os valores
foram praticamente iguais: 50,44% e 50,76%. A diferença para os 67,44% de
acurácia publicados é **17,00 pontos percentuais**. Portanto, este controle
não recuperou o desempenho do artigo.

O modelo previu neutro em 93,56% das janelas: recuperou 94,32% dos neutros,
mas apenas 7,18% dos negativos. Predizer sempre a classe majoritária daria
50,36% de acurácia, praticamente o mesmo resultado. Não há reconhecimento
equilibrado útil demonstrado por essa execução.

A descoberta histórica explica a contagem e as proporções, mas não explica
sozinha a acurácia publicada. Também não autoriza chamar negativo/neutro de
negativo/positivo. O melhor controle local da tarefa negativo/positivo
permanece o alinhado anterior, com 52,60% de acurácia e 52,43% de balanceada.
As tarefas têm classes diferentes; seus escores não constituem uma comparação
direta de melhoria de um mesmo reconhecedor.

Evidência consolidada:
`diagnostics/historical-seed-control-20261025/completion-verification.json`.
Limites: uma semente, protocolo transdutivo e correções locais de execução
documentadas. O histórico não é uma certificação dos experimentos dos autores.

## Descoberta

O carregador disponível quando o artigo foi divulgado selecionava **negativo
e neutro**, embora o artigo descreva negativo e positivo. Essa seleção explica
exatamente a contagem e as proporções de classes informadas no texto.

A cadeia de evidências é:

1. A [documentação oficial SEED](https://bcmi.sjtu.edu.cn/home/seed/seed.html)
   define os rótulos originais como -1 negativo, 0 neutro e +1 positivo.
2. O `data_processor.py` do commit de 19/11/2024 soma 1 aos rótulos. Os arquivos
   gerados ficam, portanto, com **0 negativo, 1 neutro e 2 positivo**.
3. O [carregador de novembro de 2024](https://github.com/RyersonMultimediaLab/EmotionRecognitionUDA/blob/5700127a57ae7e6dfacb184707930db65aca186b/load_data.py)
   seleciona 0 e 1. O commit inicial também fazia essa seleção.
4. Em [29/04/2026, uma alteração dos autores](https://github.com/RyersonMultimediaLab/EmotionRecognitionUDA/commit/9aac38448104cb520902433641b8afdf7fb58488)
   trocou a condição de 1 para 2. O patch dessa alteração contém precisamente
   essa mudança no carregador.
5. Nos arquivos locais auditados, há 50.175 janelas negativas, 49.455 neutras
   e 52.425 positivas. **Negativo + neutro = 99.630**, com 50,36% e 49,64%.
   São exatamente a contagem e as proporções publicadas no artigo.
   Negativo + positivo = 102.600, como na reprodução atual.

Isso é evidência forte de uma discrepância histórica de definição da tarefa.
Sem os checkpoints e registros experimentais dos autores, não podemos afirmar
que toda execução que gerou uma tabela do artigo usou essa seleção. A
coincidência numérica e o código contemporâneo ao artigo, porém, tornam essa
hipótese bem mais específica que uma diferença inexplicada de arquivos.

## Implicação para o TCC

Há duas perguntas distintas:

- Conseguimos reproduzir o **procedimento histórico de código** dos autores?
- Conseguimos reconhecer **valência negativa versus positiva** entre DEAP e SEED?

Um resultado obtido com SEED negativo/neutro não responde à segunda pergunta.
Não é adequado substituir os positivos por neutros para anunciar que a
acurácia negativa/positiva melhorou. O protocolo atual semanticamente correto
continua preservado; o histórico fica identificado como controle separado.

O aumento do número de janelas de 99.630 para 102.600 decorre de **substituir
uma classe inteira**, não simplesmente acrescentar 2.970 exemplos. Portanto,
o limite de acurácia calculado anteriormente para só remover 2.970 janelas
não se aplica a esta hipótese. Ele continua correto para a condição restrita
de remoção que foi explicitamente analisada.

## Controle experimental

Foi criado um controle DEAP → SEED, semente 8, canais nativos e atualização
`original`. Somente a seleção SEED muda para negativo/neutro, tanto no
carregamento de treinamento quanto na avaliação. Os rótulos DEAP recuperados,
as características e o orçamento permanecem iguais. A conferência verificou
as 99.630 linhas, rótulos e características em todos os 15 participantes.

Não foram alterados datasets ou o algoritmo padrão. A cópia isolada preserva
as correções locais de execução, a avaliação com PC-TTA filtrado e o controle
de checkpoint. É um controle da seleção histórica de classes, não execução
byte a byte de todo o programa de 2024. Seus resultados recebem explicitamente
os nomes `negative` e `neutral`.

Código e plano: `diagnostics/historical-seed-control-20261025/`.
Treinamento: `diagnostics/reproduction/historical-seed-control-20261025/`.
Procedimento versionável:
`experiments/reproduction_audit_20261025/run_historical_seed_control.py`.

Uma reavaliação preliminar de pesos congelados, sem retreino, deu 48,64% de
acurácia antes da adaptação e 51,09% depois da adaptação feita anteriormente
com negativo/positivo, agora avaliados em negativo/neutro. Portanto, trocar
apenas o conjunto avaliado não recupera automaticamente a acurácia publicada.

Os arquivos históricos completos, patches e respostas de API foram salvos
em `upstream-2024/` e em
`diagnostics/prototype-control-20261025-v2/later-author-repository/`.
Também foi inspecionado um repositório posterior dos autores; os três arquivos
de pesos ali listados eram vazios, não fornecendo um checkpoint de referência.
