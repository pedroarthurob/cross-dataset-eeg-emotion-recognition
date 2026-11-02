# Aprendizado na origem e controles de transferência — 26/10/2026

## Conclusão da rodada

**Nove treinamentos neurais e dois comparadores lineares concluídos. Ainda não
reproduzimos o desempenho do artigo, nem demonstramos uma melhoria robusta.**
Seleção de épocas exclusivamente na origem, todas as variantes reportadas.
Os [resultados numéricos completos](source-controls-20261026-results.md)
incluem acurácia, balanceada, macro-F1 e variação entre sementes.

No teste DEAP, a balanceada média por participante foi **52,79% ± 0,47 p.p.**
com o objetivo original, **51,44% ± 0,78** com CE e **50,84% ± 1,44** com
CE/log-PSD. A troca da perda reduziu a métrica nas três sementes, nesta divisão.
Os comparadores logísticos ficaram em 51,83% (PSD) e 47,77% (log-PSD).
O aparente ganho inicial de validação do log-PSD não se confirmou no teste.
As três sementes log-PSD selecionaram a época 1; original selecionou 6/2/5,
CE selecionou 1/8/11. Nenhuma seleção utilizou SEED.

Mesmo na reavaliação dos participantes de treino, os checkpoints escolhidos
ficaram em 53,81%, 53,94% e 54,49% de balanceada média por pessoa. A balanceada
agregada por janela pode ser bem maior: 60,04%, 59,39% e 61,65%. Essa diferença
mostra por que não usar o agregado como substituto da discriminação dentro de
cada participante. Não é um teste de capacidade máxima de memorizar o treino:
os checkpoints foram escolhidos pela validação, e o orçamento foi limitado.

Na transferência direta, as balanceadas médias foram 50,40%, 51,53% e 49,96%.
Com alinhamento de covariância, 51,02%, 51,03% e **52,57% ± 0,88 p.p.**.
Para CE/log-PSD, a acurácia alinhada foi **53,43%**, macro-F1 **44,16%**;
o efeito pareado do alinhamento foi positivo nas três sementes (+1,18, +3,15
e +3,50 p.p. de balanceada). Isso é evidência localizada sobre a transformação,
não uma justificativa para selecionar essa representação com rótulos alvo.
Seu teste DEAP não melhorou, e o efeito não foi universal nas outras condições.
O comparador logístico log-PSD alinhado teve 52,99% de acurácia, 52,95% de
balanceada e 52,95% de macro-F1, mas seu teste DEAP foi fraco.

Os novos modelos usam só 20 participantes de treino, 12 épocas de orçamento,
seleção na origem e não usam PC-TTA. Portanto, seus números não são comparação
controlada de ganho contra a reprodução completa anterior de 52,60%.
Muito menos explicam os 67,44% do artigo.

## Recomendação apoiada nestes resultados

**Priorizar representação e avaliação na origem antes de ampliar a adaptação.**
Não promover CE, log-PSD ou alinhamento de covariância a padrão nesta rodada.
Manter o objetivo/PSD original e a logística como comparadores, preservando
também as reproduções completas existentes. O ganho alvo do alinhamento merece
registro, mas não deve comandar a escolha de hiperparâmetros ou variantes.

A próxima rodada deve ser separada e previamente especificada: comparar a PSD
publicada a uma extração espectral convencional usando a janela completa,
com bandas e normalização definidas antes da avaliação, em validação agrupada
por participante DEAP. Isso testa uma hipótese diferente da simples aplicação
de log aos mesmos atributos. Incluir teste de capacidade de aprendizagem com
trials inteiros reservados dentro de pessoa e controle de permutação por trial;
não embaralhar rótulos por janela. Separar esse diagnóstico do teste entre
pessoas. Confirmar qualquer melhora na origem em várias divisões e sementes;
congelar então o protocolo para uma única avaliação alvo. Esta rodada futura
não foi executada nem apresentada como solução já validada.

Encerramos a sequência limitada aqui: os resultados não justificam investir
agora numa busca de margens de protótipos, filtros de confiança ou épocas de
adaptação. Essa decisão se apoia no aprendizado modesto na origem e na ausência
de ganho de generalização, não em procurar uma variante que se aproxime do alvo.

## Estado inicial e síntese do que já foi testado

O repositório foi inspecionado no commit `bb6cff9`, com alterações locais
preexistentes preservadas. Não havia GPU ocupada no início. Não se refez a
investigação dos rótulos: foi executado o verificador existente, que confirmou
os 160 hashes originais e o manifesto da recuperação. O README da raiz,
adaptações de hardware, datasets e resultados anteriores não foram editados.

As reproduções completas recuperadas continuam sem demonstrar transferência
equilibrada: DEAP → SEED original, 50,47% de acurácia e 49,95% de balanceada;
SEED → DEAP, 61,77% e 49,98%, abaixo do baseline majoritário em acurácia.
Alinhar canais levou a 52,60% / 52,43% em DEAP → SEED. Atualizar ambos os
classificadores deu 51,63% / 51,17% nativo e 52,35% / 52,00% alinhado.
Protótipos diferenciáveis deram 51,20% / 51,30%. São controles com semente 8.

O histórico negativo/neutro explica 99.630 janelas, mas seu controle deu
50,44% / 50,75%; é outra tarefa, não uma melhoria em negativo/positivo.
Recalibração isolada de BatchNorm e PC-TTA não resolveram o desempenho.
Poucos pseudo-rótulos passaram pelos filtros. PSD e DE lineares tiveram
balanceada média por participante próxima de 50% em três divisões. O controle
DE sem min–max já havia sido executado e foi preservado, não repetido.

## Perguntas desta rodada

1. A rede aprende e generaliza entre participantes DEAP antes da adaptação?
2. Simplificar o objetivo de pré-treino altera esse comportamento?
3. Log-PSD com padronização da origem é melhor que PSD com min–max por janela?
4. Quanto variam os resultados entre inicializações/ordens de treino?
5. Um alinhamento de covariância sem rótulos alvo altera a transferência?

O [protocolo e os comandos](../experiments/source_controls_20261026/README.md)
detalham as nove execuções neurais e dois comparadores lineares. O plano foi
salvo antes do treino. A validação usa seis participantes DEAP; o teste usa
outros seis; 20 ficam no treino. Uma divisão fixa, três sementes 8/18/28,
12 épocas por execução. Todas as escolhas de época são congeladas antes da
avaliação SEED. Nenhuma pontuação alvo escolhe variante, época ou limiar.

Estes são **experimentos novos**. A condição de objetivo original conserva a
fórmula do pré-treino, mas não executa o pipeline completo do artigo e usa
menos participantes de treino. Os controles anteriores permanecem referências
separadas. A reprodução do método descrito também não deve ser confundida
com estas alterações experimentais.

## Rastreabilidade

Evidências em `diagnostics/source-controls-20261026-v2/`; log externo
`diagnostics/source-controls-20261026-v2-launch.log`. O primeiro diretório,
sem sufixo, registra uma falha anterior ao treino na coleta de pacotes:
o ambiente UV não inclui pip. A correção usa importlib.metadata, sem instalar
nem atualizar dependências. Essa tentativa permanece preservada.

O novo código está em `experiments/source_controls_20261026/`. Quatro testes
matemáticos/de isolamento passaram, assim como os 46 testes preexistentes.
Hashes dos 126 arquivos de entrada efetivamente utilizados foram registrados.
Os rótulos alvo entram apenas na definição fixa do recorte negativo/positivo
e na avaliação; a transformação de covariância recebe somente características.

## Limites de interpretação

As três sementes não representam três divisões independentes. Os seis
participantes de teste já foram expostos a análises anteriores do projeto;
esta avaliação é exploratória. Janelas sobrepostas não são observações
independentes, e participantes compartilham estímulos. Métricas por trial DEAP
são secundárias e têm unidade diferente da métrica por janela do artigo.

O alinhamento de covariância é transdutivo e experimental, inspirado no
[CORAL de Sun, Feng e Saenko](https://ojs.aaai.org/index.php/AAAI/article/view/10306).
Aqui o alvo é transformado para a origem congelada, com regularização fixa,
sem treinamento supervisionado no alvo. Não é uma reprodução literal do CORAL.
Nenhuma conclusão desta rodada autentica integralmente os sinais DEAP.
