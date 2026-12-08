# FRA–GER: regularização mais forte e rede pequena

Execução de 07/11/2026, para a reunião de orientação de 09/11/2026.
Extensão exploratória autorizada após a rodada logística e a inspeção de treino
versus teste. Os resultados anteriores foram preservados e não foram substituídos.

## Conclusão

**A seleção por validação favoreceu regularização mais forte na maioria dos
ajustes e melhorou a generalização da regressão em relação à configuração
anterior. A rede pequena também produziu ganhos, mas não foi superior em todas
as condições. O benefício da mistura depende da base, do modelo e do controle de volume.**

Com volume completo, a regressão selecionada treinada na mistura atingiu 47,42%
de acurácia balanceada no FRA e 45,54% no GER, contra 41,00% e 38,63% da
regressão anterior com C=1. Esses avanços não devem ser confundidos com o efeito
da mistura: também é necessário comparar com o treino isolado selecionado pela
mesma validação, que deu 44,00% no FRA e 40,80% no GER.

Com a rede, a mistura melhorou a média no FRA tanto com volume completo quanto
igualado. No GER, a diferença média da mistura foi pequena com volume completo
e praticamente nula com volume igualado. Não há um vencedor universal ou
evidência de efeito causal de cultura/idioma.

## Pergunta e percurso

A rodada logística anterior usava configuração fixa e encontrou aproximadamente
99% no treino isolado, mas 40–42% em participantes reservados. Isso motivou
esta hipótese: regularização mais forte ou um modelo não linear pequeno pode
melhorar o reconhecimento em outras pessoas?

A extensão foi decidida depois de ver os resultados anteriores. Mantivemos os
mesmos participantes externos para permitir comparação pareada, mas isso não
cria um novo teste externo historicamente inédito. As estimativas são exploratórias.
Nenhum resultado antigo foi corrigido para parecer mais favorável.

## Dados e separação por participante

Mesmas características de entropia diferencial (DE) fornecidas de 1 segundo,
62 canais e cinco bandas, totalizando 310 atributos por trecho. Três classes:
negativa, neutra e positiva. Oito participantes por base, 24 sessões FRA e 20 GER.
Não foram usados sinais originais, movimentos dos olhos ou a versão de 4 segundos.

Mantivemos as quatro divisões externas da rodada anterior, com duas pessoas
de cada base no teste e seis de cada base no desenvolvimento. Dentro dessas
seis, duas divisões internas alternam três pessoas no ajuste e três na validação.
Todas as sessões de uma pessoa ficam juntas. As pessoas externas não ajustam
padronização, pesos, configuração ou época. Cada pessoa é avaliada externamente
uma vez por condição/semente, com um modelo que não usou seus dados no treino.

A validação das duas bases é disponível igualmente a todas as composições,
inclusive aquelas treinadas em apenas uma base. Portanto, a extensão é
supervisionada; não é adaptação sem rótulos da outra base.

Seis condições: treino somente FRA, somente GER e mistura, usando todos os
trechos disponíveis ou o mesmo total de trechos. Em cada treino interno e
refit externo, o controle recalcula N=2*floor(min(n_FRA,n_GER)/2), somente a
partir do treino disponível. A mistura recebe N/2 de cada base; os singles
recebem N. Seleção por rodízio de pessoas/sessões, sem labels e sem reposição.
Validação/teste nunca são reduzidos. Os pools externos são idênticos aos da
rodada anterior, inclusive no regime igualado.

## Modelos e seleção

**Regressão logística:** três valores de C, [0,0001; 0,01; 1]. Menor C impõe
regularização mais forte, limitando o crescimento dos coeficientes. O valor
anterior C=1 foi mantido como candidato. Solver lbfgs, penalidade L2, tol=1e-4,
até 2.000 iterações, pesos inversos de frequência das classes calculados no
treino efetivo. Os regressores convergiram; não houve expansão da grade.

**Rede pequena:** perceptron multicamadas (MLP) 310→64→3, ativação ReLU,
dropout 0,3, sem BatchNorm. Adam com taxa 0,001, lotes de 512, dois níveis de
weight_decay [0,01; 0,001], até 30 épocas. Duas inicializações na seleção
(sementes 8/18) e três nos refits finais (8/18/28). Não foi escolhida a melhor
semente. A rede cumpre o orçamento de épocas escolhido; não se alega convergência
matemática de sua otimização não convexa.

O critério comum foi a acurácia balanceada média por pessoa na validação de
cada base, seguida da média das duas bases com pesos iguais, agregando divisões
internas e sementes. Para a rede, foi escolhida uma configuração e uma época
comuns aos refits de cada condição/divisão externa. Empates até 1e-6 favorecem
o primeiro candidato e depois a época mais cedo. O teste externo não foi usado.

Nos 24 problemas de seleção da regressão, C=0,0001 foi escolhido 17 vezes,
C=0,01 cinco vezes e C=1 duas vezes: regularização mais forte em 22/24 casos.
Na rede, weight_decay=0,01 foi escolhido 16 vezes e 0,001 oito vezes. As épocas
selecionadas variaram de 1 a 30; não houve uma única época universalmente boa.

## Resultados externos

Todos os percentuais abaixo são acurácia balanceada média por participante.
Ela dá peso igual ao acerto das três classes. Para a rede, primeiro calculamos
a média das três sementes dentro de pessoa; depois a média entre as oito
pessoas da base. Todos os participantes foram elegíveis. O majoritário, que
sempre responde a classe mais frequente do treino, tem 33,33% nessa métrica.

### Teste FRA

Com volume completo:

- Logística selecionada: FRA **44,00%**, GER **40,20%**, mistura **47,42%**.
- Rede: FRA **42,40%**, GER **43,05%**, mistura **46,98%**.
- Mistura menos FRA na logística: **+3,42 pontos percentuais (pp)**,
  intervalo descritivo [−0,75; +7,31], seis pessoas melhoram e duas pioram.
- Mistura menos FRA na rede: **+4,58 pp**, intervalo [1,59; 7,84],
  sete pessoas melhoram e uma piora.

Com volume igualado:

- Logística selecionada: FRA **44,35%**, GER **40,22%**, mistura **44,49%**.
- Rede: FRA **43,09%**, GER **43,94%**, mistura **47,12%**.
- Mistura menos FRA na logística: **+0,14 pp**, intervalo [−4,16; +4,40],
  quatro pessoas melhoram e quatro pioram.
- Mistura menos FRA na rede: **+4,03 pp**, intervalo [0,99; 7,11],
  seis pessoas melhoram e duas pioram.

### Teste GER

Com volume completo:

- Logística selecionada: FRA **39,19%**, GER **40,80%**, mistura **45,54%**.
- Rede: FRA **40,46%**, GER **42,66%**, mistura **43,48%**.
- Mistura menos GER na logística: **+4,74 pp**, intervalo [0,98; 8,01],
  sete pessoas melhoram e uma piora.
- Mistura menos GER na rede: **+0,82 pp**, intervalo [−4,80; +6,76],
  quatro pessoas melhoram e quatro pioram.

Com volume igualado:

- Logística selecionada: FRA **39,14%**, GER **40,81%**, mistura **43,14%**.
- Rede: FRA **40,75%**, GER **43,68%**, mistura **43,70%**.
- Mistura menos GER na logística: **+2,33 pp**, intervalo [−1,20; +5,60],
  cinco pessoas melhoram e três pioram.
- Mistura menos GER na rede: **+0,02 pp**, intervalo [−4,99; +4,96],
  quatro pessoas melhoram e quatro pioram.

Os intervalos são descritivos, obtidos com 10.000 reamostragens pareadas de
pessoas após média das sementes. Não são testes de significância. Mesmo quando
um intervalo não inclui zero, os poucos participantes, treinos parcialmente
comuns, estímulos compartilhados, múltiplos contrastes e exposição histórica
limitam a interpretação. Não foram calculados p-valores nem reamostradas janelas.

## O que mudou na generalização

No regime completo, a logística selecionada reduziu o ajuste ao treino enquanto
melhorou o teste em comparação à rodada anterior:

- FRA isolado: treino **74,71%**, teste **44,00%**, contra 99,36%/41,67% antes.
- GER isolado: treino **83,50%**, teste **40,80%**, contra 99,71%/39,97% antes.
- Mistura, parte FRA: treino **64,82%**, teste **47,42%**, contra 87,52%/41,00% antes.
- Mistura, parte GER: treino **68,27%**, teste **45,54%**, contra 87,47%/38,63% antes.

Isso é compatível com benefício do controle de complexidade; não identifica
quais sinais, estímulos ou características individuais explicam a diferença.
Esta extensão muda também a seleção por validação, portanto a melhoria não
deve ser atribuída a um mecanismo isolado sem ressalvas.

A rede ainda apresenta distância grande entre treino e teste. Nos refits
completos, treino/teste foram 93,88%/42,40% no FRA isolado e 91,93%/42,66% no
GER isolado. Na mistura, 82,53%/46,98% na parte FRA e 85,41%/43,48% na parte GER.
Esses valores de treino são diagnósticos: pessoas reaparecem entre divisões,
e a rede pode usar épocas diferentes em cada divisão. Não são validações independentes.

As curvas internas mostram treino próximo de 100% rapidamente, enquanto a
validação por pessoa permanece muito menor. As curvas apresentadas usam os
níveis de regularização selecionados e são scores de seleção, não evidência
externa adicional. Mais épocas ou mais capacidade não produziram melhora
uniforme na generalização nas alternativas testadas.

## Como apresentar ao orientador

O resultado anterior não estava errado: ele descrevia um classificador com
configuração fixa. A nova etapa, motivada após aquele resultado, investigou
uma hipótese de sobreajuste com seleção por participantes separados.

Agora observamos benefício médio da mistura em algumas condições, sobretudo
na rede sobre FRA e na logística com volume completo. O controle igualado
mostra que o ganho da rede no FRA persistiu com o mesmo total de trechos;
no GER, essa mesma rede praticamente empatou mistura e treino isolado.
Portanto, ainda não há benefício conjunto consistente em todas as bases e modelos.

A regressão selecionada ficou acima da rede na mistura completa das duas bases;
a rede ficou acima na mistura igualada. Relatar ambos, sem selecionar somente
o cenário mais favorável, e sem afirmar superioridade universal de uma família.

Os ganhos não demonstram efeito causal de cultura/idioma, nem autorizam
generalizar para outras populações ou filmes. O próximo passo continua sendo
obter a DE chinesa compatível e a documentação de extração, discutir o escopo
com o orientador e definir nova etapa antes de executar qualquer ampliação.

## Integridade e material salvo

432 ajustes aprendidos concluídos: 168 logísticos e 264 da rede, incluindo
seleção e refits. Foram congelados 96 modelos finais e 96 arquivos de previsão
antes da avaliação externa; há 24 comparadores majoritários. A soma dos tempos
de ajuste foi **32 min 09 s**, além de preparação, previsões e conferências.

Testes sintéticos passaram, incluindo isolamento de pessoas, amostragem,
critério de seleção, desempates e repetibilidade. Duas execuções curtas em
dados sintéticos verificaram repetibilidade exata na GPU. Não entram no total
de 432 ajustes com dados recebidos.

A conferência independente verificou todos os índices e padronizadores,
recalculou as 48 seleções, reproduziu os últimos scores de validação de 144
modelos selecionados e todas as 96 previsões externas. Foram recalculados
480 registros de métricas por pessoa/semente, agregações e contrastes com
intervalos. Os 301 arquivos anteriores protegidos e o diff local original
permaneceram idênticos. Não houve commit ou push.

- `experiments/fra_ger_regularization_mlp_v1/`: código, testes, README, protocolo,
  divisões externas/internas, manifesto de entradas e lock do desenho.
- `diagnostics/fra-ger-regularization-mlp-v1/`: ajustes internos/finais, curvas,
  índices, modelos/scalers, escolhas, previsões, logs, fontes congeladas e
  `execution-verification.json`. Pasta ignorada pelo Git; fazer backup.
- `results/fra-ger-regularization-mlp-v1/results.json`: métricas completas,
  cada semente/pessoa/sessão, escolhas e contrastes; cópia idêntica à avaliação.
- CSVs de resumo, métricas por pessoa/semente, médias das sementes, contrastes
  e configurações selecionadas. Intervalos completos e deltas individuais no JSON.
- `comparison`, `participant-differences`, `validation-curves`, em PNG e SVG:
  figuras revisadas visualmente.
- `training-vs-heldout.json` e `execution-summary.json`: diagnóstico e execução.
- `relato-orientador-20261109.html`: relato portátil, com três figuras incorporadas,
  aberto em navegador e imprimível sem conexão.

## Limites

Somente oito pessoas por base; validações internas com três pessoas por base;
testes previamente observados na rodada anterior; janelas dependentes e filmes
compartilhados; duas ou três sessões no GER; receita da DE fornecida ainda
parcialmente desconhecida. Igualar janelas não iguala participantes ou diversidade.
O desvio entre as três sementes da rede não mede a incerteza entre pessoas.
Esta tarefa tem três classes e não deve ser comparada diretamente aos scores
binários anteriores DEAP–SEED. A grade foi encerrada como planejado, sem expansão
depois de abrir os scores externos.
