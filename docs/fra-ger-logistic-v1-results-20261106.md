# FRA, GER e mistura: resultados da rodada exploratória

Execução: 06/11/2026. Relato para a reunião com o orientador de 09/11/2026.

## Resultado principal

**Nesta rodada, juntar FRA e GER não melhorou a acurácia balanceada média em
relação ao treinamento somente na base da pessoa avaliada.** A diferença foi
pequena e negativa nas duas bases, tanto com todo o treino disponível quanto
com o mesmo total de trechos. Os efeitos individuais variaram em ambas as direções.

Foram concluídos 24 ajustes de regressão logística, todos convergidos, e 24
comparadores majoritários. O treinamento levou aproximadamente dez minutos,
somando 596,64 segundos dos ajustes. Não houve busca de parâmetros, mudança
de divisão ou tentativa adicional após olhar os resultados.

Isso não prova que toda mistura de FRA/GER seja inútil ou que os conjuntos sejam
incompatíveis. É um resultado de um modelo linear com configuração fixa,
características fornecidas e uma partição em quatro grupos por pessoa.

## O que foi feito e por quê

O TCC já havia concluído a tentativa de reprodução e a comparação supervisionada
DEAP–SEED, sem benefício consistente da mistura naquele teste. Esses resultados
e seus arquivos foram preservados. A nova rodada investiga a mesma pergunta
sobre composição do treino em bases com desenho de aquisição mais próximo.

Foram usadas as características de **entropia diferencial (DE)** já fornecidas
com SEED-FRA e SEED-GER: trechos de 1 segundo, 62 canais e cinco bandas de
frequência, totalizando 310 valores de entrada. Há três classes: negativa,
neutra e positiva. As versões de 4 segundos ficaram fora da seleção.

As 24 sessões francesas e 20 alemãs representam oito pessoas em cada base,
com 80.880 e 70.200 trechos respectivamente. Não há novos sinais extraídos.
As divisões train/test recebidas, que separavam filmes dentro da mesma sessão,
foram reunidas dentro da pessoa para permitir uma avaliação própria por participante.

Cada uma das quatro divisões reserva duas pessoas francesas e duas alemãs.
Todas as sessões de uma pessoa ficam juntas. Cada pessoa foi teste uma única
vez em cada condição. IDs reservados, numerados de 1 a 4 apenas para apresentação:

- Divisão 1: FRA 4/5; GER 1/5.
- Divisão 2: FRA 2/6; GER 6/7.
- Divisão 3: FRA 3/8; GER 2/3.
- Divisão 4: FRA 1/7; GER 4/8.

Em cada divisão, o treino isolado usa seis pessoas da sua base; a mistura usa
seis de cada. Assim, inclusive os resultados de transferência entre bases usam
esses pools fixados, não todas as oito pessoas da base de origem.

Foram comparados treino somente em FRA, somente em GER e FRA+GER, em dois regimes:

- **Completo:** todos os trechos das pessoas de treino da composição.
- **Igualado:** o mesmo total de trechos nas três composições; metade FRA e
  metade GER na mistura. O total foi 52.650, 56.160, 49.140 e 52.650 nos quatro
  folds, respectivamente. A seleção não usou os rótulos e não alterou o teste.

A padronização das características e os pesos das classes foram calculados
somente no treino efetivo de cada ajuste. Usamos regressão logística com C=1,
regularização L2, solver lbfgs e no máximo 2.000 iterações. Os ajustes concluíram
em 515–1.243 iterações. Não houve escolha de hiperparâmetro ou época; a configuração
foi definida antes do treino. O desenho está em
`experiments/fra_ger_logistic_v1/README.md`, com protocolo, divisões e hashes próprios.

## Como ler os números

A **acurácia balanceada** calcula o acerto de cada classe e dá o mesmo peso às
três. Primeiro ela foi calculada dentro de cada pessoa; depois tomamos a média
das oito pessoas da base. Todas as 16 pessoas tinham as três classes e foram
elegíveis. Um modelo que sempre responde a classe mais frequente do treino tem
33,33% nessa métrica. Este problema tem três classes e **não deve ser comparado
diretamente aos percentuais do problema binário anterior**, cuja referência era 50%.

### Teste nas pessoas francesas

Com volume completo:

- Treino somente FRA: **41,67%**.
- Treino somente GER: **37,82%**.
- Mistura FRA+GER: **41,00%**.
- Mistura menos FRA: **−0,68 ponto percentual**; intervalo descritivo
  [−4,95; +3,83]. Três pessoas melhoram e cinco pioram.

Com volume igualado:

- Treino somente FRA: **41,85%**.
- Treino somente GER: **37,88%**.
- Mistura FRA+GER: **41,07%**.
- Mistura menos FRA: **−0,78 ponto percentual**; intervalo descritivo
  [−5,00; +3,68]. Três pessoas melhoram e cinco pioram.

### Teste nas pessoas alemãs

Com volume completo:

- Treino somente FRA: **37,13%**.
- Treino somente GER: **39,97%**.
- Mistura FRA+GER: **38,63%**.
- Mistura menos GER: **−1,34 ponto percentual**; intervalo descritivo
  [−6,08; +3,20]. Quatro pessoas melhoram e quatro pioram.

Com volume igualado:

- Treino somente FRA: **37,11%**.
- Treino somente GER: **40,03%**.
- Mistura FRA+GER: **38,80%**.
- Mistura menos GER: **−1,23 ponto percentual**; intervalo descritivo
  [−6,15; +3,47]. Cinco pessoas melhoram e três pioram; as perdas maiores
  de algumas pessoas tornam negativa a média.

As diferenças foram calculadas antes do arredondamento. Todos os intervalos
incluem ganho e perda. São intervalos descritivos de 10.000 reamostragens
pareadas de pessoas, sem p-valores ou afirmação de superioridade estatística.
Os treinos compartilham participantes entre divisões e os filmes também são
compartilhados; esses intervalos não incorporam toda a incerteza do treinamento.

## O que os resultados acrescentam

A mistura ficou entre os dois treinos isolados em ambas as bases e regimes.
Ela superou o treino somente na base estrangeira, mas isso não foi suficiente
para superar o treino somente na própria base. O controle de volume não revelou
um benefício médio que estivesse escondido pelo número de exemplos.

Todas as médias de acurácia balanceada dos modelos aprendidos ficaram acima
do comparador majoritário de 33,33%, mas foram modestas: aproximadamente
37–42%. Isso é uma descrição dos valores observados, não um teste de generalização
populacional ou demonstração de desempenho prático suficiente.

Outras métricas mudam a leitura de alguns detalhes: no FRA, por exemplo,
o macro-F1 médio aumenta de 0,3236 no treino FRA completo para 0,3594 na mistura,
enquanto a métrica principal diminui. Não substituir a métrica predefinida pela
que ficou mais favorável. A acurácia comum do comparador majoritário é 42,34%
no FRA e 40,60% no GER, pois as classes têm tamanhos diferentes; acurácia comum
e balanceada respondem a critérios diferentes.

No FRA, as pessoas 6/7/8 melhoraram com a mistura em ambos os regimes, enquanto
as outras cinco pioraram. No GER, houve maior heterogeneidade; a pessoa 4 teve
perda próxima de 12 pontos percentuais, e a pessoa 6 teve ganho próximo de oito.
Esses padrões não justificam retirar pessoas, trocar a partição ou selecionar
uma configuração depois do teste.

## Limitações e próximo passo

- Somente oito pessoas por base, quatro modelos de teste parcialmente dependentes
  por condição e estímulos compartilhados. Avaliamos pessoas novas com esses
  filmes, não filmes inéditos ou uma população externa.
- A receita completa da DE fornecida não foi recuperada. As planilhas e formatos
  são compatíveis com a organização usada, mas não comprovam extração idêntica.
- GER tem participantes com duas ou três sessões. A média final dá peso igual
  às pessoas; as janelas de uma pessoa dão peso maior às suas sessões mais longas.
- Igualar trechos não iguala participantes, estímulos ou diversidade. A mistura
  usa mais pessoas que os singles, mesmo no regime de volume igualado.
- Regressores lineares com uma configuração fixa não representam todos os modelos
  possíveis. Esta rodada não selecionou a melhor representação ou arquitetura.
- Nacionalidade e idioma dos filmes não permitem interpretar o contraste como
  efeito causal de cultura ou língua.

O próximo passo recomendado continua sendo obter a DE chinesa de 1 segundo
da parte multimodal do SEED e sua documentação, auditar a compatibilidade e
definir uma rodada de três bases antes de treinar. Não mudar ou ampliar esta
rodada em reação ao resultado; qualquer nova família ou hipótese deve ser
identificada como outra etapa.

## Integridade, artefatos e material da reunião

Verificação independente concluída: todos os índices de treino foram conferidos,
não houve sobreposição de pessoas com teste, os parâmetros de padronização
conferem com o treino efetivo e as previsões foram reproduzidas com os modelos
salvos. Foram recalculados independentemente 192 registros de métricas por pessoa,
os resumos e os contrastes com seus intervalos. Os 148 arquivos anteriores
protegidos e o diff local original permaneceram idênticos.

- `experiments/fra_ger_logistic_v1/`: código, testes, README, protocolo, splits,
  manifesto de entradas e lock do desenho.
- `diagnostics/fra-ger-logistic-v1/`: modelos e scalers, índices de treino,
  proveniência de linhas, previsões, logs, locks, cópia do código congelado e
  `execution-verification.json`. **Ignorado pelo Git; fazer backup.**
- `results/fra-ger-logistic-v1/results.json`: métricas completas por pessoa,
  sessão, agregados e contrastes; cópia idêntica à avaliação em diagnostics.
- `metric-summary.csv`, `participant-metrics.csv`, `contrasts.csv`: resumos
  tabulares. Os intervalos e as diferenças individuais completos estão no JSON.
- `comparison.png/.svg`, `participant-differences.png/.svg`: figuras revisadas.
- `results/fra-ger-logistic-v1/relato-orientador-20261109.html`: relato portátil,
  com figuras incorporadas, aberto em navegador e imprimível sem conexão.

Sem alteração dos experimentos anteriores, commit, push ou dados originais.
