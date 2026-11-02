# DEAP: confirmação interna em pessoas separadas e blocos futuros

## Conclusão — 26/10/2026

**A associação aproveitável dentro da própria pessoa se manteve nos três
blocos futuros da coorte de confirmação. O benefício de aumentar a calibração
de cinco para dez trials não foi uniforme.** Nenhuma configuração foi escolhida
por esses resultados; nenhum dado SEED foi carregado.

Foram separados 16 participantes de desenvolvimento e 16 de confirmação antes
dos ajustes. Calibração fixa nas apresentações 1–5 ou 1–10; testes nos blocos
11–20, 21–30 e 31–40. Não houve atualização do modelo entre blocos futuros.
O plano, código e resultados de desenvolvimento foram registrados por hash
antes da etapa de confirmação. Como todas essas pessoas já apareceram nas
análises anteriores do projeto, **esta é uma confirmação interna exploratória,
não uma validação externa intocada**.

## Resultados na confirmação

Médias com peso igual por participante, após média dos blocos. Métricas por
trial usam a probabilidade média das 58 janelas. Macro-F1 é expresso em %.

- **PSD publicada, 5 trials:** acurácia **63,54%**, balanceada **59,67%**,
  macro-F1 **52,47%**; balanceada dos controles **50,44%**.
- **PSD publicada, 10 trials:** acurácia **61,04%**, balanceada **59,55%**,
  macro-F1 **51,25%**; controles **49,77%**.
- **Periodograma completo, 5 trials:** acurácia **62,29%**, balanceada
  **58,84%**, macro-F1 **50,79%**; controles **50,39%**.
- **Periodograma completo, 10 trials:** acurácia **63,12%**, balanceada
  **60,71%**, macro-F1 **53,23%**; controles **50,04%**.

Por janela, as balanceadas foram, na mesma ordem, **54,54%, 54,59%, 54,70%
e 55,31%**. Agregar por trial melhora a métrica nessa unidade; não equivale
a reproduzir a métrica por janela do artigo.

O baseline da maioria da calibração teve acurácia de 55,83% com cinco trials
e 57,08% com dez, e balanceada de 50% em ambas as condições. Os resultados
completos estão no [relatório numérico](temporal-confirmation-20261026-results.md).

## Estabilidade entre blocos e quantidade de calibração

Com dez trials de calibração, a balanceada por trial da PSD publicada foi
**64,95% → 55,04% → 58,67%** nos blocos 11–20, 21–30 e 31–40. No periodograma,
foi **63,47% → 55,22% → 63,44%**. Todos esses blocos têm as duas classes em
todas as 16 pessoas da confirmação. Há oscilação temporal, não uma queda
monotônica nem estabilidade de desempenho garantida. Características dos
estímulos e das classes também mudam entre blocos, então não atribuir tudo
à passagem do tempo.

Diferenças pareadas de dez menos cinco trials, na média dos blocos:

- Publicada: **−0,12 p.p.**; oito pessoas melhoraram, sete pioraram e uma empatou.
- Completa: **+1,87 p.p.**; sete melhoraram, seis pioraram e três empataram.

Não há base para afirmar que dez trials sejam universalmente suficientes,
ótimos ou superiores. A confirmação interna preserva um sinal individual
modesto, não uma solução geral para transferência entre pessoas.

## Desenvolvimento separado

As balanceadas médias por trial no desenvolvimento foram **52,58% / 54,59%**
na PSD publicada e **51,97% / 55,30%** no periodograma, para cinco/dez trials.
Os controles ficaram entre 49,63% e 50,80%. Os ganhos de orçamento no
desenvolvimento (+2,01 e +3,33 p.p.) foram maiores que na confirmação.

A diferença entre coortes ilustra variação entre pessoas; não selecionamos
a coorte mais favorável nem reportamos apenas a confirmação. Em dois blocos
de desenvolvimento houve uma pessoa com classe única, ficando 15 pessoas
elegíveis para BA em cada um; o último bloco teve 16. Para a média geral,
primeiro calculamos a média dos blocos elegíveis de cada pessoa e depois
damos o mesmo peso às 16 pessoas. Esse resultado não precisa coincidir com
a média simples dos três agregados por bloco. Acurácia e macro-F1 continuam
disponíveis para todos os blocos.

## Protocolo e controles

O [protocolo executável](../experiments/temporal_confirmation_20261026/README.md)
preserva logística balanceada C=1, min–max por janela e StandardScaler
ajustado somente na calibração. Rótulos recuperados de valência >4,5.
A ordem temporal vem de `Trial`, mapeada aos atributos por `Experiment_id`,
com horários crescentes conferidos. Calibração de uma classe usa previsão
constante sem excluir a pessoa.

Participantes de desenvolvimento: 03, 04, 05, 06, 11, 12, 13, 17, 20, 21,
25, 26, 28, 30, 31, 32. Confirmação: 01, 02, 07, 08, 09, 10, 14, 15, 16,
18, 19, 22, 23, 24, 27, 29. A divisão é reproduzível pela semente 20261027.
Os modelos continuam individuais: cada pessoa de confirmação fornece seus
cinco/dez trials iniciais rotulados para calibração. Separar coortes para
avaliar o protocolo **não significa reconhecimento sem calibração em pessoas
novas**, e não transforma este cenário em UDA.

Não houve busca no desenvolvimento: ambos os orçamentos e representações já
estavam fixados. `confirmation-lock.json` registra a conclusão dessa etapa
antes dos arrays EEG/labels da confirmação serem carregados. O CSV geral de
metadados foi lido inicialmente para mapear apresentação, sem usar suas
avaliações emocionais para ajuste ou seleção.

Os controles usam 19 pares de deslocamentos circulares não nulos dos labels
de calibração e de cada bloco de teste, preservando as janelas de cada trial.
Modelos com o mesmo deslocamento de treino são reutilizados exatamente entre
blocos e pares: não recebem labels futuros nem estatísticas de normalização
dos testes. Os deslocamentos não são observações independentes e podem
produzir configurações de labels iguais. Circularidade introduz uma junção
artificial; estacionariedade não foi demonstrada. As faixas 5–95% são
descritivas, não intervalos de confiança ou testes confirmatórios.

## Recomendação

**Consolidar a conclusão de que há aprendizagem individual modesta com
calibração inicial, enquanto a generalização sem calibração e entre datasets
permanece não resolvida.** Não promover um orçamento ou extrator a padrão
com base na pequena diferença entre condições. Não ajustar a adaptação no
SEED a partir desses resultados.

Para fortalecer a evidência além destas repetições internas, a prioridade é
uma avaliação independente por sessão ou coorte, com protocolo congelado
antes de observar seus resultados. Repetir buscas no mesmo DEAP não elimina
a exposição histórica. Nenhuma avaliação independente externa foi realizada
nesta rodada e os 67,44% do artigo continuam sem reprodução demonstrada.

## Evidências e preservação

- `diagnostics/temporal-confirmation-20261026/`: plano, coortes, código,
  versões, modelos, ordem temporal, probabilidades e controles em float64.
- 128 modelos reais e 832 modelos de treino deslocado, incluindo quatro
  modelos reais constantes e 16 controles constantes. São 124 ajustes
  logísticos reais e 816 deslocados; reutilização não cria replicações.
- `verification.json`: 384 avaliações reais por bloco e 7.296 nulas
  recalculadas a partir das previsões; hashes do plano, código, resultados
  de desenvolvimento e 129 arquivos de entrada conferidos.
- `participant-metrics.csv`: 768 linhas com métricas por pessoa, coorte,
  orçamento, representação, bloco e unidade. `person-mean-blocks.json`
  preserva a agregação por pessoa e os blocos elegíveis.
- `paired-budget.json`: diferenças pareadas de orçamento. `orders.json`
  registra as contagens de classes por pessoa/bloco.
- Três testes novos passaram: coortes disjuntas, calibração anterior a todos
  os testes e deslocamentos reprodutíveis válidos.

Dados, README principal, adaptações de hardware e resultados anteriores
permaneceram intactos. Nenhum dado ou rótulo SEED foi usado.

![Confirmação nos blocos futuros](../diagnostics/temporal-confirmation-20261026/confirmation-blocks.png)
