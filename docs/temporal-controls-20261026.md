# DEAP: teste futuro e quantidade de calibração individual

## Estado e conclusão — 26/10/2026

**Rodada concluída e conferida: a associação individual se mantém em trials
posteriores no tempo, mas o ganho continua modesto e variável entre pessoas.**
Foram avaliadas 320 condições reais e 6.080 controles circulares nos 32
participantes, sempre com teste nas apresentações 31–40. Nenhum dado SEED
foi carregado e nenhuma configuração foi escolhida usando rótulos alvo.

Balanceada média por participante, com previsão por trial inteiro:

- **PSD publicada**, calibração com os primeiros 5/10/20/30 trials:
  **56,85% / 56,69% / 56,69% / 59,12%**.
- **Periodograma completo**, mesmos tamanhos:
  **54,40% / 59,91% / 60,75% / 61,04%**.
- Usando apenas os **dez trials recentes** (apresentações 21–30):
  **58,35%** na publicada e **56,68%** no periodograma.

Os controles de rótulos deslocados ficaram em média entre 49,77% e 51,37%
de balanceada por trial. Com 30 trials de calibração, foram **49,80%** na
publicada e **50,06%** no periodograma: diferenças real–controle de +9,32 e
+10,98 p.p. As faixas descritivas 5–95% dos controles foram 47,01–53,16% e
47,43–54,00%, respectivamente. Essas faixas **não são intervalos de confiança**
e não sustentam alegação confirmatória de significância.

## Acurácia e macro-F1

Com 30 trials de calibração, a avaliação por trial teve:

- Publicada: acurácia **64,69%**, balanceada **59,12%**, macro-F1 **55,32%**.
- Completa: acurácia **64,69%**, balanceada **61,04%**, macro-F1 **56,53%**.
- Baseline da classe majoritária na calibração: acurácia **62,19%**,
  balanceada **50,00%**.

Por janela, a balanceada dos mesmos modelos foi **55,95%** e **55,38%**,
respectivamente. A média de probabilidades por trial melhora a métrica nessa
unidade; não equivale a melhorar a acurácia por janela do artigo. As métricas
são médias com peso igual por pessoa, não um escore único de todas as janelas.
[Resultados completos](temporal-controls-20261026-results.md).

## Quantidade e recência

Na PSD publicada, passar de 20 para 30 trials aumentou a balanceada por trial
em +2,44 p.p.: 15 pessoas melhoraram, sete pioraram e dez empataram. No
periodograma, a mesma mudança trouxe apenas +0,28 p.p.: 12 melhoraram,
13 pioraram e sete empataram. Não há evidência de melhora uniforme a cada
aumento do tamanho da calibração.

Com quantidade fixa em dez trials, usar os recentes em vez dos iniciais
produziu **+1,67 p.p.** na publicada e **−3,23 p.p.** no periodograma.
Recência sozinha não resolveu o problema. O bloco recente também contém
estímulos e proporções de classe diferentes; o contraste não isola apenas
deriva temporal. O prefixo maior combina quantidade, variedade e proximidade
do teste, portanto tampouco mede um efeito causal puro de quantidade.

Com 30 trials, o desvio entre pessoas foi de aproximadamente **15,31 p.p.**
na publicada e **14,88 p.p.** na completa. Não confundir esse desvio com erro
padrão ou variação entre sementes. Temos um único bloco final por pessoa.

## Recomendação

O reconhecimento individual não dependeu exclusivamente de misturar trials
aleatórios entre treino e teste: há associação útil também em avaliação
prospectiva dentro desta sessão. Isso não demonstra estabilidade em outro
dia, em outra pessoa ou no SEED. A rodada anterior e esta usam testes e
controles diferentes; seus números não formam uma comparação pareada de
efeito da ordem temporal.

**Não escolher agora uma quantidade “ótima” de calibração nem voltar a ajustar
adaptação no SEED.** Manter as curvas completas e os dois extratores como
resultados diagnósticos. A confirmação mais informativa seria avaliar um
pequeno conjunto de orçamentos fixados previamente em outros blocos futuros,
com separação por participante para escolha e confirmação; idealmente também
em sessões independentes quando disponíveis. Essa etapa não foi executada.
Calibração individual supervisionada continua sendo uma tarefa distinta da
UDA sem rótulos alvo e não reproduz os 67,44% do artigo.

## Ordem temporal correta e protocolo

Os arquivos de atributos estão na ordem de **Experiment_id**, identidade do
vídeo. A ordem real de apresentação é a coluna **Trial** do CSV recuperado.
Foi reconstruída somente em memória, mantendo as 58 janelas de cada trial
juntas. Para todos os participantes, a ordem foi conferida como permutação
completa de 1–40 e os `Start_time` são estritamente crescentes nessa ordem.
Usar simplesmente os últimos dez blocos do arquivo teria testado outra coisa.

O [protocolo executável](../experiments/temporal_controls_20261026/README.md)
foi fixado antes dos ajustes: teste 31–40, treino 1–5/1–10/1–20/1–30 e
controle 21–30. Logística balanceada C=1, min–max por janela e padronização
somente no treino. Sem seleção de épocas ou hiperparâmetros. Rótulos
recuperados de valência >4,5; mesma segmentação e atributos anteriores.

Todas as pessoas tinham ambas as classes no teste final. As pessoas **01 e
20** tinham apenas uma classe nos cinco trials iniciais; a pessoa **12**,
nos dez recentes. Esses casos foram mantidos com previsão constante, não
excluídos nem substituídos por trials escolhidos pelos rótulos. Somando as
duas representações, há seis condições reais constantes e 114 controles
constantes. Assim, foram 314 ajustes logísticos reais e 5.966 nulos, além das
previsões constantes; os totais 320/6.080 referem-se a condições avaliadas.

Os controles deslocam circularmente os labels de calibração e teste,
separadamente, por 19 pares de deslocamentos não nulos sorteados antes dos
ajustes. Preservam contagens e a ordem circular dentro das partições. Cada
label acompanha todas as janelas do trial; nenhum sinal ou janela atravessa
treino/teste. As junções circulares são artificiais e pressupostos de
estacionariedade não foram demonstrados. Configurações de labels podem se
repetir apesar de pares de deslocamento distintos. Por isso a análise dos
controles é descritiva, sem p-valores ou observações declaradas independentes.

## Conferência e arquivos

- `diagnostics/temporal-controls-20261026/`: plano, ambiente, código,
  correspondência apresentação/vídeo, modelos, probabilidades e controles.
- `participant-metrics.csv`: 640 linhas por pessoa, condição, representação
  e unidade, com acurácia, balanceada, macro-F1 e classes da calibração.
- `paired.json`: diferenças pareadas nos mesmos trials de cada pessoa.
- `verification.json`: 320 avaliações reais e 6.080 nulas recalculadas
  integralmente a partir das probabilidades float64, sem reparos de precisão.
- `completed.json` e hashes: 129 arquivos de entrada preservados.
- Quatro testes novos passaram: ordem temporal, separação e aninhamento,
  deslocamentos circulares e tratamento de classe única.

Não foram alterados o README principal, os dados, adaptações de hardware ou
resultados anteriores. A procedência dos sinais não foi reinvestigada.

![Curvas de calibração temporal](../diagnostics/temporal-controls-20261026/calibration-curve.png)
