# PSD publicada versus periodograma completo — 26/10/2026

## Resultado e recomendação

**A extração convencional com janela completa não melhorou a generalização
entre participantes DEAP nesta rodada.** Foram concluídos três novos treinos
neurais e 12 ajustes lineares; três checkpoints publicados da rodada anterior
foram reutilizados como controle, com igualdade exata das previsões conferida.
Não houve carregamento ou avaliação do SEED.

Na rede, a balanceada média por participante no teste caiu de **52,79% ± 0,47
p.p. para 51,53% ± 0,48 p.p.** A diferença pareada foi negativa nas três
sementes: −1,05, −1,15 e −1,58 p.p., média −1,26 p.p. A acurácia agregada
caiu de 55,59% para 49,00%; balanceada agregada, de 54,86% para 52,49%;
macro-F1, de 53,25% para 48,60%. Os desvios são entre três sementes na mesma
divisão, não intervalos populacionais de confiança.

Nos modelos lineares com min–max, a balanceada média por participante,
calculada nas três divisões, mudou de **50,60% para 50,37%**. Com log e
padronização de treino, de **48,28% para 48,24%**. As diferenças nas divisões
foram +0,27/−0,11/−0,86 p.p. no min–max e +0,09/+0,27/−0,47 p.p. no log.
Não há melhora consistente. Essas divisões compartilham participantes;
não devem ser interpretadas como três amostras independentes.

**Recomendação:** manter a PSD publicada como referência de reprodução e
conservar a extração convencional como controle separado, sem promovê-la a
solução de desempenho. O truncamento espectral é uma diferença real de
implementação, mas esta comparação não sustenta que corrigi-lo, junto com
as outras definições convencionais, resolva a generalização.

Antes de voltar à adaptação, o diagnóstico mais informativo é separar
aprendizagem dentro de pessoa de transferência entre pessoas: reservar trials
inteiros dentro de cada participante e incluir permutação de rótulos por
trial. Isso pode distinguir informação emocional individual de diferenças
entre participantes. Esse próximo diagnóstico não foi executado nesta rodada.
Não se justifica testar o SEED agora apenas para buscar um resultado favorável.

## Protocolo e interpretação

O [protocolo executável](../experiments/spectral_controls_20261026/README.md)
foi registrado antes de extrair as novas características. A comparação usa as
mesmas 74.240 janelas, rótulos recuperados, canais e ordem de características.
Nenhum sinal foi refiltrado ou resegmentado, nenhum arquivo original foi
substituído. Os novos atributos ficam em `diagnostics/spectral-controls-20261026/features/`.

Publicada: Hann de 256 pontos, FFT de 128 pontos e índices de banda históricos.
Convencional: periodograma unilateral com 256 pontos, Hann periódica, remoção
da média e escala de densidade; média por banda [1,4), [4,8), [8,14), [14,31),
[31,50] Hz. A resolução passa a 0,5 Hz. A interpretação é densidade média
por banda, não potência integrada. A implementação usa SciPy 1.13.1.
Referência: [documentação oficial do periodogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html).

A intervenção muda conjuntamente tamanho da FFT, convenção Hann, detrending,
escala e bins de bandas. Portanto, não é ablação isolada do tamanho da FFT.
Também não é reprodução do método completo do artigo: somente treinamento
supervisionado da origem, sem agrupamento, adaptação ou PC-TTA.

Para as redes, mantidos arquitetura, 34.288 parâmetros, dois classificadores,
objetivo original, lote 64, Adam 0,001, weight decay 0,0005, 12 épocas,
min–max por janela e ordem de treino pareada por semente. Divisão: 20 pessoas
de treino, seis de validação e seis de teste; sementes 8, 18 e 28.
A seleção de época usa somente a balanceada média por pessoa na validação.
Todas as variantes são reportadas, sem seleção pelo teste ou pelo alvo.

Na PSD convencional, a época escolhida foi 12 nas três sementes, no limite
do orçamento. A publicada havia escolhido 6, 2 e 5. A balanceada média por
pessoa nos participantes de treino aumentou de 53,81% para 57,37%; a melhor
validação aumentou em 0,58/0,44/0,82 p.p. Porém, o teste piorou nas três
sementes. Isso limita a alegação de melhoria a ajuste/validação desta divisão;
não demonstra vantagem em participantes reservados. A rodada não estima o
melhor desempenho possível com outros orçamentos, arquiteturas ou protocolos.

As divisões lineares foram fixadas pelas sementes 20261026/27/28. Cada uma usa
20/6/6 pessoas, C=1 e balanceamento de classes. Os dois tratamentos de entrada
(min–max ou log) são comparadores fixos, seguidos de padronização ajustada
somente no treino; não houve busca pelo melhor C ou normalização.

## Evidências e conferências

- [Resultados numéricos completos](spectral-controls-20261026-results.md):
  acurácia, balanceada, macro-F1 e diferenças pareadas.
- `diagnostics/spectral-controls-20261026/participant-metrics.csv`: 576 linhas
  de métricas por pessoa, modelo, divisão, semente e etapa.
- `results.json` e previsões NPZ: matrizes de confusão e previsões por janela.
  `trial-results.json`: avaliação secundária por trial, usando média das
  probabilidades das 58 janelas. Essa unidade não é a janela do artigo.
- `extraction-audit.json`: 160 janelas, cinco por participante, com igualdade
  exata entre PSD publicada e recálculo da fórmula histórica.
- `input-hashes.json` e `completed.json`: 128 arquivos de entrada com hashes
  iguais antes e depois da execução. Os resultados anteriores foram preservados.
- `reuse-verification.json`: hashes e caminhos dos três checkpoints reutilizados;
  suas previsões de treino/teste coincidem exatamente com a rodada anterior.
- `verification.json`: 54 avaliações recalculadas a partir das previsões,
  seis escolhas de época conferidas, seis checkpoints finitos e hashes de código.
- Quatro testes novos e 46 testes existentes passaram. O ambiente e o código
  da execução ficam preservados no diretório de evidências.

![Diferenças pareadas no teste DEAP](../diagnostics/spectral-controls-20261026/paired-comparison.png)

## Limitações

Uma divisão neural e três sementes não demonstram robustez entre divisões.
As divisões lineares se sobrepõem. Os participantes já foram examinados em
análises anteriores do projeto: esta é uma avaliação exploratória. As janelas
são sobrepostas e as pessoas compartilham vídeos; não foram tratadas como
observações independentes para inferência estatística. A extração convencional
continua cientificamente interpretável, mas esse fato não garante maior
acurácia. Não foi refeita a investigação de recuperação de labels nem afirmada
autenticação integral dos sinais.
