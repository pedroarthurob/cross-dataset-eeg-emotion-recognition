# Comparação espectral DEAP, 26/10/2026

Rodada exclusivamente na origem, com protocolo registrado antes da extração
e dos treinos em `diagnostics/spectral-controls-20261026/plan.json`.

## Execução

```bash
.venv/bin/python experiments/spectral_controls_20261026/test_spectral.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -u experiments/spectral_controls_20261026/run.py
.venv/bin/python experiments/spectral_controls_20261026/summarize.py
```

`run.py` recusa saída existente. A extração fica em um novo subdiretório
`features/` dentro da execução. Os arquivos originais, rótulos recuperados,
README principal e algoritmos padrão permanecem intactos. O script depende
dos checkpoints da rodada anterior e verifica hashes e previsões antes de
considerar a comparação completa. Para repetir, usar outro OUT explícito.

## Extrações comparadas

Ambas usam exatamente as mesmas 74.240 janelas DEAP, 32 canais, 256 amostras,
128 Hz, 58 janelas por trial. Rótulos: `recovered-labels-v1`, valência >4,5.
Não se muda a segmentação nem se refiltram sinais. Os `Data_Orig` do DEAP
contêm os mesmos segmentos que alimentaram o cálculo da PSD publicada.

- **Publicada:** atributos existentes, calculados com Hann de 256 pontos
  `0.5-0.5*cos(2*pi*n/257)`, FFT n=128, média dos módulos quadráticos nos
  índices históricos. A FFT descarta a segunda metade do segmento janelado.
- **Convencional:** `scipy.signal.periodogram`, fs=128, nfft=256, Hann
  periódica, remoção da média, espectro unilateral com escala de densidade.
  Média da densidade por banda: [1,4), [4,8), [8,14), [14,31), [31,50] Hz.
  A resolução é 0,5 Hz. São 160 características, na mesma ordem canal/banda.
  A unidade é unidade-do-sinal²/Hz, não potência integrada por banda.

A opção de média da densidade mantém uma interpretação de média por banda,
mais próxima do atributo original que potência total em bandas de larguras
diferentes. A extração é fixa: não houve busca de bandas, Hann, detrending ou
normalização usando scores. A comparação altera um conjunto de definições
espectrais; não isola causalmente apenas o nfft. Se houver efeito, uma ablação
posterior seria necessária para separar essas escolhas.

Referência de API: [documentação oficial do periodogram SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html).
A versão instalada, sem atualização de pacotes, está em `environment.json`.

## Treinamento e avaliação

Comparação neural: uma divisão fixa com 20/6/6 participantes para
treino/validação/teste, mesma da rodada anterior (semente 20261026).
Três sementes 8/18/28, 12 épocas, 34.288 parâmetros, dois classificadores,
Adam 0,001, weight decay 0,0005, lote 64, objetivo original
exp(CE1+CE2)+0,5 discrepância. Min–max por janela nas duas representações.
Ordem de treino pareada por semente. A época maximiza a balanceada média dos
participantes de validação; empate escolhe a primeira. Todos os três treinos
terminam e suas escolhas são congeladas antes da avaliação de teste.

Os três modelos PSD publicados são reutilizados da rodada anterior, após
conferência de código, entradas, configuração e igualdade exata das previsões.
Não são contados como novos treinamentos nem como replicações independentes.

Comparação linear: regressão logística balanceada C=1, max_iter=2000, em
três divisões fixadas (20261026/27/28), cruzadas com duas representações e
duas normalizações: min–max por janela ou log com piso 1e-12. Em ambos os
casos StandardScaler é ajustado apenas nos participantes de treino. São
12 ajustes fixos, sem seleção de C ou normalização pelos testes. Pessoas
podem aparecer em mais de uma divisão: não são três replicações independentes.

Nenhum dado SEED é carregado. O código importa funções auxiliares de uma
rodada anterior que também avaliou SEED, mas não chama o executor daquela
rodada nem seu carregamento alvo. Nenhuma nova avaliação alvo é feita.

## Verificações e limites

Quatro testes: resposta de senoide conhecida, uso da segunda metade do sinal,
invariância a DC/escala de potência, separação completa dos participantes.
Auditoria numérica da fórmula publicada em 160 janelas fixas (cinco por
pessoa). Hashes de 128 arquivos de entrada antes e depois da execução.
Seleção de época, métricas e finitude dos checkpoints são reconferidos.

Relatórios incluem acurácia, balanceada e macro-F1 agregadas e por pessoa;
previsões por janela e métricas secundárias por trial são preservadas.
Janelas sobrepostas não são tratadas como observações independentes.
Participantes compartilham vídeos e já foram analisados no projeto: o teste
é exploratório, não uma coorte externa intocada. Esta rodada não é reprodução
do pipeline completo do artigo nem autenticação dos sinais.
