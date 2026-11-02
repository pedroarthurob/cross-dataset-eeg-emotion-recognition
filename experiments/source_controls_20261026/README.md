# Controles de aprendizado na origem — 26/10/2026

Experimentos novos e limitados, separados da reprodução completa do artigo.
O código padrão, README da raiz, datasets e resultados anteriores não mudam.

## Execução

Na raiz, no WSL, com o ambiente existente:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -u experiments/source_controls_20261026/run.py
.venv/bin/python experiments/source_controls_20261026/test_controls.py
.venv/bin/python experiments/source_controls_20261026/summarize.py
```

O executor recusa um diretório de saída existente. Para uma nova repetição,
defina outro `OUT` explicitamente e registre a mudança. Não é um executor com
retomada: as seleções e histórias concluídas ficam preservadas se interrompido.
A execução desta investigação fica em `diagnostics/source-controls-20261026-v2`.
O primeiro diretório sem `-v2` contém uma tentativa bloqueada antes do treino
pela ausência de pip; a coleta de versões foi trocada para importlib.metadata.

## Protocolo fixado antes do treino

Semente da divisão 20261026: 20 participantes DEAP no treino, seis na validação
e seis no teste. Sementes de inicialização e ordem de treino: 8, 18 e 28,
cruzadas com as mesmas três condições. Esta variação mede inicialização/ordem
condicionada a UMA divisão; não equivale a três divisões independentes.

1. PSD com min–max por janela e objetivo de pré-treino publicado:
   exp(CE1 + CE2) + 0,5 × discrepância das probabilidades.
2. Mesma entrada e redes, objetivo CE1 + CE2.
3. Mesmas redes e objetivo CE, log-PSD com StandardScaler ajustado apenas no
   treino. Essa comparação muda conjuntamente representação e normalização;
   não identifica separadamente o efeito de cada uma.

Mantidos 34.288 parâmetros, dois classificadores, Adam 0,001, weight decay
0,0005, lote 64, ordem embaralhada uma vez por semente. Orçamento de 12 épocas
por execução. A época é selecionada pela maior balanceada média dos seis
participantes de validação DEAP; empate escolhe a primeira. Não há busca de
hiperparâmetros. Cada condição é reportada, sem selecionar uma vencedora no
SEED. Dois comparadores logísticos fixos usam C=1 e balanceamento de classes.

Todos os rótulos DEAP vêm de `recovered-labels-v1`; o limiar 4,5 é preservado.
Janelas sobrepostas nunca atravessam as divisões por participante. Isso não
elimina dependência entre pessoas expostas aos mesmos vídeos. Os participantes
já foram explorados em trabalhos anteriores do projeto: o teste reservado
agora é uma avaliação exploratória, não um novo conjunto externo intocado.

## Transferência e controle de adaptação

Nenhum arquivo SEED é carregado antes de congelar as nove escolhas de época.
O alvo contém apenas negativo/positivo, 102.600 janelas de 15 participantes,
com canais alinhados anatomicamente ao DEAP. Cada checkpoint é avaliado sem
PC-TTA, diretamente e com alinhamento de covariância. Não há retreino em todos
os participantes DEAP: os mesmos modelos treinados em 20 participantes são
usados para preservar a comparação entre condições. Portanto, não comparar
diretamente esses números como ganho sobre os controles completos anteriores.

O alinhamento experimental mapeia o alvo para as coordenadas da origem:
`(Xt - mean(Xt)) @ (Ct + I)^(-1/2) @ (Cs + I)^(1/2) + mean(Xs)`.
Usa covariâncias e médias agregadas, sem rótulos alvo; regularização unitária
fixa. É uma variante reversa inspirada no CORAL, não a implementação literal
original que transforma a origem e treina o classificador nessa representação.
É transdutiva: requer as características do lote completo de participantes
alvo. Não é uma estimativa de funcionamento online em pessoas futuras.
Referência: [Sun, Feng e Saenko, AAAI 2016](https://ojs.aaai.org/index.php/AAAI/article/view/10306).

Nos comparadores logísticos, StandardScaler também é aplicado ao PSD min–max,
somente com estatísticas de treino; a rede PSD usa a entrada min–max original.
Por isso, diferenças entre modelo linear e rede não isolam apenas capacidade.

## Evidências e limitações

Plano, ambiente, pacotes, código com hashes, escolhas de época, histórias,
checkpoints e previsões por janela são preservados. Métricas: acurácia,
balanceada e macro-F1, agregadas e por participante. O consolidado também
inclui votação por probabilidade média dos 58 segmentos de cada trial DEAP,
como unidade secundária diferente da métrica por janela do artigo.

O desvio entre sementes é descritivo com n=3. O bootstrap pareado reamostra
participantes após média das sementes, nunca janelas. É condicionado a esta
divisão e não resolve os vídeos compartilhados ou a dependência dos modelos.
Não usar seus intervalos como prova de significância populacional.

Reprodução do código publicado, reprodução do método descrito e experimentos
novos permanecem categorias distintas. Aqui se testa a aprendizagem na origem
e um comparador de adaptação; não se repetem agrupamento, protótipos e PC-TTA.
