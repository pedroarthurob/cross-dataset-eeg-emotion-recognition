# Comparação principal de modelos do TCC — protocolo v1

**Estado: desenho fixado; treinamentos ainda não iniciados.**
Este documento define a próxima etapa e encerra a expansão dos diagnósticos.
[Síntese do que já sabemos](diagnostics-closure-20261026.md).
Configuração legível por máquina: `experiments/main_comparison_v1/protocol.json`.
As divisões e os hashes ficam no mesmo diretório. O executor de treinamento
ainda será implementado; o verificador disponível não treina modelos.

## 1. Pergunta e escopo

Comparar classe majoritária, regressão logística, SVM linear, Random Forest
e MLP no reconhecimento binário negativo/positivo, em **DEAP → SEED** e
**SEED → DEAP**, treinando apenas com labels da origem.

O experimento principal é transferência direta, sem adaptação, calibração
rotulada no alvo, PC-TTA ou mistura supervisionada de datasets. Isso permite
comparar famílias de classificadores com entradas e regras comuns. Não é
uma nova reprodução do pipeline UDA do artigo. Os resultados históricos de
UDA serão apresentados como contexto em seção separada, sem misturá-los ao
ranking controlado como se tivessem o mesmo protocolo.

As duas direções serão reportadas separadamente, sem uma média que esconda
suas diferenças. Todos os modelos serão reportados, inclusive se próximos
do baseline. Desempenho baixo é um resultado possível, não um gatilho para
retomar a investigação do artigo.

## 2. Dados e representação fixa

- DEAP: 32 participantes, 74.240 janelas, labels de
  `data/DEAP/recovered-labels-v1/`; negativo ≤4,5, positivo >4,5 em valência.
- SEED: 15 participantes, 102.600 janelas negativas/positivas. Labels
  pré-processados 0/2 são mapeados para 0/1; neutro 1 é excluído. As três
  sessões de uma pessoa permanecem no mesmo grupo de validação.
- Atributos: **PSD publicada já existente**, 160 dimensões, 32 canais ×
  cinco bandas. DEAP mantém sua ordem; SEED é reorganizado para a mesma
  ordem anatômica em ambas as direções com `domain_alignment.align_features`.
- Transformação comum a todos os modelos: min–max por janela em [−1,1],
  seguido de StandardScaler ajustado exclusivamente nos participantes do
  treino do fold ou, no refit final, em toda a origem.

A PSD existente foi escolhida por estar completa e auditada nos dois datasets
e permitir concentrar o experimento na diferença entre classificadores.
Não é escolhida por suposta superioridade demonstrada ou por maior score alvo.
Seu truncamento de FFT e demais limitações permanecem documentados. Não se
fará uma segunda extração ou uma busca de representações nesta etapa.

Usar todas as janelas previstas; nenhum subconjunto selecionado por desempenho,
reescrita de sinais ou aumento de dados. Transformação por janela não aprende
estatísticas globais do alvo; o scaler da origem é aplicado sem reajuste.
Entradas não finitas, spans nulos ou contagens incompatíveis interrompem a
execução; não haverá imputação ou remoção silenciosa de exemplos.

## 3. Validação exclusivamente na origem

Para cada dataset, três folds por participante fixados pela semente **20261028**.
Uma permutação dos IDs é dividida em três partes; cada parte é validação uma
vez, com as outras duas como treino. DEAP: 11/11/10 pessoas de validação;
SEED: 5/5/5. IDs explícitos em `splits.json`.

Nenhum trial, janela ou sessão da mesma pessoa atravessa treino/validação.
Scalers, pesos de classe e modelos são ajustados novamente dentro de cada
fold. Não separar janelas aleatoriamente. Vídeos compartilhados entre pessoas
continuam sendo uma dependência do dataset, não eliminada pelo agrupamento.

Critério de seleção: balanceada por janela calculada em cada participante
de validação; depois média sobre **todos os participantes out-of-fold**, com
peso igual por pessoa, e média das sementes de seleção quando houver. Não
usar média simples dos três folds DEAP, cujos tamanhos diferem.

Para RF/MLP, sementes de seleção **8 e 18**. Modelos determinísticos usam uma
execução por fold/candidato. Tolerância de empate: 1e-6; vence o primeiro
candidato na ordem registrada; para o mesmo candidato MLP, a época mais cedo.
Não há validação cruzada aninhada. Portanto, os scores da origem serão
identificados como **scores de seleção**, não estimativas internas imparciais
de desempenho em dados nunca usados para escolha.

## 4. Modelos e busca limitada

**Classe majoritária.** Prevê a classe mais frequente no treino, com empate
para negativo. Não usa a proporção das classes alvo. É baseline, não modelo
competitivo ajustado por validação.

**Regressão logística.** scikit-learn, solver lbfgs, L2, intercepto,
`class_weight=balanced`, `tol=1e-4`, `max_iter=2000`. C na ordem
**0,01; 0,1; 1,0**. Três candidatos.

**SVM linear.** LinearSVC, L2, squared hinge, `dual=auto`, intercepto,
`class_weight=balanced`, `tol=1e-4`, `max_iter=20000`. C na mesma ordem
**0,01; 0,1; 1,0**. Sem calibração de probabilidades. O kernel é linear;
não chamar esse modelo de SVM RBF. Foi escolhido para limitar custo sobre
todas as janelas sem uma amostragem extra ou busca de gamma.

**Random Forest.** 300 árvores, Gini, `max_features=sqrt`, bootstrap,
`min_samples_leaf=5`, `class_weight=balanced`, quatro threads. Profundidade
máxima **12 ou ilimitada**, nessa ordem. Dois candidatos. Cobre relações
não lineares por árvores sem expandir muitas combinações.

**MLP novo, treinado só na origem.** 160 → 128 → 64 → 2 logits; ReLU e dropout
0,2 após cada camada oculta; sem BatchNorm. Adam, weight decay 0,0005, lote
256, CE ponderada por classe. Learning rates **0,001 e 0,0003**, nessa ordem.
Não é a rede original de dois classificadores e 34.288 parâmetros do artigo.

MLP: até **30 épocas** por candidato/fold/semente, embaralhamento de todas
as janelas de treino a cada época, sem descartar o lote final, sem scheduler
ou clipping. Pesos iniciais padrão de `torch.nn.Linear`, semente reiniciada
antes de construir cada modelo. Registrar as métricas de validação de todas
as épocas; escolher **um candidato e uma época comum** pela média out-of-fold
e sementes. Não escolher épocas separadas por participante nem por resultado
alvo. No refit final, treinar toda a origem exatamente pelo número escolhido.

Pesos de classe dos quatro modelos aprendidos: `n / (2*n_classe)`, sempre
calculados só no treino atual. A regra não iguala os objetivos matemáticos
das famílias, mas torna explícito o tratamento do desbalanceamento.
Todas as outras opções deverão ser as fixadas no JSON ou os padrões da
versão instalada, exportados integralmente pelo executor antes dos ajustes.

## 5. Refit, sementes e bloqueio antes do alvo

Para cada direção, selecionar uma configuração por família usando somente
a origem e refazer o ajuste com **todos os participantes da origem**.
Regressão logística e SVM linear: uma execução final cada. RF e MLP: cinco
sementes finais **8, 18, 28, 38 e 48**, com a mesma configuração/época escolhida.
Não descartar sementes ruins ou escolher a melhor. O baseline é calculado
da maioria de toda a origem.

Antes de qualquer **nova pontuação alvo**, concluir as escolhas e os refits
das **duas direções**. Registrar um bloqueio contendo hashes dos dados,
splits, configurações, scalers, épocas, sementes, código e modelos. Em seguida,
gerar e salvar todas as previsões alvo; só depois executar o módulo de métricas.
O filtro fixo negativo/positivo pode ler a identidade de classe para formar
o conjunto previsto, mas os valores alvo não entram na escolha dos modelos.

DEAP e SEED trocam de papel nas duas direções. Isso permite usar labels DEAP
quando DEAP é origem e labels SEED quando SEED é origem; não permite usar a
pontuação da direção contrária para alterar um modelo após abrir resultados.
Os dados já foram extensamente analisados: esse bloqueio evita nova adaptação
ao teste nesta etapa, mas não torna o alvo historicamente intocado.

Decisão binária fixa: margem >0 no SVM; argmax negativo/positivo nos demais,
com empate para negativo. Não calibrar limiares por participante alvo.
Salvar logits/probabilidades ou margens float64 com IDs e ordem das amostras.
Margens SVM não serão apresentadas como probabilidades.

## 6. Métricas e interpretação

**Métrica principal:** média da acurácia balanceada por janela entre
participantes alvo, com peso igual por pessoa.

Reportar também acurácia, balanceada e macro-F1 agregadas por janela e por
pessoa, matrizes de confusão, recall das duas classes, proporção de positivos
previstos, tempo de ajuste/inferência e memória quando mensurável. Macro-F1
usa explicitamente labels [0,1]. Se algum subconjunto avaliado tiver classe
única, BA é ausente, com elegibilidade explícita; não escolher participantes
de teste para forçar balanceamento.

Para RF/MLP, reportar todas as cinco sementes e média ± desvio-padrão amostral.
Para os determinísticos, reportar um resultado; desvio entre sementes é
“não aplicável”, sem fabricar cinco execuções idênticas. Não classificar
modelos por uma única semente favorável.

Contrastes fixados: cada modelo aprendido versus maioria; SVM/RF/MLP versus
logística, separadamente por direção. Calcular diferenças pareadas por
participante. Para um intervalo descritivo de bootstrap, primeiro tirar a
média das métricas das sementes dentro de pessoa, depois reamostrar IDs
pareados de pessoas 10.000 vezes, semente 20261028, percentis 2,5/97,5.
Nunca reamostrar janelas como se fossem observações independentes. Os
intervalos são condicionados aos datasets/modelos e não resolvem estímulos
compartilhados; não serão tratados como prova de significância populacional.
Não há p-valores previstos.

Resultados por trial e calibração individual permanecem nos diagnósticos
encerrados, fora do ranking principal. Não juntar seus ~60% por trial aos
resultados por janela e sem calibração como se medissem a mesma tarefa.

## 7. Orçamento, ambiente e falhas

Por direção: nove ajustes de logística, nove de SVM, 12 de RF e 12 de MLP
na seleção (42); 12 refits aprendidos; um baseline majoritário. Limite
planejado de **110 ajustes nas duas direções**, contando os dois baselines.
É um limite de execuções, não uma promessa de tempo de parede. Épocas MLP
de validação são checkpoints da mesma execução, não novos ajustes.

Usar `.venv/bin/python` no WSL, Python 3.10.12, NumPy 1.26.4, scikit-learn
1.5.2, SciPy 1.13.1, PyTorch 2.3.1+cu121, RTX 4060 de 8 GB. Um trabalho GPU
por vez e até quatro threads CPU; sem alterar as adaptações existentes.
MLP deve fixar Python/NumPy/Torch/CUDA seeds, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
algoritmos determinísticos, cuDNN deterministic e benchmark desativado.

Não convergência é registrada como falha do candidato, sem expandir C,
iterações ou épocas. Candidato sem todos os folds/sementes previstos é
inelegível; se nenhum restar, reportar falha daquela família. Falha no refit
final ou em uma semente é reportada como incompletude, sem substituir a
semente ou chamar execução parcial de completa. Falhas de infraestrutura
podem retomar a mesma configuração com rastreabilidade, sem alterar método.

## 8. Implementação, artefatos e encerramento

Sequência fechada para a execução seguinte:

1. Implementar carregamento, pipelines e executor conforme JSON, validar
   grupos/scalers/labels/contagens e exportar configurações efetivas. Conferir
   a recuperação com o verificador existente, sem refazer a investigação.
2. Executar seleção na origem nas duas direções, salvar previsões out-of-fold,
   scores por pessoa, candidatos falhos, tempos e curvas MLP.
3. Refazer os modelos na origem inteira e registrar o bloqueio das duas
   direções. Modelos antigos não serão usados como novos refits.
4. Predizer uma vez no alvo para cada modelo/semente; salvar scores antes de
   abrir métricas. Reportar todos os modelos, sem escolher variantes adicionais.
5. Consolidar resultados, diferenças, limitações e discussão do TCC; encerrar
   a rodada mesmo se o desempenho alvo permanecer baixo.

Não há executor de treino nesta entrega. `prepare_protocol.py --freeze`
apenas criou splits, hashes e o bloqueio do **desenho**; não substitui o
bloqueio dos **modelos ajustados**, que será criado na execução. Sem argumentos,
o script apenas verifica os artefatos e arquivos de entrada. A configuração
e os splits são versionáveis; os hashes dos dados e ambiente ficam também
em `diagnostics/main-comparison-v1-plan/input-reference.json`, a incluir no
backup junto aos datasets ignorados pelo Git.

Mudanças materiais exigem uma versão documentada, preservando v1, antes da
pontuação alvo. Após abrir o alvo, uma nova variante é outro experimento
exploratório, não uma “correção” silenciosa do ranking. Corrigir um bug real
exige registrar impacto, invalidar resultados afetados e preservar o histórico.

Não expandir a pesquisa de representação, protótipos, calibração ou adaptação
nesta etapa. Os relatórios históricos são contexto de reprodução e limitações,
sem novos treinamentos de UDA previstos. A decisão final será sustentada pela
comparação sob regras comuns, e não pela proximidade com o número do artigo.
