# Comparação de treinamento com datasets separados e mesclados — v2

Este é o protocolo vigente. Substitui o desenho v1 antes de qualquer treinamento
da comparação principal. A v1 permanece intacta para rastreabilidade. A investigação
diagnóstica está encerrada; sua síntese permanece em `diagnostics-closure-20261026.md`.
O objetivo central do TCC é **avaliar o treinamento supervisionado com DEAP + SEED**,
comparado ao treinamento com cada banco isoladamente. Não é somente transferência
direta, reprodução do artigo ou adaptação não supervisionada.

## Pergunta, entradas e divisões

Pergunta: adicionar exemplos de outro dataset melhora o reconhecimento de emoções
de participantes que não entraram no desenvolvimento do modelo?

Mantemos negativo/positivo, PSD publicada existente de 160 características,
canais SEED alinhados à ordem DEAP, labels DEAP recuperados explicitamente em
`data/DEAP/recovered-labels-v1/`, limiar de valência 4,5; SEED pré-processado
0/2 → 0/1, excluindo neutro. Não há nova extração espectral nesta etapa.
Min–max por janela [-1,1] e StandardScaler ajustado somente no treino efetivo
de cada condição/fold, aplicado sem reajuste à validação e ao teste.

Antes de qualquer ajuste, a permutação RandomState(20261028) dos IDs ordenados
reserva **6 pessoas DEAP e 3 SEED para teste**. Restam 26 DEAP e 12 SEED para
desenvolvimento. Estes são divididos em três folds de validação (9/9/8 DEAP,
4/4/4 SEED). O fold k junta a validação k dos dois bancos. Os IDs exatos estão
em `experiments/main_comparison_v2/splits.json`.

Todas as sessões, trials e janelas da mesma pessoa ficam no mesmo conjunto.
As mesmas pessoas de teste são avaliadas em todas as condições e modelos.
Não ajustar scaler, limiar, hiperparâmetro, época ou mistura com dados de teste.
Os dados já foram explorados em diagnósticos: o teste é reservado para esta
rodada, não uma validação externa historicamente inédita. Um único split e
somente três pessoas SEED no teste limitam a generalização das conclusões.

## Seis condições predefinidas

Comparação principal, usando todos os exemplos dos participantes de treino:

- `deap_full`: somente DEAP;
- `seed_full`: somente SEED;
- `mixed_full`: concatenação DEAP + SEED.

Comparação complementar de volume controlado:

- `deap_equal`: N janelas DEAP;
- `seed_equal`: N janelas SEED;
- `mixed_equal`: N/2 janelas DEAP e N/2 SEED.

Em cada fold, e novamente no refit, N = 2 × floor(min(n_DEAP, n_SEED)/2),
usando exclusivamente os exemplos disponíveis de treino. N é idêntico nas
três condições equal daquele estágio. A amostragem não consulta labels:
ordem aleatória por pessoa e dentro de pessoa, semente 20261029, selecionando
janelas em rodízio entre pessoas, sem reposição. Os índices são reproduzíveis;
contagens por pessoa e hash da sequência ficam registrados em cada ajuste.
Não se amostram os conjuntos de validação e teste.

Essa seleção de janelas ocorre somente no treino, nunca para separar treino
e teste. Ela iguala número de janelas, não número de trials independentes,
pessoas, duração efetiva ou diversidade de estímulos. Portanto, o controle
reduz a confusão entre volume e mistura, mas não prova um efeito causal puro
da diversidade. Os datasets também diferem em aquisição e definição dos labels
(valência autorrelatada no DEAP versus categorias de estímulos no SEED).

Não há pesos extras por dataset. O treinamento usa pesos globais de classe
n/(2*n_classe), calculados no pool efetivo. A mistura full conserva a proporção
natural de janelas; a equal usa 50/50. Nenhuma proporção será otimizada no teste.

## Modelos e seleção

Mesmos modelos e grade limitada da v1, registrados integralmente no JSON:

- Baseline majoritário do pool de treino, empate → negativo.
- Logística L2/lbfgs, C=0,01/0,1/1, max_iter=2000.
- SVM linear L2/squared_hinge, dual=auto, C=0,01/0,1/1, max_iter=20000.
- Random Forest, 300 árvores, max_depth=12/ilimitada, min_samples_leaf=5,
  sqrt features, bootstrap, quatro threads.
- MLP 160→128→64→2, ReLU, dropout 0,2, sem BatchNorm; Adam,
  weight_decay=0,0005; lr=0,001/0,0003; lote 256; até 30 épocas.

Todos os modelos aprendidos usam pesos de classe. Cada família pode escolher
sua configuração por condição. **O critério é comum:** média de BA por pessoa
out-of-fold dentro de cada banco, seguida de média dos dois bancos com peso
igual. RF/MLP usam sementes 8 e 18 na seleção; determinísticos uma execução.
Isso evita favorecer automaticamente o banco com mais pessoas ou janelas.
Empate até 1e-6: primeiro candidato; MLP, época mais cedo dentro do candidato.
A época MLP é comum aos folds e sementes, escolhida pelas curvas agregadas.

Validação de desenvolvimento dos **dois bancos** é disponível igualmente a
todas as condições, inclusive as que treinam em um só banco. Assim, o contraste
controla quais exemplos entram no ajuste dos modelos, mantendo o mesmo objetivo
de seleção. Não chamar as condições isoladas de UDA sem labels do outro domínio:
há labels dos dois bancos na validação, mas jamais das pessoas de teste.
Não há CV aninhada; scores de desenvolvimento são scores de seleção.

Refit usando somente os participantes de desenvolvimento (26 e/ou 12), nunca
as pessoas de teste. LR/SVM/baseline: uma execução final; RF/MLP: sementes
8,18,28,38,48 com configuração e época já escolhidas. Não escolher a melhor
semente. Limiar SVM zero; argmax nos demais, empate → negativo. Sem PC-TTA,
adaptação, normalização global do teste ou calibração individual.

## Avaliação e fim da rodada

Concluir e congelar todos os refits das seis condições antes de gerar previsões
de teste. Gerar e salvar todas as previsões sem scores de desempenho. Somente
depois abrir o estágio de avaliação, verificando hashes dos modelos e previsões.
O filtro negativo/positivo SEED pode consultar identidade de classe unicamente
para construir a coorte prevista. O ajuste não carrega participantes de teste.

Métrica principal: média da BA por janela entre pessoas de teste, reportada
separadamente em DEAP e SEED. Reportar também acurácia, BA, macro-F1, recalls,
matriz de confusão e fração de positivos por pessoa e agregados, tempos e memória
GPU quando disponível. BA de subconjunto com classe única é ausente, com número
de pessoas elegíveis explícito. Macro-F1 fixa classes [0,1].

RF/MLP: todas as cinco sementes, média e desvio-padrão amostral; determinísticos
sem desvio artificial. Contrastes centrais, dentro da mesma família e banco de
teste: mixed_full menos cada single_full e mixed_equal menos cada single_equal.
Baseline majoritário fica disponível em cada condição. Intervalos descritivos
por bootstrap pareado de pessoas, após média das sementes por pessoa, 10.000
reamostragens, seed20261028, percentis2,5/97,5. Não reamostrar janelas nem tratar
estímulos compartilhados como independentes. Com três pessoas SEED, intervalos
são muito limitados; não há testes de significância ou p-valores.

O relatório final discute benefício/prejuízo da mistura em cada banco, efeitos
de volume e estabilidade entre sementes. Não declarar vencedor universal por
uma média que esconda piora em um banco. Resultados do artigo e diagnósticos de
calibração são contexto separado. Encerrar a rodada mesmo que todos fiquem
perto do acaso; nenhuma expansão automática de busca após ver o teste.

## Orçamento, execução e retomada

Seis condições × (42 ajustes de seleção + 13 refits/baseline) = **330 ajustes**:
60 logística, 60 SVM, 102 RF, 102 MLP, 6 baselines. Um trabalho GPU por vez,
quatro threads CPU; ambiente WSL/.venv existente. CUDA determinístico e seeds
fixadas. A nova rede é simples e diferente da arquitetura do artigo.

`run.py` sem argumentos executa apenas preflight. Os estágios train/predict/score
exigem indicação explícita. Preflight verifica hashes, versões, splits, dados de
desenvolvimento, disponibilidade CUDA e igualdade dos orçamentos; não treina nem
calcula desempenho. Testes unitários usam dados sintéticos pequenos em CPU.

Treinos concluídos têm marcador atômico; uma nova chamada train os reutiliza.
Um ajuste interrompido recomeça desde o início, com a mesma semente. Não há retomada
no meio de uma época. Candidato sem todos os folds/sementes convergidos é inelegível.
Falhas finais não são substituídas; a execução incompleta bloqueia o relatório
completo e registra o problema. Falhas exigem leitura do log, não ampliação da grade.
Os arquivos anteriores permanecem preservados. Não executar dois processos da
rodada simultaneamente. Ao pausar, preferir Ctrl+C; treinos concluídos ficam salvos.

O código e desenho são congelados antes de rodar. Alterações materiais exigem
emenda versionada, sem sobrescrever v1/v2 ou resultados. Registros ficam em
`diagnostics/main-comparison-v2/`, que deve entrar no backup externo dos artefatos.

### Estimativa inicial de duração

Não foi feito benchmark da nova rodada para poupar bateria. Os registros antigos
de source-controls vão de 13:29 a 18:26 UTC (~5 h) para nove treinos de outra rede
e avaliação; isso é tempo decorrido de outra execução, não uma calibração válida
do novo MLP/RF. O número de ajustes aumentou, mas a nova rede é bem mais simples.

Para planejamento, reservar **8–24 horas ligado ao carregador**, podendo sair
dessa faixa. É estimativa provisória, não duração medida. RF/CPU, validação a cada
época, temperatura, concorrência e política de energia podem dominar o tempo.
Após os primeiros ajustes reais, usar `done.json/seconds` e o estágio/configuração
para refinar a previsão sem mudar o protocolo. Não gastar a bateria atual medindo
isso. A preparação leve foi separada dos treinamentos e não agenda início futuro.
