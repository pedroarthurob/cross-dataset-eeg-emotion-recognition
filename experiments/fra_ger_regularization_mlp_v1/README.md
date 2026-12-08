# FRA–GER: regularização e rede pequena, extensão exploratória v1

Autorizada pelo usuário em 07/11/2026 após a rodada logística e sua análise
descritiva de treino versus teste. Material para orientação em 09/11/2026.
Esta é uma nova etapa, motivada após resultados conhecidos; não é novo teste
externo historicamente inédito. Não modifica experimentos, resultados ou locks anteriores.

## Desenho a congelar antes de executar

Mesmas características de entropia diferencial (DE) fornecidas de 1 s, 310
atributos, classes negativa/neutra/positiva, seis condições full/equal e quatro
divisões externas de `fra_ger_logistic_v1`. Cada divisão externa mantém duas
pessoas por base no teste e seis no desenvolvimento. Todas as sessões de uma
pessoa permanecem juntas; IDs são prefixados pela base.

Dentro das seis pessoas de desenvolvimento de cada base, criar duas divisões
internas: três pessoas para ajustar e três para validar, alternando os papéis.
Permutar IDs ordenados com RandomState(2026110701 + divisão externa), FRA
primeiro, GER depois. As pessoas do teste externo nunca entram nessas divisões.
As mesmas validações das duas bases são usadas em todas as condições, inclusive
treinos em uma única base; esta extensão é supervisionada, não adaptação sem labels.

O controle equal recalcula N=2*floor(min(n_FRA,n_GER)/2) em cada treino interno
e refit externo. Singles usam N, mistura N/2 de cada. Usa o mesmo rodízio sem
labels, sem reposição, da rodada anterior. Para internos, identificador de
amostragem=100+10*divisão_externa+divisão_interna; refits usam o identificador
externo original, preservando os pools da rodada anterior. Validação/teste não
são subamostrados. StandardScaler e pesos de classe são sempre ajustados somente
no pool efetivo. Sem normalização por pessoa alvo, novos atributos ou seleção de canais.

## Famílias, seleção e orçamento limitado

Regressão logística multinomial L2/lbfgs, C na ordem **[0,0001; 0,01; 1]**.
Menor C implica regularização mais forte; C=1 é a âncora da rodada anterior.
Demais parâmetros: tol=1e-4, max_iter=2000, fit_intercept=True, random_state=2026110601,
pesos n/(3*n_classe). Não convergência invalida o ajuste e exige inspeção; sem
retry com grade ampliada, sem substituição silenciosa.

Rede pequena do tipo perceptron multicamadas (MLP): **310→64→3**, ReLU,
dropout 0,3, sem BatchNorm. Adam, lr=0,001, batch=512, até 30 épocas.
Dois valores de weight_decay, na ordem [0,01; 0,001]. Duas sementes [8,18]
na seleção; três [8,18,28] no refit final. Não escolher a melhor semente.
Pesos n/(3*n_classe) do treino na perda de entropia cruzada. CPU até quatro
threads, uma tarefa GPU por vez, CUDA determinístico. Sem novas arquiteturas,
taxas ou extrações nesta rodada.

Critério comum: acurácia balanceada média por pessoa na validação de cada base,
seguida da média das duas bases com pesos iguais. Agregar as duas divisões
internas e, na rede, as duas sementes. Para a rede, escolher **uma configuração
e uma época comuns** aos refits da mesma condição/divisão externa, a partir
das curvas de validação agregadas. Isso testa 30 épocas predefinidas; não há
parada escolhida pelo teste externo. Empate até 1e-6: primeiro candidato, depois
época mais cedo. Nenhuma seleção baseada no score de treino.

Após selecionar, refazer cada modelo usando somente as seis pessoas de
desenvolvimento de cada base permitidas pela condição. A rede roda exatamente
pela época selecionada, sem consultar teste. Registrar também métricas de treino
e validação para interpretar generalização, sem usá-las como evidência externa.

Orçamento máximo fixado:

- Logística: 6 condições × 4 externos × (3 C × 2 internos + 1 refit) = **168 ajustes**.
- Rede: 6 × 4 × (2 configurações × 2 internos × 2 sementes + 3 refits) = **264 ajustes**.
- Total: **432 ajustes aprendidos**, 96 modelos finais e 24 baselines majoritários
  de seus pools externos. O custo maior decorre da seleção em pessoas separadas,
  não de uma grade extensa. Não há benchmark de duração desta extensão antes do início.

## Congelamento, etapas e encerramento

Congelar README, código/testes, protocolo, IDs externos/internos, ambiente,
dependências locais de leitura e manifesto original das entradas. Verificar os
locks antigos como dependências; não regenerá-los. Salvar cópia das fontes.

Etapas: freeze → preflight → train → predict → score. Default apenas preflight.
Concluir e congelar todos os refits antes de prever teste; congelar todas as
previsões antes de calcular scores. Não inspecionar resultados externos de
divisões iniciais para mudar as seguintes. Ajustes completos são reutilizados
somente com hashes válidos; ajuste incompleto preservado e bloqueado para revisão.

Métrica principal: acurácia balanceada de três classes por janela dentro da
pessoa, depois média de pessoas de cada base. Rede: primeiro média das três
sementes dentro de cada pessoa, depois média entre pessoas. Reportar cada
semente e seu desvio separadamente da dispersão entre pessoas. Pessoas sem as
três classes têm BA ausente e denominador explícito. Macro-F1 fixa [0,1,2].

Contrastes: mistura menos single da própria base, por família/regime/base;
mistura menos os outros singles, rede menos logística selecionada em cada
condição/base e logística selecionada menos C=1 da rodada anterior. Esta última
comparação usa os mesmos participantes e pools externos; não é uma replicação
independente. Bootstrap pareado de pessoas após média das sementes, 10.000
reamostragens, seed2026110702, percentis 2,5/97,5. Sem p-valores ou bootstrap
de janelas. Treinos/estímulos compartilhados limitam intervalos e inferências.

Somente oito pessoas por base; muitas janelas não são observações independentes.
Receita completa da DE fornecida ainda não recuperada. Não atribuir diferenças
causalmente a cultura/idioma. Não comparar diretamente scores de três classes
com os anteriores binários DEAP–SEED. Ao final, relatar tudo e encerrar a grade,
mesmo sem melhoria; nenhuma expansão automática por causa dos resultados.

## Execução na raiz nova, WSL

```bash
.venv/bin/python -m unittest discover -s experiments/fra_ger_regularization_mlp_v1 -p 'test_*.py' -v
.venv/bin/python experiments/fra_ger_regularization_mlp_v1/run.py --stage freeze
.venv/bin/python experiments/fra_ger_regularization_mlp_v1/run.py --stage preflight
.venv/bin/python -u experiments/fra_ger_regularization_mlp_v1/run.py --stage train
.venv/bin/python experiments/fra_ger_regularization_mlp_v1/run.py --stage predict
.venv/bin/python experiments/fra_ger_regularization_mlp_v1/run.py --stage score
```

Artefatos locais em `diagnostics/fra-ger-regularization-mlp-v1/`, ignorado pelo Git;
resumos em `results/fra-ger-regularization-mlp-v1/`. Não há commit/push automático.
