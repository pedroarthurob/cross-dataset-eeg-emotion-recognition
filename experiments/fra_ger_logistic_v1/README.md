# FRA, GER e mistura: regressão logística, rodada exploratória v1

Autorizada pelo usuário nesta conversa após auditoria dos dados e código recebido.
Preparada em 06/11/2026 para reunião de 09/11. Experimento novo, separado das
rodadas DEAP–SEED. Não usa o SEED chinês, movimentos dos olhos ou sinais originais.

## Desenho definido antes do treino

- Características de entropia diferencial (DE) fornecidas, exclusivamente 1 s;
  cinco bandas na ordem delta/theta/alpha/beta/gamma, 62 canais na ordem idêntica
  das planilhas FRA/GER; concatenação por banda, 310 entradas.
- Três classes: 0 negativa, 1 neutra, 2 positiva. Não é o problema binário anterior.
- Oito pessoas de cada base; FRA 24 sessões, GER 20. Reunir partições recebidas
  train/test dentro da pessoa, preservando sua identidade e proveniência.
- Quatro folds externos, duas pessoas de cada base no teste de cada fold.
  Permutar IDs numéricos com RandomState(2026110601), FRA primeiro e GER depois,
  e dividir em quatro blocos. Mesmos folds em todas as condições; cada pessoa
  é avaliada uma vez por condição. Todas as sessões de uma pessoa ficam juntas.
- Sem seleção de hiperparâmetros ou épocas; não é necessária validação interna
  para a configuração fixa. Dados de teste não ajustam transformações ou pesos.
- Seis condições: fra_full, ger_full, mixed_full e fra_equal, ger_equal,
  mixed_equal. Full usa todo o treino disponível da composição. Equal usa
  N=2*floor(min(n_FRA,n_GER)/2), calculado no treino do fold; singles usam N,
  mistura N/2 de cada base. Não reduzir teste.
- Seleção de janelas sem labels, por rodízio de pessoas e, dentro de pessoa,
  sessões; ordem pseudoaleatória dentro da sessão, sem reposição. Semente
  2026110602 + 100*fold + índice da base (FRA=0, GER=1). O pool selecionado
  para N/2 é prefixo da mesma ordem usada para N; salvar os índices e hashes.
- StandardScaler ajustado somente no pool efetivo de cada ajuste. Sem min–max
  por janela, normalização de pessoa de teste ou calibração alvo.
- Regressão logística multinomial, C=1, solver=lbfgs, penalidade L2,
  fit_intercept=True, tol=1e-4, max_iter=2000, random_state=2026110601,
  pesos de classe n/(3*n_classe) do pool efetivo. Sem grade ou tentativas extras.
  Scikit-learn 1.5.2 escolhe multinomial automaticamente para três classes/lbfgs.
  Aviso de não convergência invalida o ajuste e bloqueia o relato completo.
- Comparador majoritário do mesmo pool, empate pela menor classe.
- 6 condições × 4 folds = 24 ajustes aprendidos + 24 comparadores majoritários.
  Um ajuste por vez, até quatro threads CPU; não usa GPU.

## Congelamento e avaliação

Congelar código, README, protocolo, splits, ambiente e manifesto das 44 entradas
de 1 s, das duas planilhas e dos leitores fornecidos. Não alterar locks antigos.
Conferir os hashes antes dos estágios e após concluir. Retomada reaproveita somente
ajustes completos com hashes válidos; um ajuste incompleto bloqueia continuação
automática para revisão, sem sobrescrever artefatos.

Salvar e congelar todos os modelos antes das previsões. Salvar e congelar todas
as previsões antes de calcular scores. Não abrir scores de folds intermediários
para alterar configuração. Entradas podem ser auditadas por integridade/labels,
mas labels de teste não entram no ajuste, amostragem, pesos ou scaler.

Métrica principal: acurácia balanceada (média dos recalls das três classes) por
janela dentro de pessoa, seguida da média entre pessoas de cada base. Se faltar
classe em uma pessoa, sua métrica principal é ausente e o denominador é explícito.
Reportar acurácia, macro-F1 com classes fixas [0,1,2], recalls, confusões, frações
preditas, contagens, métricas por sessão, tempo e número de iterações.

Contrastes principais: mistura menos treinamento na própria base, por base e
regime. Também reportar mistura menos cada single para contextualizar transferência.
Intervalos descritivos por bootstrap pareado de pessoas, 10.000 reamostragens,
seed 2026110603, percentis 2,5/97,5. Mesmos modelos compartilham treino entre folds
e estímulos; intervalos não incorporam toda incerteza do aprendizado. Sem p-valores,
reamostragem de janelas ou escolha de configuração pelo resultado.

## Limitações e regra de encerramento

Rodada exploratória, somente oito pessoas por base, estímulos conhecidos entre
participantes e GER com duas/três sessões. A receita exata da DE fornecida não
foi recuperada integralmente; igualdade de nomes/bandas não demonstra extração
idêntica. Não é teste de causalidade de cultura/idioma nem reprodução do artigo.
Resultados não são diretamente comparáveis aos scores binários PSD DEAP–SEED.
Igualar janelas não iguala pessoas, filmes ou duração independente. Usar todas
as janelas da pessoa implica ponderação por duração de sessão dentro da pessoa.

Encerrar e relatar as seis condições, independentemente da direção dos resultados.
Não acrescentar redes, grades, splits ou outra representação após olhar os scores
desta rodada. Ampliação futura deve ser identificada como nova etapa.

## Execução e arquivos

Na raiz nova, usando o Python WSL próprio:

```bash
.venv/bin/python -m unittest discover -s experiments/fra_ger_logistic_v1 -p 'test_*.py' -v
.venv/bin/python experiments/fra_ger_logistic_v1/run.py --stage freeze
.venv/bin/python experiments/fra_ger_logistic_v1/run.py --stage preflight
.venv/bin/python experiments/fra_ger_logistic_v1/run.py --stage train
.venv/bin/python experiments/fra_ger_logistic_v1/run.py --stage predict
.venv/bin/python experiments/fra_ger_logistic_v1/run.py --stage score
```

Sem argumentos executa somente preflight. Freeze recusa sobrescrever desenho.
Dados, modelos, scalers, índices e previsões ficam exclusivamente em
`diagnostics/fra-ger-logistic-v1/`, ignorado pelo Git: fazer backup.
Resumos sem exemplos ficam em `results/fra-ger-logistic-v1/`; relatório explicativo
e figuras serão acrescentados após a execução. Não há commit/push automático.
