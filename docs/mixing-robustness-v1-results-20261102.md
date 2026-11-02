# Estabilidade da mistura — resultados da extensão v1 (02/11/2026)

## Resposta principal

O pequeno benefício da mistura 50/50 reapareceu no SEED de desenvolvimento, sobretudo com LR 0,0003. Nessa LR, a mistura superou SEED isolado nas três partições e em ambas as sementes por partição; o ganho médio descritivo entre partições foi +1,12 ponto percentual. Com LR 0,001, o ganho médio foi +0,31 pp, com uma partição praticamente empatada e sinais diferentes entre sementes.

Isso não significa melhora uniforme: na média das três partições com LR 0,0003, seis das 12 pessoas SEED melhoraram e seis pioraram. O participante SEED:13 concentra a maior contribuição positiva. No DEAP, a mistura não melhorou a generalização em relação a DEAP isolado e ficou próxima de 50%. Portanto, a extensão apoia um benefício pequeno e heterogêneo no SEED, dependente da configuração, sem benefício conjunto consistente nos dois bancos.

## Execução e integridade

- 108/108 ajustes concluídos sem falhas; código de saída zero; duração de 35 min 19 s.
- Modelos e históricos conferidos pelo lock final. Recalculados independentemente os 36 scores de resumo e os 24 contrastes pareados a partir dos históricos de época 30.
- Verificados os IDs de treino e validação de cada ajuste. Nenhuma das nove pessoas do teste original entrou nos ajustes ou nas métricas desta extensão.
- Três novas partições, três folds por partição, duas sementes de inicialização (8 e 18), LRs 0,001 e 0,0003 analisadas separadamente; 30 épocas fixas.
- DEAP, SEED e mistura 50/50 com o mesmo número de janelas em cada fold: 39.440 nos folds 0/1 e 41.760 no fold 2. Nenhuma seleção da melhor época, LR ou partição.
- Não houve novo refit final nem novas previsões no teste original. A extensão não modifica ou substitui a comparação principal.

## Métrica principal por nova partição

Acurácia balanceada (%) por janela dentro de pessoa, seguida de média das duas sementes por pessoa e média das pessoas out-of-fold dentro de banco. Partições 1/2/3 abaixo correspondem a repeat 0/1/2 nos arquivos.

| LR | Banco validado | Partição | Treino DEAP | Treino SEED | Mistura 50/50 | Mistura − treino no próprio banco (pp) |
|---|---|---:|---:|---:|---:|---:|
| 0.001 | DEAP | 1 | 50,93 | 49,91 | 49,92 | -1,01 |
| 0.001 | DEAP | 2 | 50,95 | 50,13 | 51,00 | 0,05 |
| 0.001 | DEAP | 3 | 50,92 | 50,35 | 50,45 | -0,46 |
| 0.001 | SEED | 1 | 52,49 | 65,61 | 65,58 | -0,03 |
| 0.001 | SEED | 2 | 53,63 | 64,41 | 65,01 | 0,61 |
| 0.001 | SEED | 3 | 52,68 | 64,48 | 64,84 | 0,36 |
| 0.0003 | DEAP | 1 | 51,31 | 49,79 | 50,13 | -1,18 |
| 0.0003 | DEAP | 2 | 51,34 | 50,12 | 51,01 | -0,33 |
| 0.0003 | DEAP | 3 | 51,01 | 49,98 | 50,42 | -0,59 |
| 0.0003 | SEED | 1 | 53,77 | 65,77 | 66,00 | 0,22 |
| 0.0003 | SEED | 2 | 54,39 | 63,76 | 65,97 | 2,21 |
| 0.0003 | SEED | 3 | 53,45 | 64,58 | 65,50 | 0,91 |

## Sinal dos contrastes em folds e sementes

Contagens descritivas; folds e partições compartilham pessoas e não são réplicas independentes.

| LR | Banco | Mistura menos | Delta médio entre partições (pp) | Folds positivos / 9 | Pares partição/semente positivos / 6 | Pessoas com delta médio positivo / total |
|---|---|---|---:|---:|---:|---:|
| 0.001 | DEAP | deap_equal | -0,47 | 3/9 | 1/6 | 10/26 |
| 0.001 | DEAP | seed_equal | 0,33 | 7/9 | 4/6 | 13/26 |
| 0.001 | SEED | deap_equal | 12,21 | 9/9 | 6/6 | 11/12 |
| 0.001 | SEED | seed_equal | 0,31 | 6/9 | 3/6 | 5/12 |
| 0.0003 | DEAP | deap_equal | -0,70 | 2/9 | 0/6 | 9/26 |
| 0.0003 | DEAP | seed_equal | 0,55 | 7/9 | 6/6 | 11/26 |
| 0.0003 | SEED | deap_equal | 11,95 | 9/9 | 6/6 | 10/12 |
| 0.0003 | SEED | seed_equal | 1,12 | 7/9 | 6/6 | 6/12 |

No SEED, a comparação informativa para benefício da mistura é contra SEED isolado. Superar o treino apenas em DEAP, por cerca de 12 pp, não demonstra por si só vantagem de combinar bancos quando já se dispõe de SEED.

Com LR 0,0003, a mistura ganha de SEED isolado em 7/9 folds e nos seis pares partição/semente. Os deltas médios por partição são +0,22 / +2,21 / +0,91 pp. Com LR 0,001: −0,03 / +0,61 / +0,36 pp, com apenas 3/6 pares partição/semente positivos.

No DEAP, a mistura fica abaixo de DEAP isolado em duas das três partições com LR 0,001 (média −0,47 pp), e nas três com LR 0,0003 (média −0,70 pp). Ganhar de SEED isolado nesse banco não supera o controle de treino no próprio DEAP.

## Heterogeneidade entre participantes SEED

Contraste mistura menos SEED isolado em pontos percentuais, primeiro média das sementes e depois média das três partições por pessoa.

| Pessoa | LR 0,001 — média (pp) | LR 0,0003 — média (pp) | LR 0,0003 — partições 1 / 2 / 3 (pp) |
|---|---:|---:|---|
| SEED:1 | -1,20 | -3,16 | -2,30 / -4,19 / -3,00 |
| SEED:4 | -0,01 | -0,48 | -0,50 / 0,48 / -1,40 |
| SEED:5 | -0,91 | 0,85 | -1,27 / 1,68 / 2,14 |
| SEED:6 | -5,27 | -1,80 | -3,15 / 1,73 / -3,99 |
| SEED:7 | -4,05 | -2,84 | -3,20 / -4,78 / -0,55 |
| SEED:8 | 1,22 | 4,42 | 2,12 / 7,57 / 3,58 |
| SEED:9 | 3,15 | 4,64 | 2,91 / 4,02 / 7,01 |
| SEED:11 | 0,85 | 1,93 | 2,20 / 3,85 / -0,26 |
| SEED:12 | 3,77 | 3,07 | 2,10 / 2,45 / 4,65 |
| SEED:13 | 11,02 | 11,17 | 11,14 / 10,68 / 11,70 |
| SEED:14 | -2,92 | -4,02 | -4,93 / -0,91 / -6,22 |
| SEED:15 | -1,91 | -0,39 | -2,43 / 3,92 / -2,67 |

Com LR 0,0003, SEED:13 melhora em média +11,17 pp; SEED:14 piora −4,02 pp e SEED:1 piora −3,16 pp. Quatro pessoas melhoram nas três partições, três pioram nas três, e as demais mudam de sinal. Com LR 0,001, cinco pessoas têm delta médio positivo e sete negativo.

Sensibilidade descritiva da média: se apenas omitirmos a contribuição de SEED:13, sem retreinar nada, o delta SEED médio fica em +0,20 pp para LR 0,0003 e −0,66 pp para LR 0,001. Omitindo as duas maiores contribuições positivas, fica em −0,24 e −1,11 pp, respectivamente. Não são resultados de uma nova coorte ou justificativa para excluir pessoas; apenas mostram concentração do efeito.

## Treino versus validação

Médias descritivas na época 30, com treinamento avaliado em modo eval. Pessoas no treino podem ter subconjuntos amostrados de janelas; seus scores não são comparáveis como amostras de mesma dificuldade às pessoas de validação.

| LR | Condição | Banco | BA no treino (%) | BA na validação (%) |
|---|---|---|---:|---:|
| 0.001 | deap_equal | DEAP | 61,14 | 50,93 |
| 0.001 | seed_equal | SEED | 87,48 | 64,83 |
| 0.001 | mixed_equal | DEAP | 57,81 | 50,46 |
| 0.001 | mixed_equal | SEED | 80,71 | 65,14 |
| 0.0003 | deap_equal | DEAP | 61,09 | 51,22 |
| 0.0003 | seed_equal | SEED | 86,81 | 64,71 |
| 0.0003 | mixed_equal | DEAP | 58,15 | 50,52 |
| 0.0003 | mixed_equal | SEED | 79,08 | 65,82 |

O MLP treinado só em DEAP aprende associações do treino (~61% de BA), mas fica em ~51% ao validar outras pessoas. Treinado só em SEED, chega a ~87% no treino e ~65% na validação. Esse afastamento é compatível com dificuldade de generalização e sobreajuste; não favorece a hipótese de que simplesmente faltou tempo para aprender o treino. Não prova a causa dos erros nem exclui outras melhorias.

As losses globais de validação aumentam enquanto as de treino caem em várias condições. Essa loss de validação reúne os dois bancos e usa pesos calculados no pool de treino: não é loss por banco, não tem peso igual por participante/banco e não deve fundamentar uma explicação causal de uma diferença entre bancos. Nenhuma época foi trocada em função dessas curvas.

## O que isso permite concluir

1. A mistura 50/50 não é absolutamente incapaz de ajudar: há benefício exploratório no SEED, mais repetível com LR 0,0003 nas partições examinadas.
2. O efeito é pequeno na média, concentrado e heterogêneo; não há melhoria simultânea consistente no DEAP e SEED. Não declarar um modelo universalmente melhor.
3. O DEAP segue sendo uma dificuldade de generalização entre participantes, inclusive quando ele próprio fornece todo o treino. Isso reduz o apoio à explicação de que o problema seria apenas a mistura.
4. A análise não diagnostica erro no artigo/repositório nem incompatibilidade causal entre bancos. Essas hipóteses exigiriam outros controles.
5. A extensão não reverte o resultado do teste original. Ela usa somente as mesmas 38 pessoas de desenvolvimento, sob outros folds e sem seleção de época/LR; a rodada original usou refits, seleção e pessoas de teste distintos. Não atribuir toda diferença entre as rodadas exclusivamente ao split.

## Limites e recomendação

Os três conjuntos de folds reutilizam as mesmas 26 pessoas DEAP e 12 SEED, portanto não representam 114 participantes novos, nem fornecem três testes independentes. A extensão foi motivada após a comparação principal e deve ser apresentada como exploratória. São duas sementes por configuração, sem p-valores ou conclusão de significância.

Já há uma mensagem mais concreta para o orientador: a ausência de benefício consistente no teste original coexiste com um pequeno benefício exploratório no SEED de desenvolvimento; a resposta depende do banco, configuração e participante. Recomenda-se consolidar e discutir essa evidência antes de ampliar a busca. Aumentar épocas indiscriminadamente não é a prioridade indicada pelas curvas.

## Rastreabilidade

- Protocolo e splits congelados: `experiments/mixing_robustness_v1/`.
- Resultados da época 30: `diagnostics/mixing-robustness-v1/results.json`.
- Auditoria, curvas e CSVs derivados: `diagnostics/mixing-robustness-v1/analysis/`.
- Script reproduzível: `tools/analyze_mixing_robustness_results.py`.
