# Análise de desenvolvimento por banco, participante e fold — 02/11/2026

## Escopo e verificação

Análise posterior à comparação principal, exclusivamente sobre os registros de validação de desenvolvimento. O script não carrega `results.json`, previsões nem exemplos das pessoas de teste. A comparação principal e seus locks permanecem preservados. Foram conferidos 252 ajustes de seleção e 24 escolhas; 72 desses ajustes são MLP, cada um com 30 épocas. Os históricos correspondem exatamente aos participantes de validação de cada fold; os scores de seleção foram reproduzidos numericamente.

Saídas: 2.880 pontos de curva por banco/fold/candidato/época; 912 combinações de participante/modelo/condição, após média das sementes. DEAP tem 26 pessoas, em folds 9/9/8; SEED tem 12, em folds 4/4/4. A média global pondera pessoas igualmente dentro de banco, não os três folds igualmente.

Esses dados já escolheram configurações e épocas. São scores de seleção, não estimativas independentes. Comparações abaixo são exploratórias, sem testes de significância ou alegações causais. RF/MLP usam as duas sementes de seleção, não as cinco sementes finais.

## Principais achados

1. O DEAP permanece próximo do acaso no desenvolvimento, em todos os modelos e condições. Isso não se restringe aos seis participantes do teste.
2. O MLP mostra benefício da mistura no SEED de desenvolvimento: +1,81 pp no regime completo e +0,83 pp com volume igual, comparado a SEED isolado. O sinal não é uniforme entre folds/pessoas.
3. A mistura não produz benefício consistente entre famílias: Random Forest praticamente empata com SEED isolado no regime completo, e os modelos lineares pioram no SEED.
4. O limite de 30 épocas não parece explicar sozinho o resultado. O ganho tardio no DEAP é pequeno; nas misturas, as curvas SEED já estão oscilando perto de um patamar. Sem loss/score de treinamento gravados, não é possível diagnosticar formalmente subajuste ou sobreajuste.

## Curvas de validação do MLP

Valores em %, média de BA por participante e sementes de seleção. As épocas referem-se ao candidato efetivamente escolhido no protocolo. Cada célula contém DEAP / SEED.

| Condição | LR escolhida | Época escolhida | Época 1 | Época 10 | Época 20 | Época 30 |
|---|---:|---:|---:|---:|---:|---:|
| deap_full | 0.0003 | 30 | 50,24 / 50,65 | 50,22 / 51,08 | 50,56 / 52,10 | 50,71 / 52,55 |
| seed_full | 0.0003 | 27 | 49,54 / 62,35 | 50,56 / 64,37 | 50,43 / 65,20 | 50,38 / 65,53 |
| mixed_full | 0.001 | 17 | 50,27 / 63,69 | 50,68 / 65,48 | 50,76 / 66,70 | 50,57 / 66,64 |
| deap_equal | 0.001 | 22 | 50,18 / 50,84 | 50,36 / 51,97 | 50,61 / 52,39 | 50,67 / 52,99 |
| seed_equal | 0.0003 | 26 | 49,68 / 61,31 | 50,40 / 64,39 | 50,78 / 64,75 | 50,57 / 65,29 |
| mixed_equal | 0.001 | 27 | 50,51 / 61,98 | 50,78 / 64,33 | 50,74 / 66,01 | 50,73 / 66,04 |

No DEAP completo, a escolha chegou à época 30 pelo critério conjunto dos bancos: DEAP passou de 50,56% na época 20 para 50,71% na 30, enquanto SEED passou de 52,09% para 52,55%. Portanto, atingir o limite não equivale a observar forte aprendizado tardio no próprio DEAP.

Nas misturas completas, SEED atinge seu máximo na época 17 (LR 0,001) ou 20 (LR 0,0003). Com volume igual, os máximos SEED ficam nas épocas 27 e 20. Alguns outros candidatos ainda melhoram no fim; não podemos excluir ganho além de 30, mas não há evidência de que apenas prolongar o treino resolveria o problema.

O efeito do MLP também não depende apenas de comparar hiperparâmetros diferentes: na época fixa 30, com a mesma LR entre SEED e mistura, o ganho SEED da mistura completa é +1,51 pp para LR 0,001 e +1,15 pp para LR 0,0003; com volume igual, +0,68 e +0,56 pp. Isso é um controle descritivo adicional nos mesmos dados de seleção.

## Resultados por fold do MLP

Configuração e época escolhidas pelo protocolo em cada condição. Valores BA %.

| Condição | Banco validado | Fold 0 | Fold 1 | Fold 2 | Média por pessoa |
|---|---|---:|---:|---:|---:|
| deap_full | DEAP | 51,33 | 49,87 | 50,96 | 50,71 |
| deap_full | SEED | 51,82 | 51,20 | 54,64 | 52,55 |
| seed_full | DEAP | 50,89 | 50,81 | 49,99 | 50,59 |
| seed_full | SEED | 66,14 | 64,79 | 65,43 | 65,45 |
| mixed_full | DEAP | 51,79 | 49,83 | 50,67 | 50,77 |
| mixed_full | SEED | 67,92 | 64,70 | 69,18 | 67,27 |
| deap_equal | DEAP | 51,22 | 49,83 | 50,66 | 50,57 |
| deap_equal | SEED | 53,89 | 51,99 | 53,49 | 53,12 |
| seed_equal | DEAP | 52,08 | 49,76 | 50,56 | 50,81 |
| seed_equal | SEED | 66,13 | 64,11 | 65,73 | 65,32 |
| mixed_equal | DEAP | 51,34 | 50,55 | 51,27 | 51,05 |
| mixed_equal | SEED | 66,52 | 64,04 | 67,90 | 66,15 |

Na comparação MLP mistura completa menos SEED completo, o ganho no SEED é +1,78 / −0,09 / +3,75 pp nos folds 0/1/2. Com volume igual: +0,39 / −0,07 / +2,18 pp. O fold 2 concentra o maior ganho. As partições de treino e validação mudam juntas: o efeito de fold não pode ser atribuído exclusivamente às pessoas validadas.

## Resultados por participante

No MLP/SEED completo, a mistura ajuda 8/12 pessoas e prejudica 4/12. As maiores melhoras são SEED:13 (+10,18 pp) e SEED:11 (+7,01 pp); a maior piora é SEED:6 (−4,01 pp). Essas duas maiores contribuições positivas respondem por aproximadamente 79% da soma líquida dos deltas. Se apenas retirarmos suas contribuições do cálculo (sem retreinar), o delta médio das outras dez pessoas fica em +0,46 pp. Esse cálculo serve somente para mostrar concentração; não é justificativa para excluir participantes.

Com volume igual, a mistura ajuda 6/12 e prejudica 6/12 pessoas SEED. Sem as duas maiores contribuições positivas na média descritiva, o ganho das outras dez fica em cerca de +0,01 pp.

A BA por pessoa no MLP misto completo varia de 56,96% a 87,09% no SEED (SD entre pessoas 9,39 pp), contra SD médio entre as duas sementes dentro de pessoa de 2,33 pp. No DEAP varia de 46,88% a 61,02%, com média 50,77%. Comparar essas dispersões é descritivo: duas sementes não caracterizam toda a variabilidade de inicialização.

Há previsões quase constantes em vários participantes DEAP apesar de ambas as classes estarem presentes. No MLP misto completo, 30,8% dos pares pessoa/semente DEAP predizem positivo em no máximo 5% ou no mínimo 95% das janelas; SEED isolado: 40,4%; DEAP isolado: 17,3%. Isso é compatível com uma fronteira pouco útil para essas pessoas, mas não demonstra corrupção dos sinais, erro de labels ou uma causa específica.

## Comparação entre famílias

| Condição | Modelo | DEAP validação (%) | SEED validação (%) |
|---|---|---:|---:|
| deap_full | logistic | 50,37 | 52,96 |
| deap_full | linear_svm | 50,51 | 52,61 |
| deap_full | random_forest | 49,89 | 51,76 |
| deap_full | mlp | 50,71 | 52,55 |
| seed_full | logistic | 51,02 | 63,76 |
| seed_full | linear_svm | 50,69 | 63,60 |
| seed_full | random_forest | 50,86 | 68,29 |
| seed_full | mlp | 50,59 | 65,45 |
| mixed_full | logistic | 50,93 | 61,19 |
| mixed_full | linear_svm | 50,97 | 60,70 |
| mixed_full | random_forest | 49,82 | 68,24 |
| mixed_full | mlp | 50,77 | 67,27 |
| deap_equal | logistic | 50,37 | 52,96 |
| deap_equal | linear_svm | 50,51 | 52,61 |
| deap_equal | random_forest | 50,09 | 51,79 |
| deap_equal | mlp | 50,57 | 53,12 |
| seed_equal | logistic | 51,04 | 63,39 |
| seed_equal | linear_svm | 50,72 | 63,15 |
| seed_equal | random_forest | 50,84 | 68,17 |
| seed_equal | mlp | 50,81 | 65,32 |
| mixed_equal | logistic | 50,95 | 60,09 |
| mixed_equal | linear_svm | 50,96 | 59,66 |
| mixed_equal | random_forest | 50,12 | 67,68 |
| mixed_equal | mlp | 51,05 | 66,15 |

RF no SEED: 68,29% com SEED completo e 68,24% com mistura completa; 68,17% e 67,68% com volume igual. O efeito depende da família, além das pessoas. Portanto, os registros não sustentam nem incompatibilidade absoluta entre os bancos nem benefício geral da mistura.

## Experimento recomendado: estabilidade por participantes

Priorizar uma extensão de robustez do MLP com novas divisões dos participantes de desenvolvimento. Pergunta: o pequeno ganho observado com mistura e volume controlado reaparece em diferentes composições de treino/validação, ou muda de sinal?

Proposta para aprovar antes de executar:

- Usar somente as 26 pessoas DEAP e 12 SEED de desenvolvimento; manter as nove pessoas de teste fora de todo o processo.
- Três novas partições de três folds por pessoa, com sementes de divisão fixadas antecipadamente. Todas as sessões/trials de uma pessoa permanecem juntas.
- Comparar DEAP, SEED e mistura 50/50 com o mesmo orçamento de janelas de treino em cada fold; manter representação, scaler e amostragem do protocolo.
- MLP original; duas taxas de aprendizado já existentes (0,001 e 0,0003), analisadas separadamente; duas sementes de inicialização (8 e 18).
- Fixar a comparação principal na época 30 para todos, sem escolher uma época ou LR vencedora após observar os resultados. Registrar curvas, loss de treino e métricas por banco/pessoa.
- Orçamento: 3 partições × 3 folds × 3 condições × 2 LRs × 2 sementes = 108 ajustes MLP. Nenhum ajuste foi iniciado por esta análise.
- Reportar contrastes pareados por participante, fold e partição. Reaparições da mesma pessoa, folds e partições não são observações independentes; não aumentar artificialmente o n. Não usar essa extensão como novo teste externo.

Se o benefício mudar muito de sinal, ganha força a interpretação de sensibilidade à composição dos participantes. Se reaparecer de forma estável, haverá apoio exploratório para benefício no desenvolvimento, coexistindo com o resultado já obtido no teste; isso não apaga nem substitui a comparação original. Uma curva de proporções seria uma etapa posterior, caso essa investigação a justifique.

O protocolo dessa extensão ainda precisa ser escrito/congelado antes do treinamento. Não é necessário iniciar 100 épocas em todas as condições nem reabrir diagnósticos de rótulos para responder à hipótese prioritária.

## Rastreabilidade

- Script: `tools/analyze_main_comparison_development.py`.
- Dados derivados e hashes dos 276 arquivos lidos: `diagnostics/main-comparison-v2-development-analysis-20261102/`.
- CSV de curvas, participantes, resumos e contrastes acompanha `analysis.json`.
