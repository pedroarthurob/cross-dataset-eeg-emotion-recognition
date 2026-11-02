# Comparação principal v2 — resultados de 02/11/2026

## Conclusão

Nesta divisão de participantes, a mistura DEAP + SEED não trouxe benefício consistente sobre o treinamento somente em SEED. No teste SEED, todos os modelos aprendidos tiveram média de acurácia balanceada menor com a mistura do que com SEED isolado, tanto no regime completo quanto no controle de volume. A mistura superou DEAP isolado nesse banco, mas isso não demonstra vantagem sobre a melhor composição isolada. No teste DEAP, os resultados ficaram próximos de 50%, sem recuperação convincente da generalização entre pessoas.

Esta conclusão encerra a rodada prevista; não implica impossibilidade geral de benefício da mistura e não motiva busca automática de variantes no teste.

## Integridade e execução

- 330/330 ajustes concluídos, sem registros de falha; 78 modelos finais congelados antes das previsões.
- 156 arquivos de previsão (78 modelos × 2 bancos) salvos e congelados antes da avaliação; hashes reconferidos.
- Protocolo, grades, splits e sementes preservados. Labels DEAP recuperados; canais SEED alinhados.
- Treino em 02/11/2026, das 10:45:25 às 12:54:50 (America/Fortaleza): 2 h 09 min 25 s. A estimativa preliminar de 8–24 h foi conservadora e não corresponde à duração medida.
- O treino terminou antes desta retomada; previsões e avaliação foram executadas nesta retomada, após conferir o congelamento.

## Métrica principal

Acurácia balanceada por janela, calculada por participante e depois promediada entre pessoas do mesmo banco. Valores em porcentagem. RF/MLP: média ± desvio-padrão amostral das cinco sementes finais; demais modelos: uma execução. O desvio entre sementes não mede a incerteza entre pessoas.

### Teste DEAP

| Modelo | DEAP completo | SEED completo | Mistura completa | DEAP igual | SEED igual | Mistura igual |
|---|---:|---:|---:|---:|---:|---:|
| Majoritário | 50,00 | 50,00 | 50,00 | 50,00 | 50,00 | 50,00 |
| Logística | 50,45 | 50,69 | 50,41 | 50,45 | 50,87 | 50,54 |
| SVM linear | 50,59 | 50,76 | 50,57 | 50,59 | 51,18 | 50,78 |
| Random Forest | 48,65 ± 0,33 | 51,13 ± 0,27 | 49,52 ± 0,12 | 48,51 ± 0,31 | 50,55 ± 0,34 | 49,77 ± 0,18 |
| MLP | 50,33 ± 0,50 | 51,11 ± 0,36 | 50,99 ± 0,34 | 50,49 ± 0,21 | 51,56 ± 0,64 | 50,89 ± 0,48 |

### Teste SEED

| Modelo | DEAP completo | SEED completo | Mistura completa | DEAP igual | SEED igual | Mistura igual |
|---|---:|---:|---:|---:|---:|---:|
| Majoritário | 50,00 | 50,00 | 50,00 | 50,00 | 50,00 | 50,00 |
| Logística | 54,32 | 63,01 | 58,29 | 54,32 | 63,15 | 57,57 |
| SVM linear | 54,15 | 62,45 | 57,84 | 54,16 | 62,25 | 57,25 |
| Random Forest | 51,70 ± 0,46 | 64,11 ± 0,06 | 63,59 ± 0,05 | 51,17 ± 0,38 | 64,10 ± 0,03 | 63,31 ± 0,15 |
| MLP | 54,18 ± 0,36 | 64,97 ± 0,43 | 63,38 ± 1,19 | 54,57 ± 0,61 | 64,25 ± 0,39 | 62,93 ± 0,80 |

## Contrastes pareados da mistura

Diferenças em pontos percentuais da métrica principal. Intervalos descritivos de percentis 2,5/97,5 do bootstrap pareado de pessoas (10.000 reamostragens), após média das sementes dentro de pessoa. Não são testes de significância.

| Teste | Modelo | Contraste | Diferença (pp) | Intervalo descritivo (pp) | Pessoas |
|---|---|---|---:|---:|---:|
| DEAP | Logística | mixed_full minus deap_full | -0,04 | [-2,29; 1,68] | 6 |
| DEAP | Logística | mixed_full minus seed_full | -0,28 | [-2,72; 1,80] | 6 |
| DEAP | Logística | mixed_equal minus deap_equal | 0,09 | [-1,30; 1,54] | 6 |
| DEAP | Logística | mixed_equal minus seed_equal | -0,33 | [-2,46; 1,56] | 6 |
| SEED | Logística | mixed_full minus deap_full | 3,97 | [1,45; 8,38] | 3 |
| SEED | Logística | mixed_full minus seed_full | -4,72 | [-9,28; -0,88] | 3 |
| SEED | Logística | mixed_equal minus deap_equal | 3,25 | [1,18; 7,26] | 3 |
| SEED | Logística | mixed_equal minus seed_equal | -5,58 | [-10,71; -0,85] | 3 |
| DEAP | SVM linear | mixed_full minus deap_full | -0,02 | [-2,61; 2,26] | 6 |
| DEAP | SVM linear | mixed_full minus seed_full | -0,19 | [-2,47; 2,08] | 6 |
| DEAP | SVM linear | mixed_equal minus deap_equal | 0,19 | [-1,36; 1,98] | 6 |
| DEAP | SVM linear | mixed_equal minus seed_equal | -0,40 | [-2,77; 1,89] | 6 |
| SEED | SVM linear | mixed_full minus deap_full | 3,69 | [1,25; 8,21] | 3 |
| SEED | SVM linear | mixed_full minus seed_full | -4,61 | [-8,73; -0,84] | 3 |
| SEED | SVM linear | mixed_equal minus deap_equal | 3,09 | [0,85; 7,49] | 3 |
| SEED | SVM linear | mixed_equal minus seed_equal | -5,00 | [-9,52; -0,88] | 3 |
| DEAP | Random Forest | mixed_full minus deap_full | 0,87 | [0,05; 1,71] | 6 |
| DEAP | Random Forest | mixed_full minus seed_full | -1,60 | [-3,27; -0,12] | 6 |
| DEAP | Random Forest | mixed_equal minus deap_equal | 1,27 | [0,23; 2,43] | 6 |
| DEAP | Random Forest | mixed_equal minus seed_equal | -0,78 | [-2,66; 0,96] | 6 |
| SEED | Random Forest | mixed_full minus deap_full | 11,89 | [4,68; 25,16] | 3 |
| SEED | Random Forest | mixed_full minus seed_full | -0,52 | [-1,01; 0,14] | 3 |
| SEED | Random Forest | mixed_equal minus deap_equal | 12,14 | [5,35; 25,18] | 3 |
| SEED | Random Forest | mixed_equal minus seed_equal | -0,79 | [-1,42; -0,08] | 3 |
| DEAP | MLP | mixed_full minus deap_full | 0,66 | [-0,17; 1,50] | 6 |
| DEAP | MLP | mixed_full minus seed_full | -0,12 | [-1,08; 0,84] | 6 |
| DEAP | MLP | mixed_equal minus deap_equal | 0,39 | [-0,39; 1,21] | 6 |
| DEAP | MLP | mixed_equal minus seed_equal | -0,67 | [-1,57; 0,45] | 6 |
| SEED | MLP | mixed_full minus deap_full | 9,20 | [3,08; 19,74] | 3 |
| SEED | MLP | mixed_full minus seed_full | -1,58 | [-2,49; -0,35] | 3 |
| SEED | MLP | mixed_equal minus deap_equal | 8,37 | [1,76; 18,02] | 3 |
| SEED | MLP | mixed_equal minus seed_equal | -1,32 | [-3,06; 0,36] | 3 |

## Interpretação para o TCC

- SEED: MLP treinado somente em SEED completo atingiu 64,97% ± 0,43 pp, versus 63,38% ± 1,19 pp na mistura completa. O contraste pareado é −1,58 pp; pequenas diferenças de arredondamento podem aparecer ao subtrair médias já arredondadas.
- Random Forest ficou mais próximo: 64,11% com SEED completo versus 63,59% com mistura completa (−0,52 pp); seu intervalo descritivo inclui zero. Não afirmar superioridade estatística do treino isolado.
- Com volume igual, a mistura também ficou abaixo de SEED isolado em todas as famílias no teste SEED. Assim, o controle não revelou um benefício consistente da composição mista que estivesse oculto pelo número de janelas.
- DEAP: médias dos modelos aprendidos entre 48,51% e 51,56% nas condições avaliadas. O maior valor observado é apenas descritivo; o teste não deve selecionar configuração, semente ou nova variante.
- O baseline majoritário tem 50% de balanceada em todas as condições. Acurácia simples pode ser maior por desbalanceamento; consultar as métricas secundárias sem substituir a métrica principal.

## Limitações

Um único split, seis participantes DEAP e três SEED no teste. Os dados já tinham sido explorados em diagnósticos anteriores; este teste não é validação externa historicamente inédita. Janelas sobrepostas não são observações independentes. Bootstrap de três pessoas SEED tem alcance muito limitado e estímulos compartilhados introduzem dependência. Igualar janelas não iguala pessoas, trials, duração ou diversidade. Os bancos diferem em aquisição e definição dos labels. Seleção usa validação supervisionada de ambos os bancos em todas as condições; esta rodada não é UDA sem labels do outro domínio. Não comparar diretamente estes resultados por janela e sem calibração a diagnósticos por trial ou com calibração.

## Arquivos

- `diagnostics/main-comparison-v2/results.json`: resultados completos por execução, participante, matrizes de confusão, recalls, acurácia, balanceada e macro-F1; resumos e contrastes.
- `diagnostics/main-comparison-v2/run-metrics.csv`: métricas agregadas por banco para cada execução, com média de BA por participante.
- `diagnostics/main-comparison-v2/participant-metrics.csv`: métricas por pessoa e semente.
- `diagnostics/main-comparison-v2/metric-summary.csv`: médias e desvios entre sementes das métricas secundárias e principal; identifica a agregação.
- Locks de desenho, modelos e previsões preservados.
