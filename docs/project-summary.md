# Resumo do projeto

Este TCC investiga reconhecimento de emoções em EEG com DEAP e SEED. A pergunta central é se treinar com os dois bancos juntos melhora o desempenho em participantes que não entraram no desenvolvimento.

## Percurso

O repositório dos autores foi adaptado para execução local e o ambiente foi documentado. Os rótulos da cópia DEAP obtida por um espelho foram recuperados e auditados contra a planilha de avaliações. Isso não autentica integralmente os sinais contra a distribuição oficial. A reprodução e os controles não recuperaram o desempenho publicado.

## Comparação principal

Foram comparados baseline majoritário, logística, SVM linear, Random Forest e MLP simples, diferentes da arquitetura original. Há seis condições: DEAP, SEED e mistura, usando todos os exemplos ou igualando o volume de janelas. O teste reservou seis pessoas DEAP e três SEED, com desenvolvimento nas demais 26 e 12 pessoas. Todas as condições usam validação supervisionada dos dois bancos; esta comparação não é adaptação sem rótulos do outro domínio.

Os 330 ajustes terminaram sem falhas. No teste SEED, MLP treinado só com SEED obteve 64,97% de acurácia balanceada média por pessoa, contra 63,38% com mistura completa. No teste DEAP, os modelos ficaram próximos de 50%. O controle de volume não mostrou benefício consistente da mistura no teste.

## Extensão exploratória

Outros 108 ajustes MLP usaram três novas partições das mesmas pessoas de desenvolvimento, mantendo o teste original excluído. Com volume igual, taxa 0,0003 e época 30 fixa, a mistura ganhou em média 1,12 ponto percentual sobre SEED isolado na validação SEED. O benefício foi pequeno e heterogêneo: seis pessoas melhoraram e seis pioraram. Não houve melhora consistente no DEAP.

As novas partições reutilizam as mesmas pessoas e não são testes independentes. Não há conclusão de significância ou de incompatibilidade causal dos datasets. Os relatórios vinculados no README registram métodos, resultados, limitações e os diagnósticos anteriores.
