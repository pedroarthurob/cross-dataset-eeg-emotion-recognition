# Complemento de interpretação: treino versus pessoas reservadas

07/11/2026. Análise descritiva posterior à rodada FRA–GER de regressão logística.
Não foi realizado novo treinamento ou alterado o experimento congelado.

## Achado

A acurácia balanceada, que dá peso igual às três classes, apresenta grande
diferença entre pessoas usadas no ajuste e pessoas reservadas para avaliação:

- Somente FRA: **99,36% no treino**, contra **41,67% no teste**.
- Somente GER: **99,71% no treino**, contra **39,97% no teste**.
- Mistura, olhando FRA: **87,52% no treino**, contra **41,00% no teste**.
- Mistura, olhando GER: **87,47% no treino**, contra **38,63% no teste**.

Todos esses números se referem ao regime completo. Treino: média da acurácia
balanceada das pessoas de treino dentro da base em cada divisão e depois média
das quatro divisões. Teste: média das oito pessoas da base, cada uma avaliada uma
vez com modelo que não a utilizou no ajuste. As pessoas de treino reaparecem em
divisões diferentes; esses scores não são validações independentes.

Foram carregados os 12 modelos já concluídos do regime completo, junto de seus
padronizadores e índices originais de treino. Somente previsões foram calculadas
nos índices já usados no ajuste; não houve fit, seleção ou mudança de parâmetros.
A comparação usa exatamente a métrica principal anterior. Não foram reabertos
os resultados dos experimentos DEAP–SEED nem modificadas suas conclusões.

## O que podemos e o que não podemos inferir

O modelo consegue ajustar as pessoas conhecidas muito melhor do que consegue
prever pessoas diferentes. Isso é compatível com sobreajuste e diferenças de
distribuição entre pessoas. Não demonstra a causa exata e não permite dizer que
aprendeu exclusivamente identidade, artefatos ou relações emocionais verdadeiras.
Trechos consecutivos/suavizados compartilham informação; dezenas de milhares
de trechos não equivalem a milhares de pessoas ou exemplos independentes.

Os 24 ajustes formais convergiram. Portanto, não há evidência de que simplesmente
deixar a mesma regressão treinar mais vá resolver a diferença. A dificuldade não
parece ser apenas a incapacidade do modelo de ajustar os exemplos de treinamento.

A mistura torna o ajuste de treinamento menos perfeito, mas não elimina o grande
afastamento para pessoas novas. Esse contraste não é uma prova causal de
incompatibilidade entre bases. A investigação de extração e procedência continua
limitada pela ausência da receita completa das características fornecidas.

## Implicação para uma rede neural

Uma rede pequena pode aprender relações não lineares e ser um comparador útil.
Entretanto, aumentar capacidade também pode facilitar sobreajuste. O resultado
de treino já próximo de 100% nos modelos isolados enfraquece a justificativa de
adicionar uma rede apenas porque a regressão seria simples demais para aprender.

Para a reunião de 09/11, este diagnóstico é um resultado concreto a discutir.
Uma ampliação futura deve declarar nova hipótese: se regularização ou uma rede
pequena melhora generalização entre pessoas. Eventual escolha de regularização,
época ou arquitetura precisa de participantes de validação dentro do treino,
mantendo pessoas externas fora da seleção; a comparação atual permanece intacta.
Como os resultados atuais já foram examinados, essa extensão será exploratória,
sem alegação de um novo teste externo historicamente inédito.

Registros: `diagnostics/fra-ger-interpretation-20261107/inspect_saved_models.py`
e `training-vs-heldout.json`. Esse diretório é local e ignorado pelo Git.
Os números de treino não eram uma análise predefinida da rodada original;
esta nota identifica explicitamente seu caráter posterior e descritivo.
