# Rede pequena com e sem Deep CORAL — reunião de 09/11/2026

Rodada exploratória concluída em 07/11/2026: 304 ajustes, 48 modelos finais e 59.6 minutos somados nos ajustes. FRA é a base francesa; GER, a alemã. Todos os resultados anteriores foram preservados.

Métrica principal: acurácia balanceada, a média da taxa de acerto das três emoções. Primeiro fazemos a média das três inicializações aleatórias dentro de cada pessoa; depois a média das oito pessoas da base. A referência de classificação pela classe majoritária é 33,33%.

## Resultado principal

Nesta grade, não houve evidência clara de melhoria com Deep CORAL. Três das quatro diferenças médias foram negativas; a única positiva foi de aproximadamente 0,12 ponto percentual no teste alemão com todos os trechos. Os quatro intervalos descritivos das diferenças incluem zero. Isso não demonstra equivalência entre métodos nem descarta outras intensidades de alinhamento: descreve esta extensão e sua grade pré-fixada.

O alinhamento teve diferença média positiva em 1 das quatro combinações de base de teste e controle de volume. A leitura deve considerar a magnitude, os intervalos e as diferenças por pessoa descritos abaixo; não basta contar médias positivas.

- Teste FRA, Todos os trechos: sem alinhamento 46,98%; com Deep CORAL 46,60%; diferença -0,38 pontos percentuais (intervalo descritivo de 95% [-1,77; 0,90]); melhoraram 3/8 pessoas e pioraram 5/8.
- Teste FRA, Volume igual: sem alinhamento 47,12%; com Deep CORAL 47,10%; diferença -0,02 pontos percentuais (intervalo descritivo de 95% [-0,89; 0,97]); melhoraram 4/8 pessoas e pioraram 4/8.
- Teste GER, Todos os trechos: sem alinhamento 43,48%; com Deep CORAL 43,60%; diferença 0,12 pontos percentuais (intervalo descritivo de 95% [-1,13; 1,43]); melhoraram 4/8 pessoas e pioraram 4/8.
- Teste GER, Volume igual: sem alinhamento 43,70%; com Deep CORAL 42,93%; diferença -0,77 pontos percentuais (intervalo descritivo de 95% [-2,05; 0,15]); melhoraram 2/8 pessoas e pioraram 6/8.

Como referência adicional, a regressão logística selecionada anteriormente, sem novo ajuste, obteve na mistura: FRA 47,42% e GER 45,54% com todos os trechos; FRA 44,49% e GER 43,14% com volume igual.

## O que mudou e o que permaneceu

Mesma rede 310→64→3, mesmas amostras de entropia diferencial em janelas de 1 segundo, divisões externas e internas por participante, padronização somente no treino, pesos de classe, embaralhamento e inicializações. A comparação primária usa apenas as misturas, porque alinhar FRA com GER exige dados de ambas. As condições isoladas e a regressão permanecem como referências anteriores, sem dados adicionais.

Deep CORAL significa alinhamento de correlações em redes profundas. Acrescentamos à perda de classificação a diferença entre as covariâncias das 64 ativações internas francesas e alemãs, após a ativação e antes do descarte aleatório. Somente pessoas de treino contribuem ao alinhamento. Referência: Sun e Saenko (2016), https://arxiv.org/html/1607.01719v1, equações 1–3 e 6.

Ambas as bases fornecem rótulos para a classificação. Esta é uma mistura supervisionada com regularização por alinhamento, e não uma reprodução da adaptação não supervisionada do artigo original.

## Seleção e controles

Até 30 épocas, Adam com taxa 0,001, lotes de 512, descarte aleatório de 30%. Dois níveis de penalização dos pesos (0,01 e 0,001). Intensidade de alinhamento: zero no controle e 0,1; 1; 10 no braço Deep CORAL. Duas divisões internas por pessoa e inicializações 8/18 escolhem uma configuração e época por braço; reajustes finais com inicializações 8/18/28. A validação dá peso igual às duas bases e às pessoas. Todas as previsões foram congeladas antes das métricas, após o congelamento de todos os modelos.

O braço com alinhamento pesquisou seis configurações, contra duas no controle. Essa diferença de orçamento pode favorecer sua seleção; o arquivo fixed-lambda-validation.json permite inspecionar a validação por intensidade fixa, sem escolher novos modelos pelo teste.

## Verificação

Auditoria independente aprovada: 304 ajustes, 16 escolhas reconstruídas, 48 previsões reproduzidas, 192 métricas individuais novas recalculadas e 3319 arquivos anteriores preservados. Os 88 ajustes do controle reproduziram a rodada anterior; 88 tiveram pesos idênticos bit a bit. Escalas, classes e separação entre treino, validação e teste foram conferidas.

## Limites

Extensão motivada por resultados de teste já conhecidos; somente oito pessoas por base; filmes não reservados entre pessoas; receita de características parcialmente desconhecida. Intervalos obtidos por reamostragem pareada de pessoas são descritivos e não ajustam todas as comparações ou a dependência entre treinos. Igualar covariâncias não garante preservar informação de emoção. Não atribuir diferenças a cultura ou idioma como causas isoladas. Não houve expansão da grade pelo teste.

Na última época dos modelos finais com alinhamento, a parcela CORAL ponderada correspondeu entre 0.003% e 1.214% da perda de classificação média por lote. Essa relação ajuda a contextualizar a intensidade testada, mas não mede diretamente a contribuição dos gradientes. Um resultado negativo nesta grade não elimina outras intensidades, camadas ou métodos de alinhamento.
