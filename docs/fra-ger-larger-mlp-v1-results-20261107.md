# Rede maior FRA/GER — reunião de 09/11/2026

Rodada exploratória concluída, preservando os experimentos anteriores. Métrica principal: acurácia balanceada, a média da taxa de acerto de cada uma das três emoções, calculada por pessoa. Primeiro fazemos a média das três sementes da rede para cada pessoa; depois a média das oito pessoas de cada base. Referência de classe majoritária: 33,33%. FRA significa base francesa; GER, base alemã.

## Leitura principal

A rede maior não trouxe ganho consistente: superou a rede pequena em 3 das 12 combinações de treinamento e base de teste, e ficou abaixo dela nas quatro comparações com mistura. Com todos os trechos, a mistura da rede maior ficou em 46,77% no teste francês e 42,76% no alemão; a rede pequena havia obtido 46,98% e 43,48%, e a regressão selecionada, 47,42% e 45,54%. Com volume igual, a rede maior ficou em 47,08% e 43,12%, contra 47,12% e 43,70% da pequena. O benefício da mistura em relação ao treino francês sozinho reapareceu; no teste alemão, os intervalos descritivos das diferenças incluem zero. A conclusão prática é manter os modelos anteriores como referências: aumentar capacidade e tempo não resolveu a generalização. Esses números são descritivos desta extensão exploratória, sem declarar equivalência entre modelos.


## Protocolo

Rede 310→128→64→3, 48.259 parâmetros, até 60 épocas. Dois níveis de penalização dos pesos (0,01 e 0,001). Duas divisões internas por pessoa e sementes 8/18 para escolher penalização e época; sementes 8/18/28 no reajuste final. Quatro divisões externas, cada pessoa em teste uma vez. Padronização e pesos das classes calculados somente no treino efetivo. Mesmos dados, divisões e amostras da rodada anterior. Referências de regressão e rede pequena reutilizadas com hashes, sem novo ajuste.

A escolha interna dá peso igual às duas bases, inclusive quando o treinamento usa somente uma delas. Isso pressupõe acesso aos rótulos das pessoas de desenvolvimento das duas bases; não é transferência sem rótulos da base de destino.

## Resultados

**Teste FRA — Todos os trechos disponíveis.**

- Somente FRA: Regressão selecionada: 44,00%; Rede pequena (64): 42,40%; Rede maior (128–64): 41,65%.
- Somente GER: Regressão selecionada: 40,20%; Rede pequena (64): 43,05%; Rede maior (128–64): 43,50%.
- FRA + GER: Regressão selecionada: 47,42%; Rede pequena (64): 46,98%; Rede maior (128–64): 46,77%.

**Teste FRA — Mesmo total de trechos.**

- Somente FRA: Regressão selecionada: 44,35%; Rede pequena (64): 43,09%; Rede maior (128–64): 43,21%.
- Somente GER: Regressão selecionada: 40,22%; Rede pequena (64): 43,94%; Rede maior (128–64): 43,49%.
- FRA + GER: Regressão selecionada: 44,49%; Rede pequena (64): 47,12%; Rede maior (128–64): 47,08%.

**Teste GER — Todos os trechos disponíveis.**

- Somente FRA: Regressão selecionada: 39,19%; Rede pequena (64): 40,46%; Rede maior (128–64): 40,33%.
- Somente GER: Regressão selecionada: 40,80%; Rede pequena (64): 42,66%; Rede maior (128–64): 41,14%.
- FRA + GER: Regressão selecionada: 45,54%; Rede pequena (64): 43,48%; Rede maior (128–64): 42,76%.

**Teste GER — Mesmo total de trechos.**

- Somente FRA: Regressão selecionada: 39,14%; Rede pequena (64): 40,75%; Rede maior (128–64): 42,15%.
- Somente GER: Regressão selecionada: 40,81%; Rede pequena (64): 43,68%; Rede maior (128–64): 40,76%.
- FRA + GER: Regressão selecionada: 43,14%; Rede pequena (64): 43,70%; Rede maior (128–64): 43,12%.

## Comparações pareadas

- Rede maior, teste FRA, Todos os trechos disponíveis: mistura menos própria base 5,11 pontos percentuais; intervalo descritivo de 95% [1,23; 9,17]; 7/8 pessoas melhoraram e 1/8 pioraram.
- Rede maior, teste FRA, Mesmo total de trechos: mistura menos própria base 3,87 pontos percentuais; intervalo descritivo de 95% [0,65; 7,74]; 7/8 pessoas melhoraram e 1/8 pioraram.
- Rede maior, teste GER, Todos os trechos disponíveis: mistura menos própria base 1,61 pontos percentuais; intervalo descritivo de 95% [-2,77; 5,53]; 5/8 pessoas melhoraram e 3/8 pioraram.
- Rede maior, teste GER, Mesmo total de trechos: mistura menos própria base 2,35 pontos percentuais; intervalo descritivo de 95% [-1,89; 7,14]; 5/8 pessoas melhoraram e 3/8 pioraram.

## Aprendizado e custo

Foram concluídos 264 ajustes novos (192 de seleção e 72 finais). Soma do tempo registrado nos ajustes: 53.2 minutos. Esse total não inclui auditoria, relatórios ou tempo ocioso. Configurações escolhidas: {'0.01': 11, '0.001': 13}; épocas entre 1 e 57.

- FRA, fra_full: treino 98,84%, pessoas externas 41,65%.
- FRA, mixed_full: treino 89,31%, pessoas externas 46,77%.
- GER, ger_full: treino 93,32%, pessoas externas 41,14%.
- GER, mixed_full: treino 91,23%, pessoas externas 42,76%.

## Limites para apresentar

Aumentar a rede não garante melhoria fora das pessoas de treino. Ler as diferenças por pessoa junto com as médias: há somente oito participantes por base, e sementes não são novos participantes. Os intervalos usam reamostragem pareada de pessoas e são descritivos; não ajustam todas as comparações nem a dependência causada pelos treinos sobrepostos. Esta extensão foi motivada depois de observar testes anteriores, portanto não constitui confirmação em uma população nova. Mudaram arquitetura e limite de épocas juntos. A rodada é uma mistura supervisionada; não é reprodução do método de adaptação não supervisionada do artigo DEAP/SEED. A receita completa das características fornecidas permanece parcialmente desconhecida. O teste separa pessoas, mas não reserva filmes inéditos. Não atribuir diferenças a cultura ou idioma. Nenhuma grade adicional foi aberta com base no teste.

## Verificação

Verificação independente aprovada: 264 ajustes, 72 modelos finais, 24 escolhas de configuração/época, 72 previsões reproduzidas, métricas por participante, escalas ajustadas somente no treino, isolamento entre participantes e 2153 arquivos anteriores preservados. Modelos congelados antes das previsões e previsões congeladas antes de calcular resultados.
