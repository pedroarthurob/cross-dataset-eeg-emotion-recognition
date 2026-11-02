# DEAP: calibração individual em ordem temporal

Plano registrado antes dos ajustes em `diagnostics/temporal-controls-20261026/plan.json`.
Nenhum dado SEED é carregado. Rótulos DEAP reservados entram somente na
avaliação, sem seleção de configuração pelo teste.

## Execução

```bash
.venv/bin/python experiments/temporal_controls_20261026/test_protocol.py
.venv/bin/python -u experiments/temporal_controls_20261026/run.py
.venv/bin/python experiments/temporal_controls_20261026/summarize.py
```

O executor recusa diretório de saída existente. Sem retomada automática;
use outro OUT explícito para repetir, preservando a execução anterior.
Dados e resultados anteriores não são alterados.

## Ordem temporal e condições

Os blocos de características e labels recuperados estão na ordem de
`Experiment_id` (vídeo). A ordem temporal vem da coluna `Trial` do CSV
recuperado. A função `presentation_order` valida permutações completas dos
40 IDs e exige `Start_time` estritamente crescente nessa ordem. Reordena
somente cópias em memória, mantendo juntas as 58 janelas de cada trial.

O teste é fixo: apresentações 31–40. Calibrações comparadas:

- `first5`: apresentações 1–5;
- `first10`: 1–10;
- `first20`: 1–20;
- `first30`: 1–30;
- `recent10`: 21–30, controle de recência com a mesma quantidade de first10.

Os primeiros quatro conjuntos são aninhados; todo treino é anterior ao teste.
Aumentar o prefixo muda quantidade e proximidade temporal. O contraste recent10
versus first10 mantém quantidade, mas muda conteúdo/recência. Nenhum contraste
isola causalmente apenas tempo. Não é teste entre sessões ou dias.

PSD publicada e periodograma completo são ambos avaliados, sem seleção de
representação. Logística balanceada C=1, lbfgs, max_iter=2000, semente 8;
min–max por janela e StandardScaler ajustado somente na calibração. Sem busca
de hiperparâmetros, limiares ou épocas. Treino com uma classe usa previsão
constante dessa classe; o participante não é excluído. A maioria do treino
é baseline adicional, com empate resolvido para negativo.

## Controles circulares

Para cada pessoa/condição, sorteamos 19 pares distintos de deslocamentos
circulares não nulos: um para labels de calibração, outro para labels de teste.
Os mesmos pares são usados nas duas representações. Mantêm contagens de classe
e ordem circular dos rótulos dentro de cada partição. Cada label acompanha
as 58 janelas do trial. Não se deslocam sinais, não se misturam as partições
e não se compartilham janelas entre treino e teste.

Os pares de deslocamento são distintos, mas podem gerar configurações iguais
de labels quando há periodicidade ou classe única. Não equivalem a 19 amostras
independentes. O controle preserva parte da estrutura temporal, mas introduz
uma junção artificial circular. Sua validade inferencial exigiria hipóteses
de estacionariedade; reportamos apenas médias e percentis descritivos, sem
p-valores ou alegações confirmatórias de significância.

São 320 condições reais e 6.080 controles, incluindo previsões constantes nos
casos de classe única; não chamar todas as condições de ajustes logísticos.
Os modelos permutados são avaliados contra labels deslocados correspondentes.

## Avaliação e evidências

Acurácia, balanceada e macro-F1 por janela e por trial (média das probabilidades).
Médias dão peso igual às pessoas. BA é ausente se o teste tiver uma única
classe; a contagem elegível é reportada. Macro-F1 usa explicitamente as duas
classes. Nesta execução, todas as 32 pessoas possuem ambas as classes no teste.
Comparações de quantidade e recência são pareadas nos mesmos trials/pessoas.

Quatro testes cobrem ordem apresentação/vídeo, treino anterior ao teste,
preservação circular e tratamento de classe única. A consolidação recalcula
as métricas de todas as probabilidades, salvas em float64 para evitar a
ambiguidade de arredondamento encontrada na rodada anterior. Hashes de 129
arquivos de entrada são conferidos antes/depois. São preservados plano,
código, ambiente, rótulos/IDs, modelos, previsões e métricas por participante.

Janelas sobrepostas não são observações independentes. Mesmo trials distintos
compartilham contexto da sessão e estímulos; o teste já foi indiretamente
exposto às análises anteriores do projeto. Este é um diagnóstico exploratório
de calibração supervisionada individual, separado de UDA e da reprodução
do artigo. Resultados de divisão aleatória anterior não constituem comparação
pareada: os trials e o controle nulo eram diferentes.
