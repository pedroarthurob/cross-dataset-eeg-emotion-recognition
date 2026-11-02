# Preparação da primeira tentativa de reprodução

> **Atualização de 24/10/2026:** os rótulos DEAP foram recuperados em uma
> versão separada. Para a próxima execução, seguir o [guia de recuperação](deap-recovery.md)
> e usar `--deap-recovery data/DEAP/recovered-labels-v1` com um novo diretório.
> Os comandos e resultados históricos abaixo foram preservados como registro
> da preparação original; sem a opção de recuperação eles usam os rótulos antigos.

Estado em 18/10/2026: as primeiras execuções completas nas duas direções foram
concluídas na GPU, após liberação do usuário. Acurácia com PC-TTA: 32,05%
(SEED → DEAP) e 49,17% (DEAP → SEED). As execuções funcionaram, mas não
reproduziram o desempenho de referência. Configurações, resultados e limites:
[SEED → DEAP](reproduction-results.md) e [DEAP → SEED](reproduction-deap-to-seed.md).
Uma [auditoria posterior](audit-20261018.md) identificou divergência dos rótulos
DEAP em relação a metadados externos, efeitos de BatchNorm, ordem dos canais
e uma falha na entrada de PC-TTA SEED. Consulte-a antes de interpretar ou
repetir os primeiros resultados.

## Referência e objetivo

A auditoria usa o [manuscrito aberto dos autores, arXiv v1](https://arxiv.org/html/2411.12852v1),
associado ao DOI [10.1016/j.compbiomed.2024.109394](https://doi.org/10.1016/j.compbiomed.2024.109394),
e o [código publicado](https://github.com/RyersonMultimediaLab/EmotionRecognitionUDA).
O texto completo da versão do editor não foi verificado; não presumimos que
todo detalhe do manuscrito seja idêntico à versão final.

A primeira execução proposta é SEED → DEAP: treinamento com rótulos SEED,
adaptação com DEAP sem seus rótulos e avaliação no DEAP. Não há mescla dos dois
datasets como uma única coleção supervisionada. O protocolo é transdutivo:
as janelas alvo observadas sem rótulos na adaptação também são avaliadas.

O resultado de referência do manuscrito para essa direção é 59,68%. O fluxo
inverso tem referência de 67,44%. Esses números são referências para comparação,
não uma garantia ou um objetivo para ajustar parâmetros sobre os rótulos alvo.

## Divergências que impedem afirmar reprodução estrita

| Questão | Evidência e tratamento |
|---|---|
| Quantidade SEED | O texto informa 99.630 janelas binárias; temos 102.600. Os rótulos locais do participante 1 coincidem exatamente com o pequeno artefato publicado pelos autores. Não descartamos dados para forçar a contagem. |
| Atualização de C2 | O Algoritmo 1 descreve atualizar os dois classificadores; o código atualiza G/C1 na adaptação. O padrão `original` preserva o código; `both` é uma execução separada, identificada na configuração. |
| Espectro | O código aplica Hann de dois segundos e FFT com `n=fs`, truncando o sinal usado na FFT. Preservamos essa definição para comparar com a implementação. Uma definição espectral diferente exigiria outro pré-processamento e outro experimento. |
| Discrepância no pré-treino | A implementação usa diferença absoluta média entre softmax; o texto descreve distância Euclidiana. A fórmula do código foi preservada. |
| Estatísticas | O código inspeciona o primeiro terço dos lotes e usa previsões corretas nas estatísticas. Não o apresentamos como uma implementação literal das médias descritas no texto. |
| Valências DEAP | Há valores abaixo do mínimo nominal 1 nos próprios arquivos de origem usados localmente. Todos os rótulos de saída conferem com esses arquivos; mantemos o corte 4,5 e não alteramos os valores. A identidade com a distribuição oficial não é certificada pela conferência local. |

Assim, a execução preparada é uma **tentativa de reprodução da implementação
publicada, com correções de execução e divergências documentadas**. Alterar
somente C2 não resolve todas as diferenças entre texto e implementação.

## 1. Conferir sem iniciar treinamento

Na raiz do repositório:

```bash
.venv/bin/python reproduce.py --report diagnostics/paper-audit/preflight.json
```

Este comando verifica os quatro arquivos de cada participante, formatos, valores
das características, normalização e correspondência dos rótulos com os dados
originais. Registra SHA-256 das características/rótulos e tamanho/data dos sinais
originais de saída. Estes últimos não recebem hash completo, para evitar uma
leitura adicional de aproximadamente 10 GB na conferência.

O resultado local foi: 32 participantes DEAP, 74.240 janelas; 15 participantes
SEED, 102.600 janelas binárias. Os rótulos de todos os participantes conferiram
com os arquivos de origem. As dependências fixadas, incluindo matplotlib e
seaborn, estão instaladas.

Para exigir contagens iguais às do texto:

```bash
.venv/bin/python reproduce.py --strict-paper-counts
```

Esse comando termina com código 2 por causa da diferença SEED. Isso não será
resolvido por exclusão arbitrária de janelas.

## 2. Liberar a máquina

Quando estiver pronto para a execução, feche outros treinamentos e aplicações
que disputem CPU, RAM ou GPU. Mantenha o terminal/WSL funcionando, o notebook na
tomada e evite suspensão. Não é necessário enviar datasets ou modelos para um
serviço externo. Nada será iniciado automaticamente enquanto você não avisar.

Antes do experimento longo, faremos a verificação curta de equivalência na GPU:

```bash
.venv/bin/python -m unittest discover -s tests -p test_transfer_evaluation.py -v
```

Nos testes feitos durante a preparação, as verificações GPU ficaram puladas
pelo isolamento; os testes numéricos CPU e de orquestração passaram. A duração
e o pico de memória do experimento completo ainda não foram medidos.

## 3. Iniciar a primeira execução, somente após liberar

```bash
.venv/bin/python -u reproduce.py --start \
  --direction seed-to-deap \
  --adapt-classifiers original \
  --run-dir diagnostics/reproduction/seed-to-deap-original-seed8
```

São usados todos os participantes e os orçamentos do código dos autores:
20 épocas de pré-treino, 10 de agrupamento, até cinco rodadas de seleção e 10
épocas de adaptação por rodada. Batch size 64, Adam, taxa 0,001 e weight decay
0,0005. A semente registrada é 8. A ordem de embaralhamento segue o código
existente, que também usa 8.

O modo completo preserva as funções de perda da implementação. Os cuidados
adicionados incluem classes vazias, lotes parciais, perdas/gradientes finitos,
checkpoints e avaliação PC-TTA com alinhamento dos exemplos selecionados pelos
dois filtros. O limiar de confiança continua 0,99; a entropia usa base 2 e
limiar 0,9, conforme a implementação.

Para investigar a atualização de C2 descrita no algoritmo, usar **outro diretório**
e `--adapt-classifiers both`. Essa opção fica identificada nos resultados e não
é silenciosamente misturada com a execução `original`.

## 4. Acompanhar e interromper

Em outro terminal:

```bash
tail -f diagnostics/reproduction/seed-to-deap-original-seed8/progress.jsonl
```

O arquivo aparece depois da preparação dos dados/modelos. Também podemos
acompanhar a GPU com `nvidia-smi`. Os registros mostram fase, passos, perdas,
seleção, checkpoints e avaliação por participante.

`Ctrl+C` interrompe a execução. O último checkpoint concluído permanece válido.
Uma interrupção no meio de uma época perde os passos daquela época, que serão
refeitos; não perde todas as épocas anteriores. Se interromper o cálculo das
estatísticas, ele será refeito a partir do último agrupamento salvo.

## 5. Retomar

```bash
.venv/bin/python -u reproduce.py --start --resume \
  --direction seed-to-deap \
  --adapt-classifiers original \
  --run-dir diagnostics/reproduction/seed-to-deap-original-seed8
```

O checkpoint inclui modelos, otimizadores, geradores aleatórios, centros,
rodada, época, seleção corrente, dados restantes e os centros fixos usados na
seleção. Código, configuração e manifesto dos dados são conferidos antes da
retomada. Retomar com código alterado é bloqueado.

A retomada foi testada em CPU com dados artificiais após interrupções nas três
fases, produzindo parâmetros iguais à execução contínua. Isso ainda não é uma
verificação numérica da retomada na GPU. Uma interrupção na avaliação reinicia
a avaliação com o modelo e estado aleatório salvos, sem refazer o treinamento.

## 6. Resultados e segunda direção

O diretório guarda `preflight.json`, `config.json`, `source/`,
`preprocessing-source/`, `latest.pt`, `progress.jsonl` e, ao concluir,
`results.json`. As cópias do pré-processamento preservam a versão experimental
usada nos dados sem colocá-la no histórico Git. Os artefatos continuam locais.

A avaliação registra acurácia, acurácia balanceada, F1 e matriz de confusão,
com e sem PC-TTA, incluindo todos os exemplos da classe alvo e os lotes finais
incompletos. O número de exemplos que realmente receberam aumento também é
registrado. Rótulos alvo são consultados apenas para pontuar as previsões.

Depois de analisar a primeira execução, a inversa pode ser iniciada com
`--direction deap-to-seed` e um diretório próprio. A avaliação SEED nessa direção
é uma extensão necessária: o bloco de inferência publicado era fixo para DEAP.
A exclusão dos neutros e o alinhamento das janelas dessa extensão têm testes
CPU e a execução completa foi realizada na GPU. A auditoria posterior mostrou
que a entrada de PC-TTA SEED precisa receber o filtro contínuo usado no treino.
O padrão atual usa `--seed-tta-input filtered`: filtra o ensaio inteiro e
guarda janelas em `filtered-seed-signals/` no novo experimento antes de avaliar.
`--seed-tta-input legacy` preserva a entrada bruta histórica para comparações.
`audit_seed_tta.py` faz a reavaliação pareada dos mesmos pesos com as duas
entradas, em arquivos separados. As métricas sem PC-TTA não são afetadas.

Não vamos juntar resultados dessas duas direções, das opções de C2 ou de
sementes distintas como se fossem um único experimento. A otimização do
pré-processamento permanece fora dos commits até uma decisão específica.
