# Controle de protótipos diferenciáveis — 25/10/2026

## Conclusão

O controle terminou com código de saída zero. Com PC-TTA obteve **51,20% de
acurácia e 51,30% de balanceada**. Sem TTA: 51,20% e 51,30%, respectivamente.
O controle alinhado anterior, sem TTA, tinha 52,61% e 52,44%: a variante
perdeu aproximadamente 1,41 ponto de acurácia e 1,14 de balanceada.
Tornar as três perdas diferenciáveis desta maneira não resolveu a transferência.
Este resultado não prova que toda formulação diferenciável falhará, mas não
justifica promover esta variante a padrão.

O segundo controle foi cancelado **antes de iniciar treinamento**, após a
descoberta de que o carregador histórico dos autores selecionava negativo e
neutro no SEED, combinação que explica exatamente as contagens do artigo.
Foi priorizado o controle dessa discrepância histórica. A decisão e seu
horário estão no plano do controle cancelado; nenhum resultado dele foi omitido.

## Hipótese e protocolo

Os controles anteriores não reproduziram o desempenho publicado. A auditoria
do bloco real de perdas mostrou que separação de centros da origem, separação
do alvo e alinhamento entre centros não propagavam gradientes para a rede.
Este experimento pergunta se substituí-los por protótipos diferenciáveis do
lote atual melhora a transferência. É uma interpretação experimental do
método, não a reprodução literal do código dos autores.

Foi fixado antes de observar o resultado: DEAP → SEED, canais alinhados,
semente 8, atualização de classificadores `original`, 20 épocas de pré-treino,
10 de agrupamento e até 5 rodadas de 10 épocas de adaptação, lote 64 e demais
hiperparâmetros preservados. O comparador é o controle alinhado anterior:
52,61% de acurácia e 52,44% de balanceada sem TTA.

Somente três termos na fase de adaptação mudam. Cada centro é a média das
características de uma classe presente no lote. A origem usa seus rótulos;
o alvo usa apenas pseudo-rótulos aprovados pelos filtros publicados. Separação
exige as duas classes presentes; alinhamento exige a classe nos dois domínios.
Não são inventados centros para classes ausentes. A margem 50 e os pesos 0,1,
0,1 e 0,5 são preservados. Compactação e centro combinado permanecem iguais.

Os rótulos alvo servem somente à avaliação. Não se escolhem época, limiar,
margem ou semente a partir da acurácia alvo. O resultado de uma semente será
tratado como evidência exploratória, não como ganho robusto ou reprodução
concluída. O escore na origem inteira é reavaliação de treino, não validação
em participantes reservados.

## Preservação e execução

O algoritmo padrão não foi alterado. O código da variante está congelado em
`diagnostics/prototype-control-20261025-v2/code/`, com hashes e comando em
`plan.json`. A cópia aponta para os datasets existentes e usa o cache SEED
filtrado já validado. A recuperação DEAP continua sendo conferida contra a
raiz real do repositório, inclusive seus arquivos originais.

Uma tentativa anterior em `diagnostics/prototype-control-20261025/` foi
bloqueada antes de iniciar treinamento: o verificador detectou que o link de
dados saía da pasta da cópia de código. A segunda tentativa passa explicitamente
a raiz real ao verificador, sem relaxar sua proteção nem alterar os dados.

Arquivos versionáveis:

- `experiments/reproduction_audit_20261025/prototype_losses.py`: termos novos.
- `experiments/reproduction_audit_20261025/run_prototype_control.py`: montagem
  da cópia isolada e execução do orçamento fixo.
- `tests/test_experimental_prototype_losses.py`: direção dos gradientes,
  ausência de classes e estabilidade com centros coincidentes.

Os quatro testes novos e os 42 anteriores passaram. Checkpoints e avaliações
por fase ficam em `diagnostics/reproduction/prototype-control-20261025-v2/`;
o log fica em `diagnostics/prototype-control-20261025-v2/training.log`.

Antes de observar os resultados finais, foi definido um segundo controle:
mesmos protótipos, atualizando ambos os classificadores. Ele usa a mesma cópia
de código e tem plano em `diagnostics/prototype-both-control-20261025/plan.json`.
Seu comparador direto é `investigation-20261025-both-aligned`, que obteve
52,37% de acurácia e 52,03% de balanceada sem TTA. A comparação entre os dois
novos controles mede a interação entre os ajustes; não é busca de limiares.

## Diagnósticos complementares somente na origem

PSD e DE foram comparados usando regressão logística com configuração fixa,
padronização ajustada somente no treino e seis participantes reservados por
divisão. As três divisões foram definidas pelas sementes 8, 18 e 28.
Não foi utilizado o SEED. As médias de balanceada por pessoa foram:

- Divisão 8: PSD 50,41%; DE 49,84%.
- Divisão 18: PSD 51,60%; DE 50,43%.
- Divisão 28: PSD 49,58%; DE 50,34%.

Embora alguns agregados por janela sejam maiores, a separação dentro de cada
pessoa permanece fraca. Trocar PSD por DE não apresentou ganho consistente.
Isso é um diagnóstico com modelo linear, não prova de que nenhuma rede possa
aprender essas representações.

Outro teste reservou dez vídeos inteiros em cada um dos 32 participantes,
usando os outros trinta para treinar uma regressão logística individual.
Nenhuma janela sobreposta atravessa treino e teste. A balanceada média foi
53,91% por janela e 59,51% ao votar por vídeo. O resultado sugere informação
aproveitável nesse protocolo, mas não mede participantes novos nem transferência
entre datasets. A votação usa uma unidade de avaliação diferente do artigo;
não deve ser apresentada como ganho na reprodução.

Scripts: `audit_source_representation.py` e `audit_within_subject_trials.py`,
na pasta versionável desta investigação. Resultados, divisões e previsões
ficam em `source-representation/` e `within-subject-trials/` no diretório do
primeiro controle. São verificações exploratórias; não serviram para mudar
os hiperparâmetros dos treinamentos em andamento.
