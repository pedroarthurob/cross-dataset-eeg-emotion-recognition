# DEAP recuperado: nova tentativa de reprodução

Estado em 24/10/2026: **recuperação dos rótulos concluída e validada**.
As duas reproduções completas terminaram em 24/10/2026 e foram conferidas em
25/10/2026. Resultados e interpretação: [reprodução com DEAP recuperado](reproduction-recovered-results.md).
O objetivo continua sendo reproduzir o artigo antes dos experimentos de mesclagem.

## O que foi recuperado

A versão está em `data/DEAP/recovered-labels-v1/`:

- `participant_ratings.xls`: cópia exata da planilha auditada, preservada como fonte.
- `participant_ratings.csv`: exportação rastreável, ordenada por participante e identidade do vídeo.
- `trial-labels/labels_sub_XX.npy`: 40 × 4 avaliações por participante (valência, arousal, dominância, preferência).
- `labels_sub_XX.npy`: 2.320 × 1 valências por participante para o carregador existente.
- `manifest.json`: origem, hashes dos 160 arquivos originais e dos 66 arquivos produzidos, associação entre trials e janelas e mudanças por participante.

Os DATs e os quatro arquivos pré-processados de cada participante continuam intactos.
PSD, DE e sinais são reutilizados. Nenhum algoritmo, hiperparâmetro ou ajuste de
hardware foi modificado pela recuperação. Não há necessidade de refazer o
pré-processamento. Os rótulos históricos continuam disponíveis para reproduzir
as condições antigas, mas não são a versão recomendada para novas experiências.

A documentação da investigação e suas limitações está em
[Integridade do DEAP](deap-integrity-20261024.md). A reconstrução segue os
metadados auditados; não equivale à autenticação oficial integral dos sinais.

## Validação concluída

- 32 participantes, 1.280 trials e 74.240 janelas.
- 426 valências e 426 arousals corrigidos; dominância e preferência preservadas.
- 24.708 janelas mudam de classe; 46.864 positivas e 27.376 negativas.
- Todas as avaliações recuperadas estão entre 1 e 9.
- Nenhuma alteração em s01 local, que já correspondia à planilha.
- 160 hashes originais verificados antes/depois da geração.
- 2.560 comparações de janelas com os sinais confirmaram a correspondência.
- Testes unitários de recuperação, preflight e referência: 14 aprovados.
- Carregamento dos 32 participantes: os rótulos de treino e avaliação coincidem.
- Passagem pela preparação original e modelo de um lote real de 64 janelas na
  GPU: saída finita e válida; zero atualizações de pesos, sem medir acurácia.
- Preflight completo DEAP/SEED aprovado. O SEED continua com 102.600 janelas
  binárias, frente às 99.630 descritas no artigo.

Evidências locais: `diagnostics/deap-recovery-20261024/recovery.log`,
`preflight.json` e `loading-check.json`.

## Conferir a versão e preparar a execução

Na raiz do repositório, usando o ambiente Linux/WSL existente:

```bash
source .venv/bin/activate
python recover_deap.py --verify
python reproduce.py \
  --deap-recovery data/DEAP/recovered-labels-v1 \
  --report diagnostics/deap-recovery-20261024/preflight.json
```

Esses comandos não treinam. O segundo confirma os hashes da versão recuperada e
dos originais, valida os dois datasets e registra a referência efetiva.
O campo `datasets` do relatório descreve os arquivos históricos preservados;
`deap_recovery` e `deap_label_reference` identificam os rótulos usados na
nova execução. A contagem de valências históricas abaixo de 1 não descreve
os rótulos recuperados.

Para exigir igualdade literal das contagens, adicionar `--strict-paper-counts`.
Esse modo continuará bloqueando a execução pela diferença SEED. Não foram
eliminadas janelas para forçar concordância.

## Iniciar uma nova reprodução quando houver disponibilidade da máquina

SEED para DEAP:

```bash
python -u reproduce.py --start \
  --deap-recovery data/DEAP/recovered-labels-v1 \
  --direction seed-to-deap \
  --adapt-classifiers original --seed 8 \
  --run-dir diagnostics/reproduction/seed-to-deap-original-seed8-deap-recovered-v1
```

DEAP para SEED, em outra execução:

```bash
python -u reproduce.py --start \
  --deap-recovery data/DEAP/recovered-labels-v1 \
  --direction deap-to-seed \
  --adapt-classifiers original --seed 8 \
  --run-dir diagnostics/reproduction/deap-to-seed-original-seed8-deap-recovered-v1
```

Esses dois comandos são demorados. Foram executados posteriormente à recuperação
e concluíram nas duas direções; não precisam ser repetidos para retomar o trabalho.
Mantêm os orçamentos de épocas existentes e as opções atuais do projeto:
ordem de canais `native` e entrada SEED PC-TTA `filtered`. Não introduzem
mesclagem supervisionada dos datasets.

Sem `--run-dir`, a opção de recuperação acrescenta `-deap-recovered-v1`
ao diretório padrão. Diretórios de execução não vazios são recusados para uma
nova execução. Não use checkpoints treinados sob os rótulos antigos como
continuação da nova condição.

Para retomar **a mesma execução recuperada**, repetir o comando com `--resume`.
O preflight confere a referência de rótulos e o hash do manifesto antes da
retomada. O manifesto e a referência CSV são copiados para a execução, e os
rótulos efetivos são derivados em `label-overrides/DEAP`, como no mecanismo
de referência já existente.

O uso de `reproduce.py` sem `--deap-recovery` nem `--deap-label-reference`
continua selecionando os rótulos históricos. Essa possibilidade foi preservada
para rastreabilidade; não é o comando recomendado para a próxima reprodução.

## Recriar a recuperação em outra cópia do projeto

A geração precisa somente de NumPy e xlrd; xlrd não é necessário para verificar
ou usar a recuperação pronta.

```bash
python -m pip install -r requirements-recovery.txt
python recover_deap.py --metadata /caminho/participant_ratings.xls
```

No ambiente atual, foi utilizada a cópia isolada de xlrd já instalada na
investigação, sem mudar as dependências de treinamento.
O script exige o SHA-256 da planilha auditada e os dados/preprocessados deste
projeto. Não é um conversor genérico para qualquer variante de DEAP.

A geração valida todos os participantes numa pasta temporária, confere novamente
os hashes dos originais e só então publica o diretório final. Um destino
existente é recusado; use `--verify` para conferir uma recuperação já pronta.
Se for necessária uma revisão, use outra versão/diretório e mantenha a anterior.

## O que ainda falta para reproduzir o artigo

A inconsistência dos rótulos foi resolvida para a execução. Isso não garante
a acurácia publicada: permanecem as diferenças documentadas entre artigo e
implementação, a contagem SEED e a limitação de procedência dos sinais.

O próximo passo é uma nova execução completa nas duas direções, registrando
acurácia, acurácia balanceada, macro-F1 e desempenho por participante.
Não ajustar hiperparâmetros usando os rótulos de teste para aproximar números
do artigo. Só depois separar os experimentos de mesclagem como outra etapa.

Os resultados antigos permanecem válidos como registro das condições em que
foram obtidos; devem ser identificados como históricos com rótulos locais ou
com referência externa, conforme cada execução.

## Preservação e backup

`data/` e `diagnostics/` são ignorados pelo Git. Incluir a versão recuperada,
o ZIP, os dados, os resultados e os relatórios no backup externo do TCC.
O Git preserva o procedimento e a documentação, mas não esses artefatos.

