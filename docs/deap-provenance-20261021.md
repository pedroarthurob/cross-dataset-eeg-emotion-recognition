# Investigação de procedência e acesso ao DEAP — 21/10/2026

Pesquisa solicitada para decidir como continuar a reprodução de Imtiaz e Khan
antes dos experimentos de mistura de datasets do TCC. Foram consultados o
projeto local, páginas institucionais, o registro SciCrunch, discussões no
Kaggle e ResearchGate, documentação dos autores e depósitos alternativos.

**Conclusão:** existe uma divergência reproduzível nos rótulos dos arquivos
locais, corroborada por uma discussão anterior no próprio espelho Kaggle.
Não foi localizado um novo download oficial funcional. A obtenção mediante
contato institucional continua sendo uma possibilidade, ainda não testada.
Não há evidência suficiente para afirmar que os sinais EEG dos 31 participantes
adicionados ao repositório foram alterados, nem que os rótulos expliquem
integralmente a diferença de desempenho.

O trabalho desta investigação produziu documentação e artefatos em diretório
separado. Não substituiu dados, não alterou o código experimental e não
executou novos treinamentos.

## O que foi conferido diretamente

Os 32 arquivos locais `data/DEAP/s01.dat` a `s32.dat` foram relidos. Os valores
de `labels` foram comparados aos CSVs preservados na auditoria anterior,
ordenados por `Participant_id` e `Experiment_id`. Este último é a identidade
do vídeo; `Trial` é a ordem de apresentação. A comparação numérica usou
`atol=rtol=1e-5`. As nove colunas dos dois CSVs também foram comparadas entre
si, com valores ausentes tratados explicitamente.

| Verificação | Resultado |
|---|---:|
| Participantes / ensaios | 32 / 1.280 |
| Ensaios com valência divergente | 426 (33,28125%) |
| Ensaios com arousal divergente | 426 |
| Divergências em dominância / preferência | 0 / 0 |
| Trocas de classe de valência no corte `>4,5` | 426 |
| Janelas afetadas no pré-processamento atual | 24.708 de 74.240 |
| Valências abaixo de 1 / arousals abaixo de 1 | 105 / 53 |
| Mínimo local de valência / arousal | 0 / 0 |
| Positivos com rótulos locais / de referência | 382 / 808 de 1.280 |

Em `s02` a `s32`, todas as diferenças são explicadas pela regra: quando a
valência **e** o arousal da referência são maiores que 5, os dois valores
locais são `9 - nota_referência`. As outras duas dimensões permanecem iguais.
Os demais ensaios coincidem. `s01` coincide integralmente com a referência.

Exemplo recalculado: participante 02, `Experiment_id=1`:

| Dimensão | CSVs de referência | `s02.dat` local |
|---|---:|---:|
| Valência | 9,00 | 0,00 |
| Arousal | 5,03 | 3,97 |
| Dominância | 7,13 | 7,13 |
| Preferência | 6,62 | 6,62 |

Portanto, a diferença antecede a geração de janelas. Não é necessário inferi-la
da acurácia, e uma mudança do corte de binarização não explica esse exemplo.
A escala 1–9 está descrita na [documentação dos autores do
DEAP](https://www.sanderkoelstra.nl/media/documents/Thesis_final_RAL_Koelstra.pdf)
e no [manuscrito do método, seção
4.1](https://arxiv.org/html/2411.12852v1#S4.SS1).

As referências tabulares são cópias de terceiros:
[dweidai](https://github.com/dweidai/DEAP-JRP-Emotion-Classification/blob/master/participant_ratings.csv)
e [HET-2995](https://github.com/HET-2995/rl_eeg_emotion/blob/main/deap-dataset/Metadata/participant_ratings.csv).
As 1.280 linhas e nove colunas coincidem semanticamente, inclusive os 120
valores de familiaridade ausentes em cada cópia. Isso fortalece a referência,
mas não substitui metadados fornecidos pelos custodiantes.

Também foi baixada, separadamente, a própria planilha
[`participant_ratings.xls` incluída no espelho Kaggle](https://www.kaggle.com/api/v1/datasets/download/manh123df/deap-dataset/deap-dataset%2FMetadata%2Fparticipant_ratings.xls),
com 122.368 bytes. Todas as 1.280 linhas e nove colunas concordam com os dois
CSVs, sem células divergentes. Portanto, os `.dat` locais divergem também
da planilha fornecida junto àquele espelho, não apenas de referências externas.
Isso não autentica a planilha como oficial, mas descarta uma diferença
exclusiva daqueles dois repositórios CSV como explicação.

Arquivo preservado: `kaggle-participant_ratings.xls`, SHA-256
`e3269144e3018848760b0f1a7b2301912cee402012911f427728e3a04bbdfb94`.
Método, pares de identificação e exemplos:
`diagnostics/deap-provenance-20261021/kaggle-internal-metadata-comparison.json`.

Para distinguir o conteúdo do espelho de uma possível alteração local, foi
calculado o SHA-256 durante a leitura HTTP de **apenas `s02.dat`** do Kaggle,
sem salvar outra cópia do sinal ou executar seu conteúdo. Os 103.220.699 bytes
recebidos têm exatamente o mesmo hash do arquivo local:
`6a927e1afec112ef1e7fc78899b1c7f1e5c3b19003c583c0229e4b80d949d1da`.
Logo, a inconsistência do exemplo do participante 02 já está no arquivo
atualmente servido pelo próprio espelho, e não surgiu somente na cópia local.
Este teste não compara os outros 31 arquivos remotos nem os sinais com a
distribuição oficial. Evidência: `kaggle-s02-stream-integrity.json`.

A recomputação, exemplos, contagens por pessoa, hashes SHA-256 dos 32 `.dat`
e dos CSVs e os limites da comparação estão em
`diagnostics/deap-provenance-20261021/local-label-verification.json`.

## Uma particularidade da cópia local

O `s01.dat` já fazia parte do repositório publicado pelos autores. Seu conteúdo
local tem o mesmo blob Git da árvore upstream preservada:
`8f336030123c7fca033015e45ac20e46824a0e91`, com 103.220.683 bytes.
O comando de extração atual do README usa `unzip -n`, preservando arquivos que
já existem. Assim, é mais preciso descrever o conjunto local como uma
combinação da amostra dos autores com os participantes adicionados depois.

Essa procedência distinta é uma explicação plausível para a exceção de `s01`.
Não foi comparado o `s01` do ZIP Kaggle com o `s01` local. A concordância do
PSD desse participante com o artefato dos autores também não valida os sinais
dos outros 31 participantes.

## O relato encontrado no próprio Kaggle

No espelho indicado pelo README,
[manh123df/deap-dataset](https://www.kaggle.com/datasets/manh123df/deap-dataset),
há uma discussão de **17/02/2026** intitulada
[Discrepancy between participant ratings and pkl_data["labels"]](https://www.kaggle.com/datasets/manh123df/deap-dataset/discussion/673899).
O autor relata notas abaixo de 1 e diferenças entre `participant_ratings.xls`
e os rótulos de `s32.dat`. Duas respostas, de 21 e 28 de maio, relatam problema
semelhante ou expressam confiança na planilha. Não há, nas mensagens obtidas,
resposta do responsável pelo dataset, explicação verificada da causa ou
correção validada.

É uma confirmação independente de que outras pessoas observaram o mesmo
tipo de inconsistência. A regra exata `9 - nota` e as contagens acima foram
verificadas nos arquivos locais; não foram deduzidas do fórum. Um dos números
de arousal do exemplo do fórum não fecha exatamente essa fórmula, portanto o
relato não deve ser apresentado como prova independente de toda a regra.
Na planilha baixada, aquele exemplo tem arousal 7,09, enquanto a postagem
informa 7,06; o valor local 1,91 corresponde a `9 - 7,09`.

A interface de pesquisa não conseguiu extrair as mensagens do Kaggle; elas
foram obtidas pela API pública de leitura usada pelo site, sem autenticação.
Os JSONs preservam URL, método, parâmetros e resposta:
`kaggle-discussions.json` e `kaggle-discussion-673899.json` no novo diretório.

Outra [discussão de 28/05/2026](https://www.kaggle.com/datasets/manh123df/deap-dataset/discussion/703058)
questiona canais periféricos 32–39 de `s24`–`s32`. É um relato sobre outros
canais, sem validação contra uma cópia oficial; não demonstra alteração dos
32 canais EEG utilizados neste projeto.

A API pública do Kaggle informa uma única versão, de **11/12/2024**, descrição
vazia e licença cadastrada como `Unknown`. O registro não documenta a origem
dos arquivos nem transformações. A data é posterior ao arXiv v1 do método
(19/11/2024); esse depósito específico não pode ter sido a fonte na data
daquele manuscrito. Isso não estabelece quando ou por quem os dados foram
alterados. Evidência: `kaggle-metadata.json` e `kaggle-basics.json`.

O pequeno notebook incluído no depósito foi lido como texto, sem executá-lo.
Ele mostra carregamento de `s01` e inspeção de dimensões, sem código que
explique a transformação dos rótulos. Não atribuímos autoria ou intenção.

## Situação do acesso oficial

Resultados observados nesta investigação, em **21/10/2026**:

| Rota | Resultado |
|---|---|
| [Download QMUL, sem `www`](https://eecs.qmul.ac.uk/mmv/datasets/deap/download.html) | HTTP 301 para a página geral da escola; o HTML final não é um portal DEAP. |
| [EULA, sem `www`](https://eecs.qmul.ac.uk/mmv/datasets/deap/doc/eula.pdf) | Mesmo redirecionamento para a página geral. |
| Download com `www`, HTTP | Resposta 503 na sondagem local. |
| Download com `www`, HTTPS | Erro local de validação de certificado; timeout na ferramenta de pesquisa. |
| [Formulário histórico](https://anaxagoras.eecs.qmul.ac.uk/request.php?dataset=DEAP) | Timeout nas tentativas por HTTP e HTTPS. |
| [EPFL](https://www.epfl.ch/labs/mmspg/research/page-58317-en-html/bci-2/bci_datasets/emotion_dataset/) e [Genebra](https://cvml.unige.ch/resources.html) | Páginas institucionais ainda remetem ao antigo host QMUL; não forneceram um depósito alternativo. |

Erros TLS e timeout descrevem os testes realizados neste ambiente; isoladamente
não demonstram indisponibilidade mundial. Os redirecionamentos e relatos
externos corroboram a dificuldade. Detalhes das 12 sondagens, com horários,
estão em `official-access-probes.json`; páginas acessíveis pela ferramenta de
pesquisa podem ter falhado no cliente HTTP local.

O registro [SciCrunch / RRID:SCR_001586](https://scicrunch.org/resolver/RRID%3ASCR_001586?i=rrid%3Ascr_001586)
classifica o recurso como fora de serviço, com anotação datada de
**12/12/2025**. O conteúdo pôde ser consultado nos resultados indexados;
algumas aberturas diretas retornaram 403. É uma informação do registro curado,
não um comunicado dos responsáveis nem uma determinação da data exata do
início da interrupção.

No ResearchGate há relatos de problemas no processo antigo desde 2022:
[download Python com erro no link de verificação](https://www.researchgate.net/post/How_to_download_the_DEAP_preprocessed_data_in_python_format_When_the_website_is_not_currently_working),
[problemas de aprovação/credenciais](https://www.researchgate.net/post/DEAP_Dataset_Download_problem)
e [discussão iniciada em 2025 com comentário sobre a indisponibilidade de
DEAP/AMIGOS](https://www.researchgate.net/post/Can_Anyone_Recommend_raw_EEG_Datasets_for_Emotion_Recognition).
A data de início de uma discussão não é necessariamente a data do comentário
sobre a indisponibilidade. Esses relatos contextualizam problemas de acesso;
não certificam integridade ou inviabilidade permanente.

Buscas por Reddit e issues de GitHub não forneceram solução verificável para
um novo host oficial. Um [depósito Mendeley](https://data.mendeley.com/datasets/h75kvfbr73/1)
descreve reconstrução com janelas de dez segundos e características DE; não
foi validado como substituto da versão Python oficial usada no protocolo.
Não foi localizada uma cadeia de procedência suficiente para recomendar
outro espelho como distribuição oficial. Um DOI ou popularidade não resolve
essa validação.

## Caminho concreto para tentar obter ou autenticar os dados

O contato atual confirmado do coautor do DEAP **Ioannis Patras** é
**i.patras@qmul.ac.uk**, conforme seu
[perfil institucional QMUL](https://www.qmul.ac.uk/eecs/people/profiles/patrasioannis.html).
A solicitação pode pedir acesso atual a `data_preprocessed_python`
(`s01.dat`–`s32.dat`), metadados `participant_ratings.csv`, instruções de
licença e hashes dos arquivos oficiais. Mesmo apenas metadados e hashes
permitiriam avançar na autenticação da cópia existente.

A [EULA histórica indexada](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/doc/eula.pdf)
exigia responsável com vínculo permanente em instituição acadêmica/de pesquisa,
email e página institucionais, com até cinco pesquisadores adicionais da mesma
instituição. Por isso, uma solicitação pelo orientador incluindo o aluno é
apropriada; o procedimento atual precisa ser confirmado com os custodiantes.
Não foi localizado um formulário funcional para concluir essa etapa agora.

Para confirmar a reprodução, também há o contato institucional do coautor do
método, **Naimul Khan — n77khan@torontomu.ca**,
[confirmado pela TMU](https://www.torontomu.ca/electrical-computer-biomedical/people/faculty/naimul-khan/).
É útil pedir a procedência, hashes e resumo dos rótulos usados no experimento,
além da confirmação do corte 4,5 e de eventuais correções de código. Solicitar
informações de validação evita depender de redistribuição dos sinais.

Sugestão de mensagem para Patras, ainda **não enviada**:

> Subject: DEAP official access and label provenance for an undergraduate thesis
>
> Dear Professor Patras,
>
> I am conducting an undergraduate thesis at [institution], supervised by
> [supervisor], and reproducing a cross-dataset EEG emotion recognition study.
> The DEAP download page redirects or fails, and the historical application
> endpoint is unreachable in our attempts. Could you advise on the current
> application procedure for the official preprocessed Python release and
> participant ratings metadata?
>
> Our third-party copy disagrees with two public copies of participant ratings
> on 426 of 1,280 trials. For participants 02–32, reference trials with both
> valence and arousal above 5 contain 9 minus those ratings in the local pickle
> labels. For participant 02, Experiment_id 1, reference valence 9.00 appears
> locally as 0.00. We cannot yet attribute the discrepancy to any specific source.
>
> Would official ratings and archive or per-file checksums be available for
> verification? My supervisor can complete the applicable agreement.
>
> Kind regards,
> [name, institution, supervisor and institutional email]

Sugestão para os autores do método, ainda **não enviada**:

> Subject: Reproducing EmotionRecognitionUDA: DEAP provenance and label checks
>
> Dear Professor Khan and colleagues,
>
> I am reproducing your cross-dataset EEG emotion recognition method for my
> undergraduate thesis. We found systematic disagreement between a third-party
> DEAP Python copy and participant ratings metadata, while official access is
> currently failing in our attempts.
>
> Could you confirm the DEAP release and provenance used in your experiments,
> the binarization rule, and whether the supplied labels were transformed?
> Archive or per-subject checksums and per-subject label summaries would be
> particularly useful. The sample s01.dat already included in your repository
> agrees with our reference metadata; other locally added subjects differ.
>
> We can provide configurations and a compact diagnostic. Any current access
> guidance or reproduction notes would be appreciated.
>
> Kind regards,
> [name, institution and supervisor]

## Implicações para a reprodução e o TCC

Obter ou autenticar os rótulos é necessário para interpretar os resultados,
mas não garante reproduzir as acurácias publicadas. A auditoria anterior já
encontrou diferenças de protocolo/código e mostrou transferência fraca mesmo
usando a referência externa. A troca de rótulos na avaliação congelada elevou
a acurácia bruta SEED → DEAP de 32,06% para 61,75%, mas a balanceada foi
49,96%; prever sempre a classe majoritária daria 63,125% de acurácia. Ver
[auditoria anterior](audit-20261018.md).

Enquanto a procedência permanece aberta, manter os arquivos locais e os
rótulos de referência como condições distintas, com hashes e origem
documentados. Não aplicar uma inversão global: apenas um subconjunto possui
o padrão, e os sinais ainda precisam de comparação independente. A ausência
de respostas deve ser registrada com as tentativas efetivamente feitas;
nenhum contato foi realizado nesta investigação.

Formulação possível para o texto acadêmico, caso a validação oficial permaneça
indisponível depois das tentativas institucionais:

> Foram identificadas inconsistências em 426 dos 1.280 ensaios da cópia local
> do DEAP em relação a duas cópias públicas concordantes de metadados. O portal
> oficial não estava acessível nas verificações de 21 de outubro de 2026, e não
> foi possível autenticar integralmente os arquivos junto aos custodiantes.
> As condições com rótulos locais e com referência externa são reportadas
> separadamente, como experimentos de reprodução sob limitação de procedência.

Para a hipótese do TCC, diferenças entre DEAP e SEED também incluem
participantes, estímulos, aquisição e critérios de rotulação. Usar esses dois
datasets não isola o efeito da língua ou da cultura. A mistura pode avaliar
transferência entre domínios; atribuir causalmente um ganho à língua exige
um desenho adicional que controle essas diferenças. Essa é uma implicação
metodológica da descrição dos datasets no [manuscrito](https://arxiv.org/html/2411.12852v1#S4.SS1),
não um resultado já demonstrado pelos experimentos locais.

Os artefatos desta investigação ficam em
`diagnostics/deap-provenance-20261021/`, ignorado pelo Git conforme a política
existente. A documentação acima fica versionável; para preservar a evidência
bruta junto ao TCC é necessário também manter backup desse diretório.
