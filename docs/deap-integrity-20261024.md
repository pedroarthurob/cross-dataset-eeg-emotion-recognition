# Integridade do DEAP e continuidade do TCC

Investigação de 24/10/2026 · EmotionRecognitionUDA

**Recomendação: manter o DEAP e recuperar os rótulos a partir da planilha, em um diretório separado.** A inconsistência dos rótulos está demonstrada e existe uma referência completa para reconstruí-los. Trocar imediatamente de dataset exigiria mais mudanças e abandonaria a comparação SEED–DEAP do artigo. A recuperação é tecnicamente bem sustentada; a autenticação integral da distribuição junto aos responsáveis pelo DEAP permanece pendente.

**1. O que está comprometido**

Foram relidos os 32 arquivos locais, com 1.280 trials no total. Todos contêm sinais de formato `(40, 40, 8064)` e rótulos `(40, 4)`, ambos float64. As quatro dimensões são valência, arousal, dominância e preferência.

- Valência: intervalo local 0–9, média 3,528 e mediana 3,17. Na planilha: 1–9, média 5,254 e mediana 5,04.
- Arousal: intervalo local 0–9, média 3,790 e mediana 3,40. Na planilha: 1–9, média 5,157 e mediana 5,23.
- Dominância e preferência: intervalo 1–9 e concordância integral com a planilha. Médias 5,383 e 5,518.
- Há 105 valências e 53 arousals abaixo de 1. Nenhum rótulo é NaN/infinito ou maior que 9.
- **426 trials (33,28%) divergem em valência e arousal.** Todos mudam de classe positiva para negativa no corte do projeto. Dominância e preferência não divergem.
- A proporção positiva cai de 808/1.280 (63,125%) na referência para 382/1.280 (29,844%) nos arquivos locais. São 24.708 das 74.240 janelas com classe afetada.

Em s02–s32, todas as divergências são explicadas por uma regra: quando a valência **e** o arousal da planilha são maiores que 5, os valores armazenados dessas duas dimensões são `9 − avaliação`. Os demais valores permanecem iguais. O erro residual máximo da regra foi 4,44 × 10⁻¹⁶, compatível com arredondamento computacional.

Exemplo: participante 02, vídeo `Experiment_id=1`, apresentado no `Trial=34`: a planilha contém valência 9,00 e arousal 5,03; o arquivo contém 0,00 e 3,97.

Isso é uma transformação sistemática, incompatível com o uso como avaliações originais. Não é uma normalização global, uma troca simples de colunas ou um problema criado pelo corte 4,5. O padrão não determina quem o introduziu nem sua intenção.

O [apêndice B da documentação de Sander Koelstra, autor do DEAP](https://www.sanderkoelstra.nl/media/documents/Thesis_final_RAL_Koelstra.pdf) descreve avaliações contínuas entre 1 e 9. Portanto, decimais são normais; valores abaixo de 1 não são avaliações válidas nessa escala.

O código publicado dos autores do método foi conferido contra a árvore preservada do commit `5d3d8056e7ce969100bcc18e11f2b824c257c010`. Ele copia a valência para as janelas e depois aplica `<=4.5 → 0`, `>4.5 → 1`. Não contém a inversão conjunta encontrada. O [manuscrito, seção 4.1](https://arxiv.org/html/2411.12852v1#S4.SS1), também não a documenta. Não há evidência para atribuí-la aos autores do EmotionRecognitionUDA.

**2. O ZIP e a planilha foram encontrados**

O arquivo original está em:

`/home/dell-pedro/tcc/eeg-emotion-model-comparison/data/deap-dataset.zip`

Tem 2.931.827.475 bytes. Contém tanto `deap-dataset/Metadata/participant_ratings.xls` quanto `deap-dataset/metadata_xls/participant_ratings.xls`. Ambas também estão extraídas nesse projeto vizinho.

As quatro cópias, mais a cópia anteriormente preservada nesta investigação, têm o mesmo SHA-256:

`e3269144e3018848760b0f1a7b2301912cee402012911f427728e3a04bbdfb94`

A planilha contém 1.280 avaliações, sem pares participante/vídeo duplicados, cobrindo os 40 vídeos e as 40 posições de apresentação de cada um dos 32 participantes. Suas nove colunas concordam com os dois CSVs externos já preservados no projeto, sem células divergentes, considerando os campos ausentes.

As referências externas são [dweidai](https://github.com/dweidai/DEAP-JRP-Emotion-Classification/blob/master/participant_ratings.csv) e [HET-2995](https://github.com/HET-2995/rl_eeg_emotion/blob/main/deap-dataset/Metadata/participant_ratings.csv). Elas corroboram a planilha, mas podem compartilhar uma origem e não equivalem a duas autenticações oficiais independentes.

O s01 local coincide com o blob fornecido no repositório dos autores e com todas as avaliações da planilha. Já o s01 extraído **somente em memória** do ZIP Kaggle possui 13 pares alterados pela mesma regra. Seus sinais, incluindo os 40 canais, são numericamente idênticos aos do s01 local. Isso confirma diretamente a diferença relatada anteriormente.

Os tamanhos e CRCs de s02–s32 locais coincidem com as respectivas entradas do ZIP. É uma verificação de consistência da extração, não uma autenticação criptográfica da origem. O s01 local difere porque veio da amostra dos autores. O conjunto utilizado atualmente tem, portanto, origens mistas.

**3. Os sinais EEG são utilizáveis?**

As verificações sustentam sua reutilização provisória:

- Todos os valores dos 32 canais EEG de todos os participantes são finitos.
- Nenhum canal EEG é constante durante um trial inteiro.
- Os hashes dos sinais diferem entre os 32 participantes.
- Foram comparadas a primeira e a última janela de cada trial com os sinais locais: **2.560 comparações, todas iguais**, após a conversão para float32 usada no projeto.
- Todos os arquivos de rótulos já pré-processados correspondem à repetição dos rótulos locais, confirmando que a inconsistência foi propagada às janelas.

Isso não certifica a qualidade fisiológica completa nem prova identidade com a distribuição oficial para s02–s32. Não foi realizada análise extensa de artefatos ou comparação desses sinais com uma referência oficial independente. A evidência de identidade entre distribuições está limitada a s01.

**4. Recuperação proposta, ainda não aplicada**

A associação correta é `Participant_id + Experiment_id`. A coluna `Trial` indica a ordem cronológica de apresentação; não deve ordenar os arrays pré-processados. A documentação DEAP descreve a reordenação por identidade do vídeo. A conferência local reforça isso: dominância e preferência concordam em todas as 2.560 células quando ordenadas por `Experiment_id`; ordenar por `Trial` produz 2.418 divergências nessas mesmas dimensões.

Procedimento reproduzível:

1. Preservar ZIP, DATs, planilha e características atuais, registrando os hashes dos insumos e a versão do código.
2. Ler a planilha e exigir exatamente um registro por participante/vídeo, vídeos 1–40 por participante e notas finitas entre 1 e 9.
3. Para cada participante, ordenar por `Experiment_id` e montar as colunas na ordem valência, arousal, dominância e preferência. Conservar também o `Trial` em um manifesto de rastreabilidade.
4. Para a implementação atual, gerar **apenas novos arquivos de rótulos de valência**: repetir cada avaliação 58 vezes, resultando em `(2320, 1)`, float32, por participante. Não gravar classes binárias nesses arquivos: o carregador já aplica o corte 4,5.
5. Salvar esses arquivos em um diretório novo, com indicação explícita de “rótulos reconstruídos de metadados”. Exigir 426 trocas de classe e 24.708 janelas afetadas, nenhuma troca para s01 e nenhuma alteração nos sinais/características.
6. Usar a interface já existente `--deap-label-dir` de `main.py`, ou a rota `--deap-label-reference` de `reproduce.py` após uma exportação rastreável para CSV. O projeto já possui `derive_label_overlay` em `audit_data.py`. Nada disso foi acionado nesta investigação.

As 58 janelas decorrem da condição estrita do código atual, que remove os primeiros 384 pontos e usa janela 256/passo 128. Não se deve trocar esse número por 59 durante uma correção de rótulos.

Não recomendo inverter automaticamente todos os rótulos baixos com `9 − nota`: um par original (2,3) e um par original (7,6) podem acabar armazenados como (2,3). A transformação perde a identificação do caso original; a planilha resolve essa ambiguidade.

**Confiança:** a reconstrução é completa, determinística e fortemente corroborada. Para chamar o resultado de cópia oficialmente autenticada, ainda seria necessário obter a confirmação dos custodiantes ou metadados oficiais verificáveis.

**5. Comparação das alternativas**

**Manter DEAP com os rótulos reconstruídos — menor mudança.** Aproveita sinais, características e interfaces existentes. Preserva a pergunta SEED–DEAP e permite continuar a tentativa de reprodução, documentando a correção e a limitação de procedência. Corrigir rótulos não garante recuperar a acurácia publicada nem elimina outras diferenças de implementação.

**Obter outra distribuição DEAP — mesma compatibilidade, maior dependência de acesso.** Priorizar os custodiantes e solicitar a versão Python pré-processada, avaliações e hashes. Uma versão MATLAB oficial também pode servir de referência, mas exigiria leitura/conversão. As tentativas atuais de abrir o [portal histórico](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html) e seu README falharam na ferramenta de pesquisa. Não foi confirmado outro download institucional funcional; isso não demonstra indisponibilidade mundial. Outro espelho sem procedência não resolve o problema.

**SEED com SEED-FRA/SEED-GER — boa alternativa de pesquisa, integração moderada.** A [coleção oficial](https://bcmi.sjtu.edu.cn/home/seed/) informa oito participantes franceses e oito alemães, com classes positiva, neutra e negativa. Os formatos distribuídos incluem EEG bruto CNT e características DE. A [documentação GER](https://bcmi.sjtu.edu.cn/home/seed/seed-GER.html) explicita aquisição a 1.000 Hz e 62 canais. O [formulário institucional](https://bcmi.sjtu.edu.cn/ApplicationForm/apply_form/) está acessível, mas disponibilidade do formulário não significa acesso concedido.

O projeto espera PSD de 32 canais × 5 bandas = 160 entradas, além de janelas de sinal para PC-TTA. Para uma comparação próxima da implementação atual, seria necessário ler os sinais novos, validar eventos e canais, harmonizar filtragem/reamostragem e produzir PSD com o mesmo protocolo. DE pronto não substitui PSD automaticamente. Também seria necessário parametrizar participantes, sessões, quantidade de trials e rótulos, hoje específicos de DEAP/SEED. É possível manter o modelo de 160 entradas selecionando os mesmos 32 canais; usar os 62 exigiria adaptar sua entrada.

Amostras de oito participantes pedem avaliação por pessoa e incerteza entre participantes. Idioma dos estímulos e nacionalidade precisam ser registrados separadamente; o nome GER não basta para inferir a língua dos filmes. O estudo [Liu et al., 2022](https://doi.org/10.1088/1741-2552/ac5c8d), também [explicado pelos próprios autores](https://brain.ieee.org/newsletter/2022-issue-2/an-affective-computing-aspect-on-similarities-and-differences-in-emotion-recognition-with-eeg-and-eye-movements-among-chinese-german-and-french-people/), é a referência adequada para esse desenho. Seria um novo experimento, não reprodução dos resultados SEED–DEAP.

**Somente o SEED já disponível — contingência mais rápida sem DEAP.** Há 45 arquivos de sessões e label.mat. Um protocolo entre participantes pode reutilizar as características atuais, alterando a seleção dos domínios e a avaliação. Um protocolo entre sessões precisa recuperar/preservar a identidade de cada sessão, hoje agregada por participante. Nenhum deles reproduz a transferência entre datasets do artigo. Se houver mistura supervisionada de bases, isso deve ser descrito como outro experimento, distinguindo-o de adaptação não supervisionada.

**6. Próximos passos recomendados**

1. Revisar este procedimento e, em uma etapa posterior autorizada, gerar o diretório separado de rótulos. Esta investigação não gerou rótulos corrigidos nem alterou datasets.
2. Solicitar, por intermédio do orientador, confirmação dos metadados/hashes aos responsáveis pelo DEAP. Aos autores do método, pedir confirmação da distribuição e do protocolo usados.
3. Antes de novos treinamentos longos, validar o carregamento e realizar um experimento pequeno com participantes separados, baseline majoritário, acurácia balanceada e macro-F1. Manter todas as janelas de um trial no mesmo grupo e evitar escolher hiperparâmetros pelos rótulos do alvo.
4. Registrar os resultados históricos com rótulos locais como uma condição distinta. Se DEAP for fonte, um treinamento novo será necessário; mudar apenas os rótulos da avaliação não corrige o treinamento anterior.
5. Manter SEED-FRA como primeira candidata de expansão e SEED-GER como complemento. Se a exigência do TCC for procedência institucional integral e ela não puder ser obtida a tempo, adotar SEED entre participantes como contingência explícita.

**Evidências e reprodução da auditoria**

Os arquivos de suporte estão em `diagnostics/deap-integrity-20261024/`: `audit.json` contém estatísticas, hashes e resultados por participante; `archive-verification.json` documenta o ZIP, as planilhas e a comparação s01; `code-verification.json` verifica os blobs dos códigos publicados. `verify.py` e `verify_archive.py` repetem somente leituras de dados e escrevem esses relatórios. A biblioteca xlrd 2.0.2 foi instalada apenas no subdiretório `deps`, sem alterar o ambiente de treinamento.

Nenhum treinamento, pré-processamento de características, troca de rótulos ou modificação de algoritmo foi executado. O diretório diagnostics é ignorado pelo Git; deve entrar no backup do TCC junto da documentação.

