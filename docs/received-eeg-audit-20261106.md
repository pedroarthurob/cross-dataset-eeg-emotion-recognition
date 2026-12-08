# Auditoria da pasta nova e dos pacotes SEED-FRA/GER

Data de referência: 06/11/2026, America/Fortaleza. Solicitação: `references/START_HERE.md`.
Raiz confirmada no WSL: `/home/dell-pedro/tcc/cross-dataset-eeg-emotion-recognition`.

## Conclusão operacional

Podemos desenvolver e trabalhar exclusivamente nesta pasta. Código, dados atuais,
planilhas, recuperação DEAP, protocolos congelados e resumos publicados estão aqui.
Os preflights atuais passaram usando o Python desta `.venv`, sem recorrer à pasta
antiga. Isso não torna a pasta uma cópia completa de todos os artefatos históricos,
nem torna FRA/GER compatíveis com o executor PSD existente.

O experimento com três bases ainda exige resolver a representação SEED comparável
e documentar a extração dos pacotes. Recomendo uma nova comparação supervisionada
de três classes com DE de 1 s, treinamento separado versus conjunto e avaliação
por participante. O desenho proposto está em
[protocolo candidato](seed-fra-ger-protocol-proposal-20261106.md); não está congelado
nem autoriza execução. Não há garantia de que a mistura vá melhorar resultados.

## Escopo e preservação

- Remoto verificado: `git@github.com:pedroarthurob/cross-dataset-eeg-emotion-recognition.git`.
- Não havia `AGENTS.md` na árvore pesquisada do diretório pai.
- Preservadas byte a byte as alterações prévias em `README.md`, `recover_deap.py`
  e `tests/test_deap_recovery.py`. `references/` já era não versionada.
- A pasta antiga não foi alterada nem precisou ser aberta. Sem commit, push,
  treinamento, extração espectral, geração de amostras, reconstrução de rótulos
  ou regeneração de protocolos/hashes congelados.
- Acrescentados apenas este relatório, o protocolo candidato e o inspetor
  `tools/audit_received_eeg.py`, além de registros em diretório novo de diagnóstico.
  Nenhum arquivo recebido, `:Zone.Identifier`, resultado ou lock foi apagado.

## Autonomia, dependências reais e referências históricas

**Verificado nesta máquina.** `data/` e seus quatro diretórios de bases são pastas
reais. Não foi encontrado vínculo dos dados à pasta antiga. Foram contados, sem
`Zone.Identifier`: DEAP 32 DAT, 192 NPY, CSV/JSON/XLS da recuperação; SEED 46 MAT
(45 sessões mais `label.mat`), 60 NPY e um TXT; FRA 48 NPZ, XLSX, PDF e leitor;
GER 40 NPZ, XLSX, PDF e leitor. Os cabeçalhos das 45 sessões SEED contêm 15 trials,
com 62 canais. A inspeção de cabeçalhos não autentica os sinais.

**Ambiente.** Python 3.10.12 da `.venv`, PyTorch 2.3.1+cu121 e CUDA disponíveis
na RTX 4060 Laptop. `uv pip check --python .venv/bin/python` conferiu 43 pacotes
compatíveis; versões completas estão no registro. A `.venv/bin/python` aponta
para o interpretador gerenciado por uv em
`/home/dell-pedro/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/bin/python3.10`.
Essa é uma dependência externa de ambiente, existente e independente da pasta antiga;
copiar somente a `.venv` não garante portabilidade. O ambiente não tem módulo `pip`;
usar uv para sua manutenção. Não foi necessário instalar pacotes.

**Verificações novas.** `prepare.py` sem `--freeze`, preflight v2, preflight da
extensão e preflight da reprodução com recuperação passaram. CUDA foi consultada
sem treino. A reprodução leu os artefatos existentes; não foi usado `--start`.
O preflight da extensão teve sua saída redirecionada em memória para o diretório
de auditoria, preservando o preflight anterior. A primeira tentativa do launcher
de auditoria importou o módulo como `run` e provocou colisão de nomes; a tentativa
corrigida com `runpy` passou sem modificar código congelado. Ambas estão registradas.

**Manifesto DEAP.** `data/DEAP/recovered-labels-v1/manifest.json:metadata_source`
contém o caminho absoluto antigo da planilha. É procedência histórica:
`recover_deap.py:validate_recovery` valida a cópia local `participant_ratings.xls`,
CSV e saídas, sem abrir esse campo. O SHA-256 da XLS local é
`e3269144e3018848760b0f1a7b2301912cee402012911f427728e3a04bbdfb94`, igual ao manifesto.
Não corrigir esse manifesto congelado. O default `--metadata` do reconstrutor
aponta para um diagnóstico não copiado; somente uma futura reconstrução autorizada
precisaria indicar a XLS local explicitamente. A recuperação existente já basta.

**Dependências históricas opcionais.** Os resumos estão em
`results/main-comparison-v2/results.json`, `metric-summary.csv` e
`results/mixing-robustness-v1/results.json`. Reinspecionar checkpoints, recalcular
previsões ou retomar execuções antigas requer os respectivos `fits/`, modelos,
logs e locks da pasta antiga ou de backup. Por exemplo,
`tools/analyze_main_comparison_development.py` lê históricos de
`diagnostics/main-comparison-v2`, e `tools/analyze_mixing_robustness_results.py`
valida artefatos completos da extensão. Esses fluxos não são necessários para
desenvolver um novo experimento. A ausência deles não invalida os resumos salvos.

**Caminhos documentais.** O README congelado de `experiments/main_comparison_v2`
ainda ensina iniciar no diretório antigo, e vários relatórios contêm comandos de
acompanhamento histórico. Não editar esses arquivos cobertos por hash. Para o
trabalho atual, iniciar sempre na raiz nova. URLs do repositório original são
atribuição, não imports ou dependências de execução. A referência v1
`diagnostics/main-comparison-v1-plan/input-reference.json` está aqui e é uma
dependência real da validação dos locks. Os quatro PDFs conferem com seus hashes
no manifesto; não foram redefinidos hashes de referência.

Um clone limpo ainda dependerá de obter dados e PDFs ignorados pelo Git. Os
registros desta auditoria também são ignorados: precisam de backup externo.
Não foi feita cópia integral de dados nem nova autenticação contra distribuições oficiais.

## Leitura dos quatro artigos

As referências abaixo usam arquivos em `references/papers/`. Foram consultados
textos completos locais, extração por página e imagens de páginas metodológicas.
Os hashes correspondem ao manifesto de 05/11. Seções/páginas identificam a fonte;
as recomendações desta auditoria não são resultados dos artigos.

**Imtiaz e Khan, arXiv v1 (2024).**
`imtiaz-khan-2024-cross-dataset-uda-arxiv-v1.pdf`, §3.1 e subseções, pp. 4–9:
origem rotulada, alvo sem rótulos na adaptação, seleção GPTDS e inferência PC-TTA.
§3.2, p. 10: PSD, 32 canais, cinco bandas, janela de 2 s e passo de 1 s,
160 atributos, normalização [-1,1]. §4.1.1–4.1.2, p. 11: todos os participantes
das duas bases, valência DEAP 4,5 e exclusão de neutros SEED. §4.2, pp. 11–16:
comparações, ablação PSD/DE e análise de TTA. É uma tarefa transdutiva distinta
da comparação supervisionada do TCC. A fórmula/código e a contagem SEED já têm
divergências documentadas no projeto; não procurar novos parâmetros para alcançar
o resultado publicado. A versão final do editor continua não conferida.

**Liu et al. (2022).** `liu-et-al-2022-cross-cultural-eeg.pdf` tem uma capa:
página PDF = página impressa + 1 depois da capa.
§4.1.1–4.1.2, PDF p. 7 / impressa 6: parte multimodal chinesa com 12 pessoas e
36 sessões; GER com oito pessoas, 18 filmes **em inglês** e 20 sessões efetivas,
quatro pessoas com três sessões e quatro com duas. §4.1.3, PDF p. 8 / impressa 7:
FRA com oito pessoas, 21 filmes e três sessões. A mesma seção relata seleção de
dados com emoção esperada e intensidade >=3; essa seleção individual não pode ser
presumida idêntica à dos NPZ recebidos. Aquisição comum: 62 canais, 1000 Hz,
Neuroscan SynAmps e eye tracking. §4.2, mesma página: Curry 7, filtro 0,2–50 Hz,
remoção de piscadas e 200 Hz; janelas EEG de 1 s na modalidade única e de 4 s
na multimodal. Não é evidência de que cada pacote tenha exatamente essa cadeia.
§4.3, PDF pp. 8–9 / impressas 7–8: ICSD separa filmes da mesma pessoa/sessão
(CN 9:6, GER 12:6, FRA 12:9); ICSI usa LOSO por participante; CCSI usa uma
população de treino por vez contra as outras. §4.4, PDF p. 9 / impressa 8,
descreve busca de parâmetros. §5.1–5.3, PDF pp. 9–13, distingue avaliações uni e
multimodais; §6–7, PDF pp. 14–19, discute padrões e limites amostrais.
Não herdar seus scores multimodais como referência direta para este novo EEG-only,
nem assumir que o desenho já respondeu ao contraste volume controlado da mistura.

**Gan et al. (2019).** `Chinese_and_French.pdf`, §3.1, PDF p. 4 / impressa 673,
descreve o SEED; §3.2–3.3, PDF p. 5 / impressa 674: seis franceses de 22–41 anos,
duas sessões, seis chineses selecionados com duas sessões, 21 filmes franceses,
200 Hz, STFT/Hamming de 1 s, bandas 1–3/4–7/8–13/14–30/31–50 Hz e LDS.
O texto relata SVM e CV em cinco folds, sem estabelecer nessa descrição que
os folds separem participantes. §2.2–2.3 e §4.4, PDF pp. 3–4 e 9–10 /
impressas 672–673 e 678–679: cWGAN e fusão DCCA; janelas de 4 s para EEG e
olhos, dados sintéticos apenas no treino segundo o texto. Nada disso é necessário
para a comparação de mistura proposta. A amostra não é a mesma descrição do
pacote FRA de oito pessoas; não transportar automaticamente idades, sessões ou
procedimentos para os NPZ. A conclusão multimodal não demonstra benefício de
misturar bancos de EEG.

**Wu et al. (2017).** `Chinese_and_German.pdf`, §III, PDF pp. 1–2 / impressas
94–95: oito alemães, sete homens/uma mulher, 20–26 anos, intercambistas na SJTU,
18 estímulos na Tabela I e três sessões previstas; aquisição 62 canais/1000 Hz.
§IV.A–B, PDF pp. 2–3 / impressas 95–96: 200 Hz, filtro passa-baixas de 75 Hz,
Hanning de 1 s sem sobreposição, DE gaussiana e LDS, bandas
0–4/4–8/8–14/14–31/31–50 Hz. §V, PDF p. 3 / impressa 96: SVM em seis folds;
não assumir que a frase estabelece LOSO. §VI, PDF p. 4 / impressa 97, resume
três sessões por pessoa, mas isso não substitui as 20 sessões efetivas descritas
em 2022 e recebidas. As bandas e o filtro relatados diferem dos de Gan (2019).

**Páginas oficiais consultadas e preservadas.**
[SEED](https://bcmi.sjtu.edu.cn/home/seed/seed.html),
[FRA](https://bcmi.sjtu.edu.cn/home/seed/seed-FRA.html) e
[GER](https://bcmi.sjtu.edu.cn/home/seed/seed-GER.html).
A página SEED distingue 15 pessoas EEG de 12 multimodais e oferece DE de 1/4 s
para a parte multimodal. A página GER contém inconsistências: menciona francês,
20 filmes e também 21 trials por sessão. Para os arquivos recebidos, a planilha
explica 20 estímulos listados mas 18 usados; para idioma e sessões, o artigo de
2022 é mais específico. Páginas não substituem a confirmação da cadeia de extração.

## Planilhas, identidade e características recebidas

**Planilhas lidas sem modificação.**
`data/SEED-FRA/French_information.xlsx`: `French_exp_info` A1:M22 descreve os
21 estímulos; A27:C36 explica rótulos; `French_sub_info` A2:C10 tem IDs 1–8,
cinco homens/três mulheres e idades 20–29; `Channel_name_and_order` A1:B63
enumera 62 canais. `data/SEED-GER/German_information.xlsx`:
`German_sub_info` A2:C10 tem IDs 1–8, sete homens/uma mulher, idades 20–26;
`German_exp_info` A1:N21 lista 20 estímulos, B23 exclui os de número **2 e 19**,
A34:C44 define rótulos. Não excluir novamente linhas de NPZ como se esses dois
estímulos ainda estivessem presentes. `Channel_name_and_order` A1:B63 é
idêntica à francesa. As células Excel de duração em dias não são segundos;
usar as colunas explicitamente expressas em segundos ao reconciliar tempos.
Há caminho Windows de salvamento nas propriedades do XLSX, sem dependência de leitura.

**Identificação.** Nomes `participante_sessão.npz` são consistentes com as
planilhas e contagens; não são identificadores globais entre bases. Usar, por
exemplo, `FRA:1` e `GER:1`. FRA: IDs 1–8, sessões 1/2/3. GER: IDs 1–4 com
sessões 1/2/3; IDs 5–8 com 1/2. As versões 1 s e 4 s têm os mesmos nomes de
sessões e não duplicam a coorte. O número exato de participantes e a interpretação
de índices derivam dessa reconciliação, não de campos internos explícitos no NPZ.

**Estrutura verificada integralmente nos 88 NPZ.** ZIP/CRC válidos, quatro campos:
`train_data`, `test_data`, `train_label`, `test_label`. Os dois campos de dados
são strings de bytes escalares contendo pickle de dicionário. As chaves são
`delta`, `theta`, `alpha`, `beta`, `gamma`; cada matriz é float64 (janelas,62),
finita. Labels float64 unidimensionais contêm inteiros 0/1/2. Dimensões de todas
as bandas conferem com o vetor de labels correspondente. Os 88 hashes diferem.
Não foram executados leitores recebidos nem usado `pickle.loads` irrestrito:
o inspetor enumera opcodes e permite somente reconstrução de ndarray/dtype/scalar
NumPy, recusando outros globals e persistent IDs. Isso é uma inspeção controlada
dos arquivos locais, não uma garantia geral de segurança para pickles arbitrários.

**Contagens por sessão, idênticas entre sessões da mesma versão:** FRA 1 s:
2228 treino +1142 teste; FRA 4 s: 553+281. GER 1 s: 2410+1100; GER 4 s: 597+274.
Totais: FRA 80.880 janelas de 1 s ou 20.016 de 4 s; GER 70.200 de 1 s ou 17.420
de 4 s. São representações alternativas. Os padrões de labels também são iguais
entre sessões em cada versão; isso não comprova a seleção individual por
autorrelato de 2022. Não há respostas individuais/intensidades nesses pacotes.

**Semântica confirmada pelas planilhas:** label DE = label de filme + 1;
0 negativo, 1 neutro, 2 positivo. Não confundir 1 com positivo, nem com a
codificação binária do experimento anterior. Preservar os labels de origem.

**`train/test` e trials.** Os comentários dos dois `reading_eeg_feature.py`
identificam treino como os primeiros 12 filmes e teste como os últimos nove
(FRA) ou seis (GER), consistente com ICSD de 2022. Pode-se reunir ambos para
uma nova divisão por pessoa, preservando `source_partition` e número de linha.
Esse agrupamento não autoriza embaralhar janelas entre treino e teste.
Os NPZ não contêm ID de trial, tempo de janela, canais nomeados ou bordas numéricas
de banda. Runs de label não são trials: FRA teste tem oito runs para nove filmes;
GER tem dez/cinco runs para 12/seis filmes. Por exemplo, os filmes negativos
franceses 15/16 aparecem como um único run de 204 janelas de 1 s, compatível com
127+77 segundos da planilha. No GER, o primeiro run tem 127 janelas, enquanto a
planilha informa 131 s; não impor um recorte de quatro segundos sem confirmação.
Não foram reconstruídos rótulos nem gerados índices de amostras nesta etapa.

**Canais e bandas: limite da verificação.** A igualdade das duas listas de 62
nomes foi verificada, mas a ligação dessas listas às colunas é documentação do
fornecedor, não um campo autocontido dos NPZ. O SEED local conserva 62 canais
nos MAT; sua seleção antiga de 32 canais é descrita em `data_processor.py` e
`domain_alignment.py`. Isso não autentica a ordem completa SEED para uma nova
DE de 62 canais. Cinco chaves iguais também não comprovam limites de banda,
logaritmo, escala/unidades, janela espectral, passo ou suavização iguais.

## Representação comparável e próximos impedimentos

O pipeline atual usa PSD de 160 entradas. Seus arquivos chamados `DE_sub_*`
usam `log2(100*energy)` e a rotina SEED usa Hann de 400 amostras com FFT de 200,
32 canais e janelas de 2 s. Não são automaticamente a DE gaussiana de Wu nem
as matrizes recebidas de 62 canais e 1/4 s. Não concatenar PSD e DE ou renomear
NPZ para satisfazer o carregador.

Para uma gaussiana, h = 0,5 ln(2πeσ²); isso relaciona DE a log-variância somente
sob convenções conhecidas. Não recupera PSD espectral, fase, resolução em
frequência ou filtro a partir de DE já suavizada. Inverter uma exponencial não
resolve a incompatibilidade. StandardScaler tampouco corrige bandas distintas.

**Rota recomendada:** obter a DE chinesa de 1 s do pacote multimodal SEED e sua
planilha/leitor, produzida pela mesma cadeia de FRA/GER, antes de treinar a rodada
de três bases. Verificar conteúdo e cadeia, não só o nome do arquivo. A página
oficial declara sua existência; ela não consta do inventário local. A coorte
candidata é a de 12 chineses (a página lista 1–5 e 8–14), não assumir os 15 da
comparação anterior. Não houve download, pedido externo ou contato com autores.

**Alternativa:** implementar DE comum a partir dos sinais SEED locais somente
depois de documentar a cadeia exata dos pacotes e comprovar equivalência. Se
não for possível, obter sinais FRA/GER e aplicar uma nova extração única às três
bases; esses sinais não estão nos pacotes locais. Qualquer extração futura usa
outro diretório e um novo protocolo. Não há pré-processamento autorizado agora.

Pode-se preparar um leitor e contratos de integridade FRA/GER com os arquivos
atuais. Um resultado somente FRA+GER seria outro escopo, a ser declarado, e
não deve ser apresentado como comparação das três bases.

Antes da execução, resolver: cadeia/bandas/log/suavização/unidades; correspondência
dos canais chineses; eventual seleção por autorrelato; origem das fronteiras de
trial e recortes; confirmar que normalização/LDS não ajustou parâmetros em pessoas
que serão teste. LDS restrito a uma pessoa inteira não mistura pessoas, mas
suavização com informação futura limita alegações de inferência em tempo real.
Se a origem de um desses itens não for recuperável, explicitar limitação ou
reduzir a pergunta; não preencher valores por suposição.

## Evidências e reprodução desta auditoria

Registros locais: `diagnostics/received-eeg-audit-20261106/`.

- `baseline.json`, `existing-local-changes.patch`: estado inicial e hashes dos três
  arquivos alterados anteriormente; `audit-validation.json` confirma preservação.
- `inventory.json`, `seed-mat-headers.json`, `received-npz.json`, `summary.json`:
  inventário, estruturas, finitude, contagens, runs e hashes novos de auditoria.
- `workbooks.json`: células originais com coordenadas e metadados XML das planilhas.
- `path-references.json`, `data-absolute-references.json`: ocorrências para auditoria
  de caminhos; são buscas textuais, não resolução automática de toda dependência.
- `pdf-integrity.json`, `*-pages.json` e `*-page-*.png`: comparação dos PDFs aos
  hashes existentes, leitura por página e oito páginas renderizadas para consulta.
- `*-official.html`, `*-official.txt`, `official-sources.json`: páginas oficiais
  consultadas nesta etapa; arquivos originais da resposta foram preservados.
- `checks.json`, logs e `installed-versions.json`: comandos, status e versões;
  manter a falha do primeiro launcher como parte da rastreabilidade.

Para repetir apenas a inspeção de pacotes, sem treinar, fornecer um diretório
**novo** para evitar sobrescrever evidências:

```bash
cd /home/dell-pedro/tcc/cross-dataset-eeg-emotion-recognition
.venv/bin/python tools/audit_received_eeg.py --output diagnostics/nova-auditoria-recebidos
```

O inspetor não substitui os preflights existentes. A inspeção das planilhas usou
XML/ZIP em leitura, sem execução de macros, alteração ou exportação do XLSX;
a leitura dos PDFs usou o runtime documental disponibilizado pelo aplicativo.
