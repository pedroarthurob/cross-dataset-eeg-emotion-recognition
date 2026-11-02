# Alternativas ao DEAP e interpretação dos resultados — 21/10/2026

Para o objetivo informado de investigar misturas de dados de diferentes
contextos culturais/linguísticos, a primeira candidata é **SEED-FRA**,
com **SEED-GER** como opção adicional. A escolha considera afinidade com o
SEED já obtido oficialmente e com a pergunta do TCC. Não pressupõe que a
substituição reproduza o experimento SEED–DEAP ou melhore o desempenho.

| Base | Evidência relevante | Acesso e adequação |
|---|---|---|
| [SEED-FRA](https://bcmi.sjtu.edu.cn/home/seed/seed-FRA.html) | Oito participantes franceses, 62 canais, estímulos em francês; emoções positiva, neutra e negativa. | Solicitação à equipe SEED; candidata prioritária para combinar com o SEED chinês. |
| [SEED-GER](https://bcmi.sjtu.edu.cn/home/seed/seed-GER.html) | Oito participantes alemães, 62 canais e as mesmas três categorias; o artigo informa filmes em inglês. | Mesma equipe e formulário. Acrescenta outra população, mas não representa estímulos em alemão. |
| [DREAMER](https://zenodo.org/records/546113) | Depósito dos autores com 23 participantes e avaliações de valência, ativação e dominância; EEG de 14 canais. | Arquivos restritos, com pedido de acesso no Zenodo. Requer mudar a montagem comum e a dimensão de entrada do modelo. |
| [FACED](https://doi.org/10.7303/syn50614194) | Depósito dos autores com 123 participantes, nove categorias e sinais/características disponíveis em modalidades separadas. | Candidata para uma amostra maior, mas os participantes são falantes nativos de chinês; não acrescenta a diversidade linguística pretendida ao SEED. Acesso aos arquivos requer conta. |

A publicação primária do [FACED](https://doi.org/10.1038/s41597-023-02650-w)
descreve os registros, rótulos e formatos. O número de eletrodos de aquisição
não deve ser tratado automaticamente como número de canais EEG úteis: há
referências mastoides e diferenças na montagem. É necessário conferir nomes
de canais em qualquer integração.

## Por que priorizar SEED-FRA

A documentação oficial disponibiliza sinais brutos `.cnt`, a 1.000 Hz, e
características DE previamente calculadas. Esses formatos exigem um leitor e
pré-processamento próprios. O projeto atual usa PSD com cinco bandas e 32
canais selecionados, formando 160 entradas; o modelo fixa essa dimensão em
`model.py`. Reutilizar DE pronto como se fosse PSD mudaria a representação.

Uma integração comparável precisa verificar os eletrodos comuns e sua ordem,
segmentar ensaios a partir dos eventos, definir filtragem e reamostragem,
reconstruir PSD com o mesmo protocolo nos dois domínios e mapear os rótulos
explicitamente. Para manter o problema binário atual, excluir neutros em
ambos os conjuntos. Oito participantes limitam a avaliação entre pessoas;
muitas janelas da mesma pessoa não aumentam o número de participantes.

O artigo [Liu et al., 2022](https://doi.org/10.1088/1741-2552/ac5c8d)
já investiga reconhecimento de emoções entre chineses, alemães e franceses.
Os próprios autores também descrevem esse estudo na
[IEEE Brain](https://brain.ieee.org/newsletter/2022-issue-2/an-affective-computing-aspect-on-similarities-and-differences-in-emotion-recognition-with-eeg-and-eye-movements-among-chinese-german-and-french-people/).
É uma referência pertinente para o TCC. Não foi estabelecido nesta pesquisa
que variar proporções seja uma contribuição inédita; isso requer revisar
o trabalho relacionado e seu protocolo completo.

O [PDF disponibilizado pelos autores na SJTU](https://bcmi.sjtu.edu.cn/home/blu/papers/2022/2022-3.pdf)
foi baixado e lido, especialmente seções 4.1–4.3. Ele esclarece um problema
documental da página GER: o experimento alemão usou **18 filmes em inglês** e
teve 20 sessões efetivamente coletadas, com duas ou três sessões por pessoa.
O experimento francês teve 21 filmes e três sessões por participante. O texto
da página GER contém trechos aparentemente copiados da FRA, inclusive idioma
e contagens, e não deve prevalecer sobre esses detalhes do artigo.

O estudo intercultural usa 12 participantes chineses da parte multimodal do
SEED, enquanto o projeto local usa os 15 do SEED original. Seus resultados
também não são uma referência automaticamente equivalente para a nova
combinação. O texto descreve seleção por relato de emoção e intensidade;
o conteúdo e os metadados recebidos precisam ser conferidos antes da análise.

O idioma do filme, a origem dos participantes e os demais aspectos da coleta
devem ser registrados separadamente. Nacionalidade não é uma medida isolada
de cultura e a comparação não determina por si só um efeito causal da língua.

## O que foi verificado sobre acesso

O [formulário oficial](https://bcmi.sjtu.edu.cn/ApplicationForm/apply_form/)
e as páginas FRA/GER responderam HTTP 200 em verificações diretas nesta data.
Algumas aberturas pela ferramenta de pesquisa falharam por timeout, embora
o cliente HTTP tenha obtido as páginas. Portanto, há uma rota de solicitação
que carregou; não foi testada aprovação, envio de email ou descarga dos dados.

O formulário pede email institucional, informações do orientador para
estudantes, licença assinada e escolha dos datasets. A autorização anterior
para o SEED não deve ser presumida como autorização para FRA/GER. O próximo
passo é conferir o acesso já concedido e, se necessário, solicitar
explicitamente SEED-FRA e SEED-GER pelo mesmo canal institucional.

O registro DREAMER exige pedido de acesso. Os metadados FACED no Synapse
foram consultados, mas a descarga anônima não foi autorizada. Nenhuma dessas
duas bases foi apresentada como download imediato sem cadastro.

### Verificação aprofundada do DREAMER

Depois da pergunta sobre país e língua, foi obtido o [manuscrito completo
no host institucional antigo da UWS](https://myresearchspace.uws.ac.uk/ws/portalfiles/portal/53642872/2017_03_19_Katsigiannis_et_al_DREAMER_accepted.pdf).
Na seção III.A e Tabela II, páginas 3–4 do artigo (4–5 do PDF com capa),
os autores descrevem os voluntários e os 23 registros aproveitados, com
idade e sexo. **Não informam nacionalidade, língua materna nem origem
cultural dos participantes.** O texto também não explicita o idioma de
apresentação dos filmes, áudio ou legendas. Os títulos dos filmes não
bastam para inferir esses atributos.

Foi lida ainda a documentação DREAMER v1.0.2 em [cópia disponibilizada pelo
BrainHack](https://github.com/brainhack-school2020/Biosignal-Emotions-BHS-2020/blob/master/docs/DREAMER_info.pdf).
Ela descreve os campos de cada participante como `Age`, `Gender`, `EEG`,
`ECG`, `ScoreValence`, `ScoreArousal` e `ScoreDominance`, sem país ou língua.
A cópia não foi autenticada contra o arquivo restrito do Zenodo; é uma
corroboração documental, com essa limitação de procedência.

Assim, a origem institucional na Escócia/Reino Unido não permite classificar
os voluntários como escoceses, britânicos ou nativos de inglês. A conclusão
é que esses atributos **não estão documentados nas fontes consultadas**,
não que nunca tenham sido coletados. Usar DREAMER para uma comparação
cultural/linguística definida exigiria esclarecimento dos responsáveis.

PDF, texto extraído, fonte e hashes desta verificação foram preservados em
`diagnostics/dreamer-verification-20261021/`. O artigo oficial tem SHA-256
`b01ff68e7fe202229124486be556440a50be121ebd06a605449fd52f548a9720`.

## O que significavam os aproximadamente 50%

A explicação anterior se referia a um **diagnóstico supervisionado dentro
do DEAP**, com participantes inteiros reservados para teste e rótulos da
referência externa. Não era o percentual do desempenho publicado no artigo.

| Modelo / base no teste entre participantes | Acurácia comum | Balanceada global | Média da balanceada por pessoa |
|---|---:|---:|---:|
| Rede dos autores / DEAP referência | 57,94% | 50,59% | 50,38% |
| Regressão logística / DEAP referência | 56,90% | 55,83% | 50,41% |
| Rede dos autores / SEED | 64,64% | 65,00% | 65,00% |

A balanceada dá o mesmo peso ao acerto de cada classe. Em uma tarefa binária,
um classificador que sempre responde a mesma classe obtém 50% nessa métrica
quando ambas as classes estão presentes. A média por pessoa evita que a
agregação esconda diferenças de proporção das classes entre participantes.
São resultados de um corte e uma semente; não demonstram que o dataset ou
o reconhecimento por EEG sejam intrinsecamente incapazes de generalizar.

Os números diretamente associados à primeira tentativa completa de reprodução
são outros:

| Direção | Acurácia publicada no manuscrito | Acurácia local com PC-TTA |
|---|---:|---:|
| SEED → DEAP | 59,68% | 32,05% |
| DEAP → SEED | 67,44% | 49,17% |

Referência do [manuscrito aberto](https://arxiv.org/html/2411.12852v1).
Os resultados locais acima são históricos, com os rótulos locais que depois
apresentaram inconsistência. Há também diferenças de protocolo e código;
essa tabela registra o afastamento observado, sem atribuir toda a diferença
à procedência dos dados.

Uma reavaliação posterior SEED → DEAP, sem PC-TTA e com referência externa,
deu 61,75% de acurácia comum e 49,96% de balanceada. Naquela coleção, responder
sempre positivo daria 63,125% de acurácia comum. Assim, ultrapassar 59,68%
em uma condição diferente não basta para afirmar reprodução útil.

Resultados detalhados e condições preservadas:
[auditoria](audit-20261018.md),
[primeira execução SEED → DEAP](reproduction-results.md) e
[primeira execução DEAP → SEED](reproduction-deap-to-seed.md).

Esta investigação alterou apenas documentação. Não iniciou novas integrações,
solicitações externas ou treinamentos.
