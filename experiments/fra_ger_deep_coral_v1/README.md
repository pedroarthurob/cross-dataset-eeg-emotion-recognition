# Rede pequena com e sem Deep CORAL

Autorizada em 07/11/2026. Usa somente características de entropia diferencial
de 1 segundo, as divisões por pessoa e as amostras já congeladas. Nenhum
arquivo anterior é modificado. O padrão do executor é somente preflight.

Comparação primária: mistura completa e mistura com volume igual, rede
310→64→3, ReLU, descarte aleatório de 30%, Adam 0,001, lotes de 512, até 30
épocas. Mesmo embaralhamento de linhas e mesma perda de classificação com
pesos de classe nos dois braços. Ambas as bases têm rótulos de treino:
esta é regularização de uma mistura supervisionada, não reprodução do
protocolo não supervisionado do artigo. Referências FRA/GER isoladas e
regressão são reutilizadas, sem acrescentar dados à condição isolada.

Deep CORAL significa alinhamento de correlações em redes profundas.
Referência: Sun e Saenko (2016), https://arxiv.org/html/1607.01719v1,
seção 3.1, equações 1–3, e seção 3.2, equação 6.
Calcula-se a covariância amostral não viesada das 64 ativações após ReLU
e antes do descarte aleatório, separando os exemplos FRA e GER do mesmo
lote. Perda CORAL = soma dos quadrados da diferença das covariâncias /
(4 × 64²). Objetivo = classificação ponderada + lambda × perda CORAL.
Lotes com menos de dois exemplos de uma base usam somente classificação;
a quantidade é registrada. Não há alinhamento com validação ou teste.

Grade pré-fixada de penalização dos pesos: 0,01 e 0,001. Braço controle:
lambda=0. Braço CORAL: lambda=0,1; 1; 10. Seleção independente por braço
de uma configuração e época comum às duas bases, pela média de acurácia
balanceada por participante, primeiro por base, depois entre bases,
divisões internas e sementes. Empates até 0,000001 favorecem o primeiro
candidato (penalização mais forte, depois menor lambda) e a época anterior.
Internamente, duas divisões por participante e sementes 8/18; reajustes
finais com sementes 8/18/28. Mesmas quatro divisões externas já utilizadas.

Orçamento: 256 ajustes de seleção e 48 finais = 304. Os dois braços usam
as mesmas linhas, classes, escalas e inicializações. O braço CORAL tem
mais candidatos porque testa três intensidades; essa diferença de busca
é declarada, e também serão comparados candidatos com intensidade fixa.
Uma verificação sintética exige que lambda=0 reproduza o motor anterior.
Todos os modelos finais devem ser congelados antes das previsões externas;
todas as previsões congeladas antes das métricas. Não ampliar a grade com
base nos resultados externos. Salvar todos os candidatos, mesmo se piorarem.

Limites: escolha desta extensão motivada por testes já vistos; somente oito
pessoas por base; filmes não reservados entre pessoas; receita das
características parcialmente desconhecida. Intervalos são descritivos.
Reduzir diferenças de covariância não garante preservar a informação de
emoção. Não atribuir resultados a cultura ou idioma como causas isoladas.

Execução no Python `.venv` do WSL: `run.py --stage freeze`, `preflight`,
`train`, `predict`, `score`. Fontes, dependências, manifestos e protocolo
são congelados antes do primeiro ajuste real.
