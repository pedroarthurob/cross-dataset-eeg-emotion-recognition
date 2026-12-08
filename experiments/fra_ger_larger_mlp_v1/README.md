# Extensão exploratória: rede 128–64

Autorizada em 07/11/2026. Não altera nem repete os experimentos anteriores.
Compara uma rede de 48.259 parâmetros (310→128→64→3) com a regressão e a
rede 310→64→3 já congeladas. Usa as mesmas características de entropia
diferencial em janelas de 1 segundo, divisões externas e internas por pessoa,
amostras, padronização ajustada somente no treino, pesos de classe e controles
de volume. São oito participantes franceses e oito alemães.

Grade pré-fixada: Adam, taxa 0,001, lotes de 512, descarte aleatório de 30%
das ativações após cada camada interna, penalização dos pesos 0,01 ou 0,001.
Cada candidato roda 60 épocas com sementes 8 e 18 em duas divisões internas.
A configuração e uma época comum são escolhidas pela média da acurácia
balanceada por pessoa, primeiro por base e depois entre bases. Empates até
0,000001 favorecem o primeiro candidato e a primeira época. Reajuste final
nas seis pessoas disponíveis de cada base, com sementes 8, 18 e 28.

264 novos ajustes: 192 de seleção e 72 finais, em seis condições e quatro
divisões externas. Nenhuma previsão externa antes de todos os modelos finais
estarem congelados; nenhuma pontuação antes de todas as previsões congeladas.
As referências antigas são reutilizadas com hashes, sem reajustes.

O adaptador importa o motor anterior em um módulo privado e muda somente
seus caminhos e a fábrica da rede na memória deste processo. Os arquivos
anteriores não são modificados. O manifesto congela também o motor importado.
Execução no ambiente `.venv` do WSL: `run.py --stage freeze`, `preflight`,
`train`, `predict` e `score`; o padrão é somente preflight.

Limites: extensão motivada por resultados externos já observados, sem uma
nova população intocada. Mudam a arquitetura e o teto de épocas; não é uma
ablação isolada do tamanho. Não reproduz a adaptação não supervisionada do
artigo original. Não expandir a grade em função do teste. Intervalos por
reamostragem de pessoas são descritivos, com somente oito pessoas por base.
