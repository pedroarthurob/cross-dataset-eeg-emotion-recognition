# Estabilidade da mistura entre divisões de participantes — extensão exploratória v1

Autorizada em 02/11/2026 após analisar a validação da comparação principal v2.
Não substitui a rodada principal e não consulta seus resultados/previsões de teste.

Pergunta: o efeito da mistura 50/50, com volume igual, reaparece quando mudamos
as pessoas usadas em treino e validação dentro do desenvolvimento?

- Somente as 26 pessoas DEAP e 12 SEED do desenvolvimento original.
- Teste original excluído: DEAP 19/08/27/25/32/04; SEED 3/2/10.
- Três novas partições, sementes 2026110201, 2026110202, 2026110203.
  Em cada banco, permutar IDs de desenvolvimento ordenados numericamente e
  dividir em três folds (DEAP 9/9/8, SEED 4/4/4). Não estratificar por labels.
- Todas as sessões/trials/janelas de uma pessoa permanecem juntas.
- DEAP isolado, SEED isolado e mistura 50/50, com o mesmo N de treino em cada
  fold: N = 2 * floor(min(janelas DEAP, janelas SEED)/2). Mistura usa N/2 de cada.
- Mesma PSD, labels recuperados DEAP, alinhamento de canais, min–max por janela,
  amostragem sem labels e scaler ajustado somente ao pool efetivo de treino da v2.
- Mesmo MLP 160→128→64→2, dropout 0,2; Adam, weight_decay 0,0005;
  batch 256, pesos globais inversos de classe, 30 épocas fixas.
- LRs 0,001 e 0,0003 analisadas separadamente, sementes de inicialização 8 e 18.
  Não selecionar LR/época vencedora. Todos os ajustes terminam na época 30.
- 3 partições × 3 folds × 3 condições × 2 LRs × 2 sementes = **108 ajustes**.
- Um trabalho GPU por vez, até quatro threads CPU, CUDA determinístico.

Registrar curvas por banco/pessoa na validação, loss de treino/validação com pesos
calculados somente no treino e BA por pessoa no treino em modo eval. Loss de treino
em eval difere da loss observada em minibatches com dropout; ambas são identificadas.
Métricas no treino são diagnóstico, não evidência de generalização.

Comparação principal: BA média por participante na época 30, por banco e LR.
Primeiro promediar sementes dentro de pessoa, reunir validações out-of-fold da
mesma partição e comparar mistura menos cada banco isolado de forma pareada.
Reportar cada partição e cada fold, além de deltas por pessoa nas três partições.
Resumos entre partições são descritivos: são as mesmas pessoas repetidas, não
114 pessoas independentes. Não fazer p-valores, bootstrap de janelas ou selecionar
a partição mais favorável. Não usar estas validações como novo teste externo.

Esta extensão foi motivada após a rodada original; é exploratória. Há apenas 12
pessoas SEED no desenvolvimento e todos os dados de desenvolvimento já foram usados
em seleção. Novas partições não apagam a exposição histórica nem o teste original.
Não produzir novos refits finais ou previsões do teste original nesta extensão.

## Execução WSL

```bash
.venv/bin/python experiments/mixing_robustness_v1/run.py --stage freeze
.venv/bin/python -m unittest discover -s experiments/mixing_robustness_v1 -p 'test_*.py'
.venv/bin/python experiments/mixing_robustness_v1/run.py --stage preflight
.venv/bin/python -u experiments/mixing_robustness_v1/run.py --stage train
.venv/bin/python experiments/mixing_robustness_v1/run.py --stage summarize
.venv/bin/python experiments/mixing_robustness_v1/run.py --stage monitor
```

Freeze recusa substituir lock existente. Preflight não treina. Execução verifica
hashes do código, desenho, dependências locais e entradas de desenvolvimento.
Locks de processo impedem duplicação e bloqueiam o launcher da rodada principal.
Concluídos são reutilizados; ajuste interrompido reinicia desde a época 1. Falha
registrada bloqueia continuação e resumo: investigar antes de qualquer emenda.
Arquivos em `diagnostics/mixing-robustness-v1/`; fechar monitor não interrompe treino.
