# Comparação principal — versão vigente v2

Leia `../../docs/main-comparison-protocol-v2.md`. Substitui v1 antes de treinar:
treino em DEAP, SEED e mistura; três controles de volume igual; pessoas de teste
reservadas em ambos os bancos. Diagnósticos encerrados. Não iniciar na bateria.

No terminal WSL, a partir de `/home/dell-pedro/tcc/EmotionRecognitionUDA`:

```bash
# Verificação leve; NÃO treina:
.venv/bin/python experiments/main_comparison_v2/prepare.py
.venv/bin/python experiments/main_comparison_v2/run.py --stage preflight
.venv/bin/python -m unittest discover -s experiments/main_comparison_v2 -p 'test_*.py'

# Somente quando for iniciar os treinamentos com alimentação externa:
mkdir -p diagnostics/main-comparison-v2
.venv/bin/python -u experiments/main_comparison_v2/run.py --stage train >> diagnostics/main-comparison-v2/train.log 2>&1

# Após treino completo, sem alterar configurações:
.venv/bin/python -u experiments/main_comparison_v2/run.py --stage predict >> diagnostics/main-comparison-v2/predict.log 2>&1
.venv/bin/python -u experiments/main_comparison_v2/run.py --stage score >> diagnostics/main-comparison-v2/score.log 2>&1
```

Execute cada etapa após verificar o sucesso da anterior. Não há início agendado
ou processo em segundo plano nesta preparação. O mesmo comando train retoma
ajustes concluídos; o ajuste interrompido recomeça. Não usar processos simultâneos.
Para acompanhar: `tail -f diagnostics/main-comparison-v2/train.log` em outro terminal.

`prepare.py --freeze` é usado uma única vez para criar o desenho; depois use sem
argumentos. Não apagar locks para contornar divergência. Modelos e previsões têm
locks separados. `results.json` inclui métricas detalhadas, resumos e contrastes
da mistura; a interpretação e redação final do TCC serão feitas após a execução.

Estimativa inicial, sem benchmark: reservar 8–24 horas com carregador; atualizar
pela duração real dos primeiros ajustes. Há 330 ajustes planejados, não promessa
de tempo. Preflight e testes não validam desempenho ou execução completa em GPU.
