# Escopo desta publicação

Esta publicação é uma cópia do código atual, protocolos, testes, documentação e pequenos resumos de métricas do projeto local. O histórico Git é novo porque o histórico anterior continha datasets, incluindo um arquivo DEAP de aproximadamente 103 MB. O checkout e o histórico anteriores foram preservados no ambiente de trabalho; nenhum dataset foi apagado.

## Origem e atribuição

Base: https://github.com/RyersonMultimediaLab/EmotionRecognitionUDA

O método e a implementação original pertencem aos autores citados no README. As adaptações, auditorias e experimentos locais estão documentados neste projeto. Esta publicação não representa uma reprodução bem-sucedida do desempenho publicado e não acrescenta uma licença abrangente ao código original.

## Conteúdo excluído

Datasets brutos, sinais, rótulos por exemplo, características pré-processadas, planilhas de origem, checkpoints, modelos treinados, scalers, caches, logs, previsões por janela, ambientes virtuais e exportações locais não fazem parte da publicação. O `.gitignore` bloqueia essas categorias. Os JSONs em `results/` contêm métricas derivadas, inclusive agregados por participante, e não exemplos de treino.

O pequeno `diagnostics/main-comparison-v1-plan/input-reference.json` contém apenas caminhos e hashes e é uma exceção explícita: o verificador do protocolo congelado depende dele. Os arquivos de desenho e seus hashes foram preservados, sem alterá-los para simular uma verificação bem-sucedida em outro ambiente.

## Como reproduzir

Siga o README e os protocolos em `experiments/`. Obtenha os dados pelos canais apropriados, prepare os arquivos e use as versões fixadas. A recuperação dos rótulos DEAP depende da planilha auditada, que não é redistribuída aqui. Sem as entradas externas correspondentes, os preflights devem falhar; os testes sintéticos podem ser executados sem EEG real.

Os resumos publicados foram movidos para `results/` para não serem confundidos com saídas de uma nova execução. Os executores continuam gravando em `diagnostics/`. Para usar scripts que analisam logs e checkpoints, é necessário restaurar os artefatos externos correspondentes em seus caminhos originais. Os relatórios em `docs/` preservam referências históricas a esses artefatos locais.
