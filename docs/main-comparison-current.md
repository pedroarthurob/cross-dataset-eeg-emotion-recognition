# Protocolo vigente

O protocolo vigente é [v2 — treinamento com datasets separados e mesclados](main-comparison-protocol-v2.md).

A v1 foi substituída antes de iniciar qualquer treinamento da comparação principal:
ela tratava transferência direta como centro do TCC, mas o objetivo correto é
comparar DEAP, SEED e DEAP+SEED no treinamento. Os arquivos v1 foram preservados.

Executor e instruções: `experiments/main_comparison_v2/README.md`.
