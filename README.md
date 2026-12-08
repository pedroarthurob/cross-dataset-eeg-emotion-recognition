# Mistura Supervisionada de Bases de EEG no Reconhecimento de Emoções Independente de Participante (`SEED-FRA` e `SEED-GER`)

Trabalho de Conclusão de Curso (TCC) — Ciência da Computação (UASC/UFCG)  
**Aluno:** Pedro Arthur de Oliveira Barreto  
**Orientador:** Prof. Eanes Torres Pereira

---

## 1. Pergunta de pesquisa e escopo

Este estudo empírico de Aprendizado de Máquina investiga se **combinar dados de duas bases de EEG (`SEED-FRA` e `SEED-GER`) durante o treinamento melhora o reconhecimento de emoções em participantes inéditos**, em comparação com treinar apenas na própria base do participante avaliado.

> **Nota importante de escopo:** este trabalho **não** realiza uma comparação causal entre culturas ou idiomas. Como os estímulos audiovisuais e idiomas diferem entre `SEED-FRA` e `SEED-GER`, as diferenças observadas não são atribuídas à cultura. O problema investigado é estritamente de **Aprendizado de Máquina sob mudança de domínio entre bases** (*multi-dataset supervised pooling*).

## 2. Por que a comparação é controlada e justa

Para isolar o efeito da composição do conjunto de treinamento sem vazamento de dados:

1. **Conjunto de teste idêntico:** modelos treinados somente em `FRA`, somente em `GER` e na mistura `FRA + GER` são avaliados exatamente nos **mesmos participantes inéditos assistindo aos mesmos filmes**. Apenas os dados de treinamento mudam.
2. **Separação estrita por participante (4 divisões externas):** todas as sessões e janelas de uma mesma pessoa ficam juntas. Em cada uma das 4 divisões, 2 participantes `FRA` e 2 participantes `GER` ficam reservados para teste, de modo que todas as 16 pessoas são avaliadas exatamente uma vez fora do treino.
3. **Sem vazamento de pré-processamento ou seleção:** padronização (`StandardScaler`), pesos de classe e escolha de hiperparâmetros/épocas (via validação cruzada interna por participante) usam exclusivamente os dados de desenvolvimento.
4. **Controle de volume (`full` vs. `equal`):** além do regime com todos os trechos disponíveis (`full`), todas as composições são comparadas sob **volume igualado** (`equal`), com exatamente o mesmo número total de janelas de 1 s no treino (sendo metade `FRA` e metade `GER` na mistura). Isso separa o efeito da diversidade da mistura do simples aumento na quantidade de dados.

---

## 3. Dados e representação

- **Bases:** `SEED-FRA` (8 participantes, 24 sessões, 80.880 janelas) e `SEED-GER` (8 participantes, 20 sessões, 70.200 janelas), totalizando **16 participantes, 44 sessões e 151.080 janelas de 1 segundo**.
- **Atributos:** características de Entropia Diferencial (DE) pré-extraídas em **62 canais × 5 bandas de frequência** (`delta`, `theta`, `alpha`, `beta`, `gamma`) = **310 atributos por janela**.
- **Tarefa:** classificação supervisionada de **3 classes** (`0` negativa, `1` neutra, `2` positiva).
- **Métrica principal:** **acurácia balanceada por janela**, calculada individualmente para cada participante e depois promediada entre os 8 participantes de cada base. O classificador majoritário tem referência de **33,33%**.

---

## 4. Resumo dos resultados (4 etapas experimentais)

Todas as etapas seguiram protocolos congelados antes da avaliação final e passaram por auditoria independente de isolamento, padronização e reprodução das previsões.

### 4.1 Comparação principal: acurácia balanceada média por pessoa (%)

| Modelo / Etapa | Regime | Teste FRA: só FRA | Teste FRA: só GER | Teste FRA: **FRA+GER** | Δ FRA (Mistura − FRA) | Teste GER: só FRA | Teste GER: só GER | Teste GER: **FRA+GER** | Δ GER (Mistura − GER) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Logística fixa (`C=1`)** | `full` | 41,67 | 37,82 | **41,00** | −0,68 pp (3/8) | 37,13 | 39,97 | **38,63** | −1,34 pp (4/8) |
| **1. Logística fixa (`C=1`)** | `equal` | 41,85 | 37,88 | **41,07** | −0,78 pp (3/8) | 37,11 | 40,03 | **38,80** | −1,23 pp (5/8) |
| **2A. Logística selecionada** | `full` | 44,00 | 40,20 | **47,42** | **+3,42 pp** (6/8) | 39,19 | 40,80 | **45,54** | **+4,74 pp** (7/8) |
| **2A. Logística selecionada** | `equal` | 44,35 | 40,22 | **44,49** | +0,14 pp (4/8) | 39,14 | 40,81 | **43,14** | +2,33 pp (5/8) |
| **2B. MLP pequena (`64`)** | `full` | 42,40 | 43,05 | **46,98** | **+4,58 pp** (7/8) | 40,46 | 42,66 | **43,48** | +0,82 pp (4/8) |
| **2B. MLP pequena (`64`)** | `equal` | 43,09 | 43,94 | **47,12** | **+4,03 pp** (6/8) | 40,75 | 43,68 | **43,70** | +0,02 pp (4/8) |
| **3. MLP maior (`128→64`)** | `full` | 41,65 | 43,50 | **46,77** | +5,11 pp (7/8) | 40,33 | 41,14 | **42,76** | +1,61 pp (5/8) |
| **3. MLP maior (`128→64`)** | `equal` | 43,21 | 43,49 | **47,08** | +3,87 pp (7/8) | 42,15 | 40,76 | **43,12** | +2,35 pp (5/8) |

*Notas: `full` = todos os trechos disponíveis; `equal` = mesmo número total de janelas no treino. Os valores entre parênteses indicam quantos dos 8 participantes melhoraram com a mistura. Nas MLPs, reporta-se a média de 3 sementes por participante antes da média entre pessoas. Baseline majoritário = 33,33%.*

![Comparação de regularização e rede pequena em FRA e GER](results/fra-ger-regularization-mlp-v1/comparison.png)

### 4.2 Etapa 4: Alinhamento de covariância com Deep CORAL (sobre a MLP pequena na mistura)

| Teste e Regime | MLP pequena (sem alinhamento) | MLP pequena + Deep CORAL | Diferença (CORAL − Controle) | Intervalo descritivo 95% | Melhoraram |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FRA — `full`** | 46,98% | 46,60% | −0,38 pp | [−1,77; +0,90] | 3/8 |
| **FRA — `equal`** | 47,12% | 47,10% | −0,02 pp | [−0,89; +0,97] | 4/8 |
| **GER — `full`** | 43,48% | 43,60% | +0,12 pp | [−1,13; +1,43] | 4/8 |
| **GER — `equal`** | 43,70% | 42,93% | −0,77 pp | [−2,05; +0,15] | 2/8 |

![Efeito do alinhamento Deep CORAL em FRA e GER](results/fra-ger-deep-coral-v1/comparison.png)

---

## 5. Principais achados

1. **A mistura não gera ganho automático:** sem ajuste de regularização (`C=1`), a regressão logística sofreu forte sobreajuste (~99% no treino vs. ~40–42% no teste) e a mistura teve desempenho ligeiramente inferior ao treino isolado.
2. **A regularização destrava ganhos seletivos com a mistura:** selecionando regularização mais forte em validação por participante (`C=0,0001` escolhido em 17/24 divisões), a mistura superou o treino isolado nas duas bases no regime `full` (+3,42 pp no FRA e +4,74 pp no GER).
3. **O benefício depende da base, do modelo e do volume:** sob volume igualado (`equal`), o ganho da MLP pequena manteve-se no FRA (+4,03 pp, 6/8 participantes), mas foi praticamente nulo no GER (+0,02 pp).
4. **Mais capacidade ou alinhamento Deep CORAL não superaram modelos mais simples:** tanto a MLP maior (`310→128→64→3`, até 60 épocas) quanto a penalização Deep CORAL ficaram abaixo ou empatadas com a MLP pequena e a logística regularizada nas misturas.

---

## 6. Estrutura do repositório

```text
docs/
├── received-eeg-audit-20261106.md                   # Auditoria das planilhas, canais e NPZ recebidos
├── fra-ger-logistic-v1-results-20261106.md          # Etapa 1: Regressão logística fixa (C=1)
├── fra-ger-logistic-training-gap-20261107.md        # Diagnóstico de sobreajuste treino vs. teste
├── fra-ger-regularization-mlp-v1-results-20261107.md# Etapa 2: Regularização selecionada + MLP pequena
├── fra-ger-larger-mlp-v1-results-20261107.md        # Etapa 3: MLP maior (128-64)
└── fra-ger-deep-coral-v1-results-20261107.md        # Etapa 4: Alinhamento Deep CORAL
experiments/
├── fra_ger_logistic_v1/                             # Código, protocolo, splits e testes da Etapa 1
├── fra_ger_regularization_mlp_v1/                   # Código, protocolo, splits e testes da Etapa 2
├── fra_ger_larger_mlp_v1/                           # Código, protocolo e testes da Etapa 3
└── fra_ger_deep_coral_v1/                           # Código, protocolo e testes da Etapa 4
results/
├── fra-ger-logistic-v1/                             # Métricas (CSV/JSON) e gráficos da Etapa 1
├── fra-ger-regularization-mlp-v1/                   # Métricas (CSV/JSON) e gráficos da Etapa 2
├── fra-ger-larger-mlp-v1/                           # Métricas (CSV/JSON) e gráficos da Etapa 3
└── fra-ger-deep-coral-v1/                           # Métricas (CSV/JSON) e gráficos da Etapa 4
tools/
└── audit_received_eeg.py                            # Leitor seguro das planilhas e arquivos NPZ
references/
└── references.bib                                   # Referências bibliográficas em BibTeX
```

## 7. Reprodutibilidade e dados

Os conjuntos de dados brutos/pré-extraídos (`SEED-FRA` e `SEED-GER`) **não são distribuídos neste repositório** por restrições de licença dos autores originais (BCMI/SJTU). Para reproduzir os experimentos localmente:

1. Obtenha `SEED-FRA` e `SEED-GER` junto ao [laboratório BCMI/SJTU](https://bcmi.sjtu.edu.cn/home/seed/) e posicione-os em `data/SEED-FRA/` e `data/SEED-GER/`.
2. Instale o ambiente Python 3.10 com `requirements.txt` (PyTorch/CUDA + scikit-learn).
3. Consulte o `README.md` de cada diretório em `experiments/fra_ger_*/` para executar testes unitários, `preflight` e treinamento.

*Nota de histórico:* experimentos exploratórios iniciais envolvendo `DEAP` e `SEED` (reprodução de UDA e comparação binária em PSD) foram preservados em branch de arquivo separado para manter este repositório focado no estudo final do TCC.
