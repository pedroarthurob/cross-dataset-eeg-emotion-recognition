"""Create the detailed, versionable numerical report from verified summaries."""
import json
from run import ROOT, OUT

def fmt(value):
    text=f"{100*value['mean']:.2f}%"
    if value['sd_across_seeds'] is not None: text+=f" ± {100*value['sd_across_seeds']:.2f} p.p."
    return text.replace('.',',').replace('p,p,','p.p.')

def main():
    summary=json.loads((OUT/'summary.json').read_text())
    labels={'original_psd':'Objetivo original / PSD','ce_psd':'CE / PSD','ce_logpsd':'CE / log-PSD',
            'linear_ce_psd':'Logística / PSD','linear_ce_logpsd':'Logística / log-PSD'}
    lines=['# Resultados numéricos — controles de origem de 26/10/2026','',
           'Gerado por `experiments/source_controls_20261026/write_results.py` a partir de `diagnostics/source-controls-20261026-v2/summary.json`.', '',
           'Média ± desvio-padrão das três sementes para redes; uma solução determinística para cada regressão logística. Todos os percentuais incluem macro-F1 expresso em %. As métricas agregadas são por janela; a média por participante aparece separadamente.','',
           '[Interpretação e protocolo](source-controls-20261026.md). Nenhuma variante foi escolhida pelo resultado alvo.','']
    for stage,title in [('source_test','Teste DEAP: seis participantes reservados'),('target_direct','SEED negativo/positivo: transferência direta'),('target_aligned','SEED negativo/positivo: alinhamento de covariância transdutivo')]:
        lines += ['## '+title,'']
        for condition,r in summary.items():
            m=r[stage]
            lines += [f"- **{labels[condition]}:** acurácia {fmt(m['accuracy'])}; balanceada {fmt(m['balanced_accuracy'])}; macro-F1 {fmt(m['macro_f1'])}; balanceada média por participante {fmt(m['mean_subject_balanced_accuracy'])}."]
        lines.append('')
    lines += ['## Reavaliação de treino e unidade trial','',
              'Treino é ressubstituição nos 20 participantes usados para aprender, não validação. Trial DEAP agrega probabilidades de 58 janelas; continua sendo teste em seis participantes, com unidade distinta da janela.','']
    for condition,r in summary.items():
        lines += [f"- **{labels[condition]}:** treino, balanceada média por participante {fmt(r['train']['mean_subject_balanced_accuracy'])}; teste por trial, balanceada média por participante {fmt(r['source_test_trial_average']['mean_subject_balanced_accuracy'])}."]
    lines += ['', '## Comparador majoritário','',
              'A classe positiva é escolhida pela maioria do treino DEAP. No teste DEAP: acurácia 65,00%, balanceada 50,00%, macro-F1 39,39%. No SEED: 51,10%, 50,00% e 33,82%, respectivamente.','',
              '## Resultados individuais e verificação','',
              '`diagnostics/source-controls-20261026-v2/participant-metrics.csv` contém 616 linhas com métricas por participante, modelo, semente e etapa. `results.json` inclui matrizes de confusão. As previsões estão nos NPZ de cada execução.','',
              '`verification.json` confirma recálculo de 44 avaliações, nove escolhas de época e nove checkpoints finitos, além dos hashes das cópias de código. `paired-descriptive.json` mantém diferenças pareadas por participante e intervalos descritivos de bootstrap; eles não corrigem estímulos compartilhados nem substituem novas divisões.','']
    (ROOT/'docs/source-controls-20261026-results.md').write_text('\n'.join(lines))

if __name__=='__main__':main()
