"""Recompute metrics from saved predictions; summarize paired spectral controls."""
import csv, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import OUT, ROOT, save, metrics, digest

def folder_for(r):
    if r['model']=='neural': return OUT/f"neural-{'full' if r['representation']=='full' else 'published'}-seed{r['seed']}"
    return OUT/f"linear-{r['representation']}-{r['normalization']}-{r['split']}"

def main():
    assert (OUT/'completed.json').exists()
    results=json.loads((OUT/'results.json').read_text())
    assert len(results)==18
    env=json.loads((OUT/'environment.json').read_text())
    for name,h in env['code_hashes'].items(): assert digest(OUT/'code'/name)==h
    csvrows=[]
    for r in results:
        folder=folder_for(r)
        if r['model']=='neural':
            history=json.loads((folder/'history.json').read_text())
            selected=max(history,key=lambda h:h['validation']['mean_subject_balanced_accuracy'])
            assert selected['epoch']==r['epoch']
            ckpt=torch.load(folder/'selected.pt',map_location='cpu')
            assert all(torch.isfinite(v).all() for state in ckpt['states'] for v in state.values())
        for stage in ['train','validation','test']:
            a=np.load(folder/f'{stage}.npz'); p=a['probabilities'].argmax(1)
            assert metrics(a['truth'],p,a['groups'])==r[stage]
            for subject,m in r[stage]['by_subject'].items():
                csvrows.append({k:r[k] for k in ['model','representation','normalization','split','seed']}|
                               {'stage':stage,'subject':subject}|{k:m[k] for k in ['samples','accuracy','balanced_accuracy','macro_f1']})
            if stage=='test':
                yy=[]; pp=[]; gg=[]
                for subject in np.unique(a['groups']):
                    mask=a['groups']==subject; truth=a['truth'][mask].reshape(40,58)
                    assert (truth==truth[:,:1]).all()
                    yy.extend(truth[:,0]); pp.extend(a['probabilities'][mask].reshape(40,58,2).mean(1).argmax(1)); gg.extend([subject]*40)
                r['test_trial']=metrics(np.asarray(yy),np.asarray(pp),np.asarray(gg))
    with (OUT/'participant-metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0])); writer.writeheader(); writer.writerows(csvrows)
    groups={}
    for model,norm in [('neural','minmax'),('linear','minmax'),('linear','log')]:
        for rep in ['published','full']:
            rows=[r for r in results if (r['model'],r['normalization'],r['representation'])==(model,norm,rep)]
            key=f'{model}-{norm}-{rep}'; groups[key]={}
            for stage in ['train','validation','test','test_trial']:
                groups[key][stage]={}
                for metric in ['accuracy','balanced_accuracy','macro_f1','mean_subject_balanced_accuracy']:
                    values=np.array([r[stage][metric] for r in rows])
                    groups[key][stage][metric]={'mean':float(values.mean()),'sd':float(values.std(ddof=1)),'values':values.tolist(),
                                             'variation':'initialization/order seeds on one split' if model=='neural' else 'overlapping participant splits, not independent replicates'}
    pairs=[]
    for r in results:
        if r['representation']!='full': continue
        baseline=next(b for b in results if b['representation']=='published' and all(b[k]==r[k] for k in ['model','normalization','split','seed']))
        pairs.append({k:r[k] for k in ['model','normalization','split','seed']}|
                     {'delta_test_person_ba':r['test']['mean_subject_balanced_accuracy']-baseline['test']['mean_subject_balanced_accuracy'],
                      'delta_validation_person_ba':r['validation']['mean_subject_balanced_accuracy']-baseline['validation']['mean_subject_balanced_accuracy'],
                      'by_subject':{s:r['test']['by_subject'][s]['balanced_accuracy']-baseline['test']['by_subject'][s]['balanced_accuracy'] for s in r['test']['by_subject']}})
    save(OUT/'summary.json',groups); save(OUT/'paired.json',pairs); save(OUT/'trial-results.json',results)
    save(OUT/'verification.json',{'evaluations_recomputed':54,'neural_selections_checked':6,'finite_checkpoints':6,'participant_rows':len(csvrows),'target_used':False,'code_snapshot_hashes_checked':True})
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),sharey=True)
    for ax,(model,norm,title) in zip(axes,[('neural','minmax','Rede / min–max'),('linear','minmax','Logística / min–max'),('linear','log','Logística / log')]):
        rows=[p for p in pairs if p['model']==model and p['normalization']==norm]
        values=[100*p['delta_test_person_ba'] for p in rows]
        labels=[str(p['seed'] if model=='neural' else p['split']) for p in rows]
        ax.bar(range(3),values,color='#486c88'); ax.axhline(0,color='gray',lw=1)
        ax.set_xticks(range(3),labels); ax.set_xlabel('Semente de treino' if model=='neural' else 'Semente da divisão')
        ax.set_title(title); ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Δ balanceada média por participante (p.p.)')
    fig.suptitle('DEAP: periodograma completo menos PSD publicada — teste por participante')
    fig.text(.5,.01,'Fonte: spectral-controls-20261026 · 26/10/2026 · redes: uma divisão, três sementes · lineares: três divisões sobrepostas',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.92]); fig.savefig(OUT/'paired-comparison.png',dpi=180); plt.close(fig)
    lines=['# Resultados numéricos da comparação espectral — DEAP','',
           'Gerado por `experiments/spectral_controls_20261026/summarize.py`. Todos os percentuais abaixo se referem ao teste DEAP. Macro-F1 também é expresso em %.', '',
           'Para redes, média ± desvio entre três sementes na mesma divisão. Para modelos lineares, média ± desvio entre três divisões sobrepostas; não representa incerteza entre observações independentes.','']
    for key,r in groups.items():
        def fmt(metric):
            m=r['test'][metric]; return f"{100*m['mean']:.2f}% ± {100*m['sd']:.2f}".replace('.',',')
        lines.append(f"- **{key}:** acurácia {fmt('accuracy')}; balanceada agregada {fmt('balanced_accuracy')}; macro-F1 {fmt('macro_f1')}; balanceada média por participante {fmt('mean_subject_balanced_accuracy')}.")
    lines+=['','## Diferenças pareadas: completa menos publicada','']
    for p in pairs:
        lines.append(f"- {p['model']}/{p['normalization']}, divisão {p['split']}, semente {p['seed']}: teste {100*p['delta_test_person_ba']:+.2f} p.p.; validação {100*p['delta_validation_person_ba']:+.2f} p.p.")
    lines+=['','As métricas individuais estão em `diagnostics/spectral-controls-20261026/participant-metrics.csv`; matrizes de confusão em `results.json`; previsões em cada diretório de execução. `trial-results.json` inclui a avaliação secundária por trial (média das probabilidades das 58 janelas).','',
            'Não houve carregamento ou avaliação do SEED. Nenhuma representação foi escolhida pelo alvo. Os testes por participante são exploratórios, pois o projeto já analisou esses participantes anteriormente.','']
    (ROOT/'docs/spectral-controls-20261026-results.md').write_text('\n'.join(lines))
    for key,r in groups.items(): print(key,'test_person_BA',r['test']['mean_subject_balanced_accuracy'])
    print('PAIRS',json.dumps(pairs))

if __name__=='__main__':main()
