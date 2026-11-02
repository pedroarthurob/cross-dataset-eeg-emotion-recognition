"""Verify and summarize individual calibration versus matched cross-person predictions."""
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import OUT,ROOT,SPECTRAL,SPLITS,PERMUTATIONS,save,digest,score,fit,normalize_features
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def main():
    completed=json.loads((OUT/'completed.json').read_text())
    records=json.loads((OUT/'results.json').read_text())
    null=json.loads((OUT/'permutation-results.json').read_text())
    cross=json.loads((OUT/'matched-cross-person.json').read_text())
    for name,h in json.loads((OUT/'environment.json').read_text())['code_hashes'].items(): assert digest(OUT/'code'/name)==h
    for name,h in json.loads((OUT/'input-hashes.json').read_text()).items(): assert digest(ROOT/name)==h
    lookup={(r['subject'],r['split'],r['representation'],r['permutation']):r for r in null}
    repairs=[]
    repair_dir=OUT/'verification-repairs'; repair_dir.mkdir(exist_ok=True)
    for r in records:
        s=r['subject']; split=r['split']; rep=r['representation']
        a=np.load(OUT/s/f'{rep}-{split}.npz'); spec=np.load(OUT/s/f'split-{split}.npz')
        assert score(a['truth'],a['real_probabilities'])==r['real']
        for b in range(PERMUTATIONS):
            recalculated=score(spec['permuted_trial_labels'][b][spec['test']],a['permuted_probabilities'][b])
            expected=lookup[(s,split,rep,b+1)]
            if any(recalculated[unit]!=expected[unit] for unit in ['window','trial']):
                # Float32 storage can round near-0.5 probabilities into ties. Preserve
                # originals; deterministically refit only the affected null model.
                path=(ROOT/f'data/DEAP/preprocessed/PSD_sub_{s}.npy' if rep=='published' else SPECTRAL/f'features/PSD_full_sub_{s}.npy')
                x=normalize_features(np.load(path)); ids=np.repeat(np.arange(40),58)
                train_mask=np.isin(ids,spec['train']); test_mask=np.isin(ids,spec['test'])
                scaler=StandardScaler().fit(x[train_mask])
                with threadpoolctl_one_thread():
                    model=fit(scaler.transform(x[train_mask]),np.repeat(spec['permuted_trial_labels'][b][spec['train']],58))
                    precise=model.predict_proba(scaler.transform(x[test_mask]))
                np.testing.assert_array_equal(precise.astype('float32'),a['permuted_probabilities'][b])
                corrected=score(spec['permuted_trial_labels'][b][spec['test']],precise)
                for unit in ['window','trial']: assert corrected[unit]==expected[unit]
                np.savez_compressed(repair_dir/f'{s}-{rep}-{split}-{b+1}.npz',probabilities_float64=precise)
                repairs.append({'subject':s,'representation':rep,'split':split,'permutation':b+1,
                                'reason':'float32 storage rounding; refit matches stored float32 probabilities exactly and restores original float64 metrics',
                                'from_float32':recalculated,'from_float64':corrected})
    save(OUT/'precision-verification.json',repairs)
    subjects=sorted({r['subject'] for r in records}); summary={}; participant_rows=[]
    for rep in ['published','full']:
        summary[rep]={}
        for unit in ['window','trial']:
            summary[rep][unit]={}
            for metric in ['accuracy','balanced_accuracy','macro_f1']:
                real=[]; perm=[]; train=[]; majority=[]
                for s in subjects:
                    rr=[r for r in records if r['subject']==s and r['representation']==rep]
                    real.append(np.mean([r['real'][unit][metric] for r in rr]))
                    train.append(np.mean([r['train_resubstitution'][unit][metric] for r in rr]))
                    majority.append(np.mean([r['majority'][unit][metric] for r in rr]))
                    perm.append([np.mean([lookup[(s,split,rep,b)][unit][metric] for split in SPLITS]) for b in range(1,PERMUTATIONS+1)])
                real=np.asarray(real); perm=np.asarray(perm); null_means=perm.mean(0)
                summary[rep][unit][metric]={'real_mean_person':float(real.mean()),'real_sd_person':float(real.std(ddof=1)),
                    'train_resubstitution_mean_person':float(np.mean(train)),'majority_mean_person':float(np.mean(majority)),
                    'null_mean':float(null_means.mean()),'null_global_draws':null_means.tolist(),
                    'null_descriptive_p05_p95':np.quantile(null_means,[.05,.95]).tolist(),
                    'real_minus_null_mean':float(real.mean()-null_means.mean()),
                    'subjects_above_own_null_mean':int((real>perm.mean(1)).sum())}
                for i,s in enumerate(subjects):
                    participant_rows.append({'subject':s,'representation':rep,'unit':unit,'metric':metric,
                                             'real_mean_splits':real[i],'null_mean':perm[i].mean(),'train_mean_splits':train[i],
                                             'real_minus_null':real[i]-perm[i].mean()})
    matched=[]
    for group_split in [20261026,20261027,20261028]:
        for rep in ['published','full']:
            selected=[r for r in cross if r['group_split']==group_split and r['representation']==rep]
            for unit in ['window','trial']:
                for metric in ['accuracy','balanced_accuracy','macro_f1']:
                    within=np.mean([r['within'][unit][metric] for r in selected]); other=np.mean([r['cross'][unit][metric] for r in selected])
                    matched.append({'group_split':group_split,'representation':rep,'unit':unit,'metric':metric,
                                    'within_mean_person':float(within),'cross_mean_person':float(other),'paired_delta':float(within-other),
                                    'subjects':sorted({r['subject'] for r in selected})})
    save(OUT/'summary.json',summary); save(OUT/'matched-summary.json',matched)
    with (OUT/'participant-summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(participant_rows[0]));writer.writeheader();writer.writerows(participant_rows)
    detailed=[]
    for r in records:
        for unit in ['window','trial']:
            detailed.append({k:r[k] for k in ['subject','split','representation']}|{'unit':unit}|{k:r['real'][unit][k] for k in ['accuracy','balanced_accuracy','macro_f1','samples']})
    with (OUT/'participant-split-metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(detailed[0]));writer.writeheader();writer.writerows(detailed)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
    for ax,unit,title in zip(axes,['window','trial'],['Avaliação por janela','Avaliação por trial inteiro']):
        for i,rep in enumerate(['published','full']):
            r=summary[rep][unit]['balanced_accuracy']; low,high=np.array(r['null_descriptive_p05_p95'])*100; center=100*r['null_mean']
            ax.scatter(i,100*r['real_mean_person'],s=65,color='#426c8c',label='Rótulos reais' if i==0 else None)
            ax.errorbar(i+.12,center,yerr=[[center-low],[high-center]],fmt='s',color='#b2783d',capsize=5,label='Permutações: média e faixa 5–95%' if i==0 else None)
        ax.axhline(50,color='gray',ls='--',lw=1); ax.set_xticks([0,1],['PSD publicada','Periodograma completo']);ax.set_xlim(-.4,1.5);ax.set_ylim(40,75)
        ax.set_xlabel('Representação');ax.set_title(title);ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Balanceada média por participante (%)'); axes[1].legend(fontsize=8,loc='upper left')
    fig.suptitle('DEAP: calibração individual com 30 trials, teste em 10 trials reservados')
    fig.text(.5,.015,'Fonte: individual-controls-20261026 · 26/10/2026 · 32 pessoas · média de 3 divisões por pessoa · 19 permutações, faixa descritiva',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.92]);fig.savefig(OUT/'individual-vs-permutation.png',dpi=180);plt.close(fig)
    save(OUT/'verification.json',{'real_evaluations_recomputed':len(records),'null_evaluations_recomputed':len(null),'float32_storage_cases_verified_by_refit':len(repairs),'code_and_input_hashes_checked':True,'target_used':False})
    lines=['# Diagnóstico individual DEAP — resultados numéricos','',
           'Médias de métricas por participante: primeiro média das três divisões dentro de cada pessoa, depois média das 32 pessoas. Não são métricas agregadas de todas as janelas. Macro-F1 expresso em %.','',
           'Os intervalos abaixo são percentis descritivos de 19 médias globais de permutação, não intervalos de confiança nem teste confirmatório. As divisões e janelas são dependentes.','']
    for rep in ['published','full']:
        lines+=['## '+rep,'']
        for unit in ['window','trial']:
            lines+=['**'+unit+'**','']
            for metric in ['accuracy','balanced_accuracy','macro_f1']:
                r=summary[rep][unit][metric];lo,hi=r['null_descriptive_p05_p95']
                lines.append(f"- {metric}: real {100*r['real_mean_person']:.2f}%; permutado {100*r['null_mean']:.2f}% (faixa 5–95%: {100*lo:.2f}–{100*hi:.2f}%); diferença {100*r['real_minus_null_mean']:+.2f} p.p.; maioria {100*r['majority_mean_person']:.2f}%.")
            lines.append('')
    lines+=['## Comparações nas mesmas pessoas e mesmos trials de teste','',
            'within: modelo com 30 trials rotulados da própria pessoa; cross: modelo congelado treinado em 20 outras pessoas. Mesma regressão e representação, mas volumes e distribuição de treino diferentes. Resultados são descritivos, não um efeito causal isolado.','']
    for r in matched:
        if r['metric']=='balanced_accuracy':
            lines.append(f"- {r['group_split']}, {r['representation']}, {r['unit']}: individual {100*r['within_mean_person']:.2f}%; entre pessoas {100*r['cross_mean_person']:.2f}%; diferença {100*r['paired_delta']:+.2f} p.p.")
    lines+=['','Evidências: `diagnostics/individual-controls-20261026/`; métricas detalhadas em `participant-split-metrics.csv`, médias por pessoa em `participant-summary.csv`, todos os rótulos permutados e probabilidades nos NPZ por pessoa.','']
    (ROOT/'docs/individual-controls-20261026-results.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2));print('MATCHED',json.dumps(matched))

def threadpoolctl_one_thread(): return threadpool_limits(limits=1)

if __name__=='__main__':main()
