"""Verify completed artifacts and describe seed/participant variation, no selection."""
import json, csv, hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import OUT, ROOT, CONDITIONS, SEEDS, metrics, save

def main():
    assert (OUT/'completed.json').exists()
    records=json.loads((OUT/'results.json').read_text())
    plan=json.loads((OUT/'plan.json').read_text())
    environment=json.loads((OUT/'environment.json').read_text())
    for filename,digest in environment['code_hashes'].items():
        assert hashlib.sha256((OUT/'code'/filename).read_bytes()).hexdigest()==digest
    rows=[]; validation=[]
    for r in records:
        folder=OUT/(r['condition'] if r['seed'] is None else f"{r['condition']}-seed{r['seed']}")
        if r['seed'] is not None:
            history=json.loads((folder/'history.json').read_text())
            selected=max(history,key=lambda h:h['validation']['mean_subject_balanced_accuracy'])
            assert selected['epoch']==r['epoch']
            checkpoint=torch.load(folder/'selected.pt',map_location='cpu')
            assert all(torch.isfinite(t).all() for state in checkpoint['states'] for t in state.values())
            validation.append({'condition':r['condition'],'seed':r['seed'],'epoch':r['epoch'],
                               'score':selected['validation']['mean_subject_balanced_accuracy']})
        for stage in ['train','source_test','target_direct','target_aligned']:
            a=np.load(folder/f'{stage}.npz')
            score=metrics(a['truth'],a['probabilities'].argmax(1),a['groups'])
            assert score==r[stage]
            for subject,m in score['by_subject'].items():
                rows.append({'condition':r['condition'],'seed':r['seed'],'stage':stage,'subject':subject,
                             **{k:m[k] for k in ['samples','accuracy','balanced_accuracy','macro_f1']}})
            # Whole-trial probabilities are a secondary DEAP metric, never used for selection.
            if stage in ['source_test','train']:
                trial_y=[]; trial_p=[]; trial_g=[]
                for s in np.unique(a['groups']):
                    mask=a['groups']==s
                    yy=a['truth'][mask].reshape(40,58)
                    assert (yy==yy[:,:1]).all()
                    trial_y.extend(yy[:,0]); trial_p.extend(a['probabilities'][mask].reshape(40,58,2).mean(1).argmax(1)); trial_g.extend([s]*40)
                r[stage+'_trial_average']=metrics(np.asarray(trial_y),np.asarray(trial_p),np.asarray(trial_g))
    with (OUT/'participant-metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary={}
    for condition in dict.fromkeys(r['condition'] for r in records):
        runs=[r for r in records if r['condition']==condition]
        summary[condition]={}
        for stage in ['train','source_test','source_test_trial_average','target_direct','target_aligned']:
            summary[condition][stage]={}
            for key in ['accuracy','balanced_accuracy','macro_f1','mean_subject_balanced_accuracy']:
                values=np.array([r[stage][key] for r in runs])
                summary[condition][stage][key]={'mean':float(values.mean()),'sd_across_seeds':float(values.std(ddof=1)) if len(values)>1 else None,'values':values.tolist()}
    save(OUT/'summary.json',summary)
    save(OUT/'trial-results.json',records)
    save(OUT/'validation-selection.json',validation)
    # Paired subject bootstrap, averaged over the same fixed three seeds first.
    # It is descriptive only: shared films and model training induce dependencies.
    rng=np.random.RandomState(20261026); pairs={}
    for left,right in [('original_psd','ce_psd'),('ce_psd','ce_logpsd')]:
        for stage in ['source_test','target_direct','target_aligned']:
            ls=[r for r in records if r['condition']==left]; rs=[r for r in records if r['condition']==right]
            people=sorted(ls[0][stage]['by_subject'])
            delta=np.array([[rs[i][stage]['by_subject'][s]['balanced_accuracy']-ls[i][stage]['by_subject'][s]['balanced_accuracy'] for s in people] for i in range(3)])
            person=delta.mean(0); boot=person[rng.randint(0,len(people),(10000,len(people)))].mean(1)
            pairs[f'{right}-minus-{left}/{stage}']={'mean_difference':float(person.mean()),'descriptive_subject_bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),'subject_ids':people,'per_subject_mean_difference':person.tolist(),'per_seed_mean_difference':delta.mean(1).tolist()}
    save(OUT/'paired-descriptive.json',{'warning':'Not a population confidence guarantee: one split, shared stimuli, three fixed seeds. No window bootstrap.','comparisons':pairs})
    labels=['Objetivo original / PSD','CE / PSD','CE / log-PSD']
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
    for ax,stages,title in [(axes[0],['train','source_test'],'DEAP: treino e participantes reservados'),(axes[1],['target_direct','target_aligned'],'SEED: transferência negativa/positiva')]:
        for j,(stage,color) in enumerate(zip(stages,['#476582','#c17c3a'])):
            values=[summary[c][stage]['mean_subject_balanced_accuracy']['mean']*100 for c in CONDITIONS]
            std=[summary[c][stage]['mean_subject_balanced_accuracy']['sd_across_seeds']*100 for c in CONDITIONS]
            names={'train':'Reavaliação de treino','source_test':'Teste: 6 participantes','target_direct':'Direta','target_aligned':'Covariância: transdutivo'}
            ax.bar(np.arange(3)+(j-.5)*.32,values,.32,yerr=std,color=color,label=names[stage],capsize=3)
        ax.axhline(50,color='gray',ls='--',lw=1); ax.set_xticks(range(3),labels,rotation=15,ha='right'); ax.set_ylim(0,100)
        ax.set_title(title,fontsize=11); ax.set_xlabel('Condição experimental'); ax.legend(fontsize=8); ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Balanceada média por participante (%)')
    fig.suptitle('Controles de origem: média de 3 sementes ± desvio-padrão',fontsize=13)
    fig.text(.5,.01,'Fonte: source-controls-20261026-v2 · 26/10/2026 · uma divisão por participante · época selecionada só no DEAP',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.94]); fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
    save(OUT/'verification.json',{'runs_verified':len(records),'prediction_metrics_recomputed':44,'selected_epochs_verified':9,'code_snapshot_hashes_verified':True,'finite_checkpoints':9,'participant_csv_rows':len(rows)})
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
