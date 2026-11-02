"""Verify temporal calibration metrics and describe paired learning curves."""
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import ROOT,OUT,CONDITIONS,N_PERM,save,digest,score

def main():
    completed=json.loads((OUT/'completed.json').read_text())
    records=json.loads((OUT/'results.json').read_text());null=json.loads((OUT/'null-results.json').read_text())
    for name,h in json.loads((OUT/'input-hashes.json').read_text()).items():assert digest(ROOT/name)==h
    for name,h in json.loads((OUT/'environment.json').read_text())['code_hashes'].items():assert digest(OUT/'code'/name)==h
    lookup={(r['subject'],r['condition'],r['representation'],r['permutation']):r for r in null}
    rows=[]
    for r in records:
        s,c,rep=r['subject'],r['condition'],r['representation']
        a=np.load(OUT/s/f'{rep}-{c}.npz');labels=np.load(OUT/s/f'{c}-labels.npz')
        assert score(labels['test_truth'],a['probabilities'])==r['real']
        for b in range(N_PERM):
            m=score(labels['null_test_labels'][b],a['null_probabilities'][b]);expected=lookup[(s,c,rep,b+1)]
            for unit in ['window','trial']:assert m[unit]==expected[unit]
        for unit in ['window','trial']:
            rows.append({'subject':s,'condition':c,'representation':rep,'unit':unit,'train_negative':r['train_class_counts'][0],
                         'train_positive':r['train_class_counts'][1],'single_class_training':r['single_class_training'],
                         **{k:r['real'][unit][k] for k in ['accuracy','balanced_accuracy','macro_f1']}})
    with (OUT/'participant-metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={};paired=[]
    for rep in ['published','full']:
        summary[rep]={}
        for condition in CONDITIONS:
            rr=[r for r in records if r['representation']==rep and r['condition']==condition]
            summary[rep][condition]={'single_class_training_subjects':[r['subject'] for r in rr if r['single_class_training']]}
            for unit in ['window','trial']:
                summary[rep][condition][unit]={}
                for metric in ['accuracy','balanced_accuracy','macro_f1']:
                    valid=[r for r in rr if r['real'][unit][metric] is not None]
                    values=np.array([r['real'][unit][metric] for r in valid])
                    null_values=np.array([[lookup[(r['subject'],condition,rep,b)][unit][metric] for r in valid] for b in range(1,N_PERM+1)])
                    null_means=null_values.mean(1)
                    summary[rep][condition][unit][metric]={'mean_person':float(values.mean()),'sd_person':float(values.std(ddof=1)),
                        'subjects':len(valid),'null_mean':float(null_means.mean()),'null_draw_means':null_means.tolist(),
                        'null_descriptive_p05_p95':np.quantile(null_means,[.05,.95]).tolist(),
                        'real_minus_null':float(values.mean()-null_means.mean()),
                        'majority_mean':float(np.mean([r['majority'][unit][metric] for r in valid]))}
        for left,right in [('first5','first10'),('first10','first20'),('first20','first30'),('first10','recent10'),('recent10','first30')]:
            for unit in ['window','trial']:
                differences=[];subject_ids=[]
                for s in sorted({r['subject'] for r in records}):
                    a=next(r for r in records if (r['subject'],r['representation'],r['condition'])==(s,rep,left))
                    b=next(r for r in records if (r['subject'],r['representation'],r['condition'])==(s,rep,right))
                    if a['real'][unit]['balanced_accuracy'] is None:continue
                    differences.append(b['real'][unit]['balanced_accuracy']-a['real'][unit]['balanced_accuracy']);subject_ids.append(s)
                paired.append({'representation':rep,'unit':unit,'contrast':right+' minus '+left,'mean_difference':float(np.mean(differences)),
                               'improved':int((np.array(differences)>0).sum()),'worsened':int((np.array(differences)<0).sum()),
                               'tied':int((np.array(differences)==0).sum()),'subjects':subject_ids,'differences':differences})
    save(OUT/'summary.json',summary);save(OUT/'paired.json',paired)
    save(OUT/'verification.json',{'real_evaluations_verified':len(records),'null_evaluations_verified':len(null),'float64_probabilities':True,
                                  'input_and_code_hashes_verified':True,'target_used':False})
    fig,axes=plt.subplots(1,2,figsize=(11,5.5),sharey=True)
    for ax,rep,title in zip(axes,['published','full'],['PSD publicada','Periodograma completo']):
        x=np.array([5,10,20,30]);vals=[];means=[];low=[];high=[]
        for c in ['first5','first10','first20','first30']:
            r=summary[rep][c]['trial']['balanced_accuracy'];vals.append(r['mean_person']*100);means.append(r['null_mean']*100)
            lo,hi=r['null_descriptive_p05_p95'];low.append(lo*100);high.append(hi*100)
        ax.plot(x,vals,'o-',color='#426c8c',label='Calibração desde o início');ax.plot(x,means,'--',color='#ad763f',label='Média dos controles circulares')
        ax.fill_between(x,low,high,color='#ad763f',alpha=.15,label='Faixa descritiva 5–95%')
        r=summary[rep]['recent10']['trial']['balanced_accuracy'];ax.scatter(10,100*r['mean_person'],marker='D',color='#557d58',s=55,label='10 trials imediatamente anteriores')
        ax.axhline(50,color='gray',lw=.8);ax.set_xticks(x);ax.set_xlabel('Trials rotulados de calibração (quantidade)');ax.set_title(title)
        ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Balanceada média por participante / trial (%)')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=8,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2)
    fig.suptitle('DEAP: teste fixo nas apresentações 31–40, calibração somente no passado')
    fig.text(.5,.01,'Fonte: temporal-controls-20261026 · 26/10/2026 · 32 participantes · 19 controles circulares por condição · faixa não é IC',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.79]);fig.savefig(OUT/'calibration-curve.png',dpi=180);plt.close(fig)
    lines=['# DEAP temporal — resultados numéricos','',
           'Médias com peso igual por participante. Todas as condições usam as mesmas apresentações finais 31–40 para teste. Macro-F1 em %. As faixas dos controles são descritivas, não intervalos de confiança.','']
    for rep in ['published','full']:
        lines+=['## '+rep,'']
        for condition in CONDITIONS:
            r=summary[rep][condition];lines+=['**'+condition+'**','']
            for unit in ['window','trial']:
                m=r[unit];b=m['balanced_accuracy'];lo,hi=b['null_descriptive_p05_p95']
                lines.append(f"- {unit}: acurácia {100*m['accuracy']['mean_person']:.2f}%; balanceada {100*b['mean_person']:.2f}%; macro-F1 {100*m['macro_f1']['mean_person']:.2f}%; balanceada nula {100*b['null_mean']:.2f}% (5–95%: {100*lo:.2f}–{100*hi:.2f}%); maioria BA {100*b['majority_mean']:.2f}%; n={b['subjects']}.")
            lines+=['- Calibração com classe única: '+(', '.join(r['single_class_training_subjects']) or 'nenhuma')+'.','']
    lines+=['## Diferenças pareadas em balanceada','']
    for p in paired:
        lines.append(f"- {p['representation']}, {p['unit']}, {p['contrast']}: {100*p['mean_difference']:+.2f} p.p.; {p['improved']} melhoraram, {p['worsened']} pioraram, {p['tied']} empataram.")
    lines+=['','Resultados individuais: `diagnostics/temporal-controls-20261026/participant-metrics.csv`. Probabilidades float64, rótulos deslocados e correspondência apresentação/vídeo nos NPZ por pessoa. Nenhum resultado SEED foi usado.','']
    (ROOT/'docs/temporal-controls-20261026-results.md').write_text('\n'.join(lines))
    print('verified',len(records),len(null))

if __name__=='__main__':main()
