"""Verification and separate-cohort summaries; no condition selection."""
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import OUT,ROOT,BLOCKS,BUDGETS,PERMS,save,digest,score

def main():
    assert (OUT/'completed.json').exists()
    real=json.loads((OUT/'results.json').read_text());null=json.loads((OUT/'null-results.json').read_text())
    plan=json.loads((OUT/'plan.json').read_text());lock=json.loads((OUT/'confirmation-lock.json').read_text())
    assert digest(OUT/'plan.json')==lock['plan_sha256']
    assert digest(OUT/'development-results.json')==lock['development_results_sha256']
    for name,h in lock['code_hashes'].items():assert digest(OUT/'code'/name)==h
    for name,h in json.loads((OUT/'input-hashes.json').read_text()).items():assert digest(ROOT/name)==h
    cache={};ys={};flat=[]
    for r in real:
        s,rep,k,b=r['subject'],r['representation'],r['budget'],r['block']
        key=(s,rep,k)
        if s not in ys:ys[s]=np.load(OUT/s/'order.npz')['labels']
        if key not in cache:
            with np.load(OUT/s/f'{rep}-{k}.npz') as arrays:
                cache[key]={name:arrays[name] for name in ['probabilities','null_train_shift_probabilities']}
        p=cache[key]['probabilities'].reshape(30,58,2)[BLOCKS[b]-10].reshape(-1,2)
        assert score(ys[s][BLOCKS[b]],p)==r['real']
        for unit in ['window','trial']:
            flat.append({x:r[x] for x in ['subject','phase','representation','budget','block']}|{'unit':unit}|{m:r['real'][unit][m] for m in ['accuracy','balanced_accuracy','macro_f1']})
    for r in null:
        s,rep,k,b=r['subject'],r['representation'],r['budget'],r['block']
        p=cache[(s,rep,k)]['null_train_shift_probabilities'][r['train_shift']-1].reshape(30,58,2)[BLOCKS[b]-10].reshape(-1,2)
        m=score(np.roll(ys[s][BLOCKS[b]],r['test_shift']),p)
        for unit in ['window','trial']:assert m[unit]==r[unit]
    with (OUT/'participant-metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    rl={(r['subject'],r['representation'],r['budget'],r['block']):r for r in real}
    nl={(r['subject'],r['representation'],r['budget'],r['block'],r['permutation']):r for r in null}
    summary=[];person_rows=[]
    for phase,subjects in plan['cohorts'].items():
        for rep in ['published','full']:
            for budget in BUDGETS:
                for block in ['all',*BLOCKS]:
                    blocks=list(BLOCKS) if block=='all' else [block]
                    for unit in ['window','trial']:
                        for metric in ['accuracy','balanced_accuracy','macro_f1']:
                            observed=[];baseline=[];controls=[];people=[];valid_counts=[]
                            for s in subjects:
                                valid=[b for b in blocks if rl[(s,rep,budget,b)]['real'][unit][metric] is not None]
                                if not valid:continue
                                value=np.mean([rl[(s,rep,budget,b)]['real'][unit][metric] for b in valid])
                                observed.append(value);people.append(s);valid_counts.append(len(valid))
                                baseline.append(np.mean([rl[(s,rep,budget,b)]['majority'][unit][metric] for b in valid]))
                                controls.append([np.mean([nl[(s,rep,budget,b,pi)][unit][metric] for b in valid]) for pi in range(1,PERMS+1)])
                                if block=='all':person_rows.append({'phase':phase,'subject':s,'representation':rep,'budget':budget,'unit':unit,'metric':metric,'mean_blocks':float(value),'eligible_blocks':len(valid)})
                            a=np.array(observed);p=np.array(controls).mean(0)
                            summary.append({'phase':phase,'representation':rep,'budget':budget,'block':block,'unit':unit,'metric':metric,
                                            'mean_person':float(a.mean()),'sd_person':float(a.std(ddof=1)),'subjects':people,'eligible_blocks_by_subject':valid_counts,
                                            'null_mean':float(p.mean()),'null_draw_means':p.tolist(),'null_descriptive_p05_p95':np.quantile(p,[.05,.95]).tolist(),
                                            'real_minus_null':float(a.mean()-p.mean()),'majority_mean':float(np.mean(baseline))})
    save(OUT/'summary.json',summary);save(OUT/'person-mean-blocks.json',person_rows)
    pairs=[]
    for phase,subjects in plan['cohorts'].items():
        for rep in ['published','full']:
            for unit in ['window','trial']:
                differences=[];ids=[]
                for s in subjects:
                    a=next((r for r in person_rows if (r['subject'],r['representation'],r['budget'],r['unit'],r['metric'])==(s,rep,5,unit,'balanced_accuracy')),None)
                    b=next((r for r in person_rows if (r['subject'],r['representation'],r['budget'],r['unit'],r['metric'])==(s,rep,10,unit,'balanced_accuracy')),None)
                    if a is None or b is None:continue
                    differences.append(b['mean_blocks']-a['mean_blocks']);ids.append(s)
                d=np.array(differences)
                pairs.append({'phase':phase,'representation':rep,'unit':unit,'contrast':'10 minus5','mean_difference':float(d.mean()),'subjects':ids,
                              'differences':d.tolist(),'improved':int((d>1e-12).sum()),'worsened':int((d< -1e-12).sum()),'tied':int((abs(d)<=1e-12).sum())})
    save(OUT/'paired-budget.json',pairs)
    def get(phase,rep,budget,block,unit,metric):return next(r for r in summary if all(r[k]==v for k,v in locals_filter(phase,rep,budget,block,unit,metric).items()))
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    for ax,rep,title in zip(axes,['published','full'],['PSD publicada','Periodograma completo']):
        for k,color in [(5,'#426c8c'),(10,'#a77035')]:
            rr=[get('confirmation',rep,k,b,'trial','balanced_accuracy') for b in BLOCKS]
            ax.plot(range(3),[100*r['mean_person'] for r in rr],'o-',color=color,label=f'{k} trials: real')
            ax.plot(range(3),[100*r['null_mean'] for r in rr],'--',color=color,label=f'{k} trials: controle circular')
        ax.axhline(50,color='gray',lw=.8);ax.set_xticks(range(3),list(BLOCKS));ax.set_xlabel('Apresentações no bloco futuro');ax.set_title(title);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Balanceada média por participante / trial (%)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,fontsize=8)
    fig.suptitle('DEAP: coorte de confirmação separada, calibração inicial fixa')
    fig.text(.5,.01,'Fonte: temporal-confirmation-20261026 · 26/10/2026 · BA por bloco exclui apenas testes com classe única; contagens no relatório',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.79]);fig.savefig(OUT/'confirmation-blocks.png',dpi=180);plt.close(fig)
    save(OUT/'verification.json',{'real_block_evaluations_verified':len(real),'null_block_evaluations_verified':len(null),
                                'protocol_lock_verified':True,'input_and_code_hashes_verified':True,'target_used':False})
    lines=['# Confirmação temporal DEAP — resultados numéricos','',
           'Todos os resultados são médias por pessoa. Em “all”, primeiro se calcula a média dos blocos elegíveis dentro da pessoa; depois a média das pessoas. Macro-F1 em %. Nenhuma configuração é selecionada.','']
    for phase in plan['cohorts']:
        lines+=['## '+phase,'']
        for rep in ['published','full']:
            for k in BUDGETS:
                rr={m:get(phase,rep,k,'all','trial',m) for m in ['accuracy','balanced_accuracy','macro_f1']};ba=rr['balanced_accuracy']
                lo,hi=ba['null_descriptive_p05_p95']
                lines.append(f"- **{rep}, {k} trials, média dos blocos:** acurácia {100*rr['accuracy']['mean_person']:.2f}%; balanceada {100*ba['mean_person']:.2f}%; macro-F1 {100*rr['macro_f1']['mean_person']:.2f}%; BA controle {100*ba['null_mean']:.2f}% (faixa descritiva 5–95% {100*lo:.2f}–{100*hi:.2f}%); pessoas {len(ba['subjects'])}.")
                for b in BLOCKS:
                    r=get(phase,rep,k,b,'trial','balanced_accuracy')
                    lines.append(f"  - Bloco {b}: balanceada {100*r['mean_person']:.2f}%; controle {100*r['null_mean']:.2f}%; pessoas elegíveis {len(r['subjects'])}.")
        lines.append('')
    lines+=['## Contrastes de orçamento','']
    for p in pairs:lines.append(f"- {p['phase']}, {p['representation']}, {p['unit']}, 10 menos 5: {100*p['mean_difference']:+.2f} p.p.; {p['improved']} melhoraram, {p['worsened']} pioraram, {p['tied']} empataram.")
    lines+=['','Faixas de controles são descritivas, não intervalos de confiança. Participantes e dados já foram analisados anteriormente; confirmação é interna e exploratória. Probabilidades, métricas por pessoa/janela/trial, elegibilidade e hashes em `diagnostics/temporal-confirmation-20261026/`.','']
    (ROOT/'docs/temporal-confirmation-20261026-results.md').write_text('\n'.join(lines))
    print('verified',len(real),len(null))

def locals_filter(phase,rep,budget,block,unit,metric):
    return {'phase':phase,'representation':rep,'budget':budget,'block':block,'unit':unit,'metric':metric}

if __name__=='__main__':main()
