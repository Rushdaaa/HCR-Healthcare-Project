"""Recombine verified saved predictions; no model training or live inference."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
TAGS = 'AC US FA EX TR WB IN'.split()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    out = ROOT / 'results' / 'integrated'
    out.mkdir(parents=True, exist_ok=True)
    summaries, metrics = [], []
    for dataset, gate_name, primary in [('cchit','cchit','US EX TR WB'), ('synthetic','supplemental','AC FA IN')]:
        g = pd.read_csv(ROOT / 'results/gate' / f'{gate_name}_test_predictions.csv').set_index('id')
        for exp, gate_col, gate_tau, tag_tau in [('A','pred_baseline',.53,.65), ('D','pred_selected',.10,.25)]:
            s = pd.read_csv(ROOT / 'results/subcategory' / exp / f'experiment_{exp}_{dataset}_predictions.csv').set_index('id')
            require(g.index.is_unique and s.index.is_unique and set(g.index)==set(s.index), 'ID mismatch')
            s = s.loc[g.index]
            require(g[['content']+TAGS].equals(s[['content']+TAGS]), 'Text or label mismatch')
            y = g[TAGS].to_numpy()
            p = s[[t+'_predicted' for t in TAGS]].to_numpy()
            require(np.array_equal(p,s[[t+'_probability' for t in TAGS]].to_numpy()>=tag_tau), 'Subtag threshold mismatch')
            require(np.array_equal(g[gate_col],g.p_hcr>=gate_tau), 'Gate threshold mismatch')
            require(np.array_equal(g.true_hcr,y.any(axis=1)), 'Binary label mismatch')
            for name,q in [('original_ungated' if exp=='A' else 'adapted_ungated',p), ('original_integrated' if exp=='A' else 'enhanced_integrated',p*g[gate_col].to_numpy()[:,None])]:
                pr,re,f1,support = precision_recall_fscore_support(y,q,zero_division=0)
                ix = [TAGS.index(t) for t in primary.split()]
                summaries.append(dict(dataset=dataset,configuration=name,n=len(y),primary_tags=primary,macro_precision=pr[ix].mean(),macro_recall=re[ix].mean(),macro_f1=f1[ix].mean(),false_positive_labels=int(((q==1)&(y==0)).sum()),false_negative_labels=int(((q==0)&(y==1)).sum())))
                for i,t in enumerate(TAGS):
                    metrics.append(dict(dataset=dataset,configuration=name,tag=t,precision=pr[i],recall=re[i],f1=f1[i],support=support[i],false_positives=int(((q[:,i]==1)&(y[:,i]==0)).sum()),false_negatives=int(((q[:,i]==0)&(y[:,i]==1)).sum())))
                rows=g.reset_index()[['id','content']+TAGS+['p_hcr']].copy()
                rows['gate_pass']=g[gate_col].to_numpy() if name.endswith('integrated') else 1
                for i,t in enumerate(TAGS): rows[t+'_predicted']=q[:,i]
                rows.to_csv(out/f'{dataset}_{name}_predictions.csv',index=False)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'integrated_summary.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'integrated_per_tag.csv',index=False)
    print(summary.to_string(index=False))

if __name__=='__main__': main()
