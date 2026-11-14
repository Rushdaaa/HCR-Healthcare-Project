"""Evaluate the frozen HCR gate; select threshold on validation only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix,
                             accuracy_score, average_precision_score, roc_auc_score)
from hcr_gate import hcr_gate_probability, _gate, MODEL_PATH

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets' / 'healthcare'
OUT = ROOT / 'results' / 'gate'
TAGS = ['AC','US','FA','EX','TR','WB','IN']
BASE = 0.53  # frozen original configuration, not current mutable config


def load_data(path):
    df = pd.read_excel(path) if path.suffix == '.xlsx' else pd.read_csv(path)
    if df.empty or df['content'].isna().any() or df['content'].astype(str).str.strip().eq('').any():
        raise ValueError(f'Empty requirement text: {path}')
    if not df[TAGS].isin([0, 1]).all().all():
        raise ValueError(f'Invalid HCR labels: {path}')
    df = df.copy()
    df['true_hcr'] = df[TAGS].max(axis=1).astype(int)
    df['p_hcr'] = [hcr_gate_probability(t) for t in df['content'].astype(str)]
    if not np.isfinite(df['p_hcr']).all() or not df['p_hcr'].between(0,1).all():
        raise ValueError('Invalid gate probabilities')
    return df


def metrics(df, threshold):
    y = df['true_hcr'].to_numpy()
    pred = (df['p_hcr'].to_numpy() >= threshold).astype(int)
    p,r,f,_ = precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=threshold, n=len(y), positives=int(y.sum()), negatives=int((y==0).sum()),
                precision=p, recall=r, f1=f, accuracy=accuracy_score(y,pred),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if list(_gate().classes_) != [0,1]:
        raise ValueError('Runtime gate expects class order [0,1]')
    paths = {'validation': DATA/'cchit_validation.csv', 'cchit_test': DATA/'cchit_test.csv',
             'supplemental_test': DATA/'supplemental_synthetic_test.xlsx'}
    print('Scoring validation...',flush=True)
    val = load_data(paths['validation'])
    thresholds = sorted(set([round(i/100,2) for i in range(5,96,5)] + [BASE]))
    sweep = pd.DataFrame([metrics(val,t) for t in thresholds])
    # Max binary F1; ties: higher recall, then closest to baseline, then lower threshold.
    sweep['distance_to_baseline'] = (sweep.threshold-BASE).abs()
    best = float(sweep.sort_values(['f1','recall','distance_to_baseline','threshold'],
                                   ascending=[False,False,True,True]).iloc[0].threshold)
    sweep.to_csv(OUT/'validation_threshold_sweep.csv',index=False)
    manifest = {'baseline_threshold':BASE,'selected_threshold':best,
                'selection':'validation binary F1; ties higher recall, closest to baseline, lower threshold',
                'model_sha256':hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
                'dataset_sha256':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}}
    (OUT/'configuration.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Frozen selected threshold: {best:.2f}',flush=True)
    rows=[]; coverage=[]; ranking=[]
    for name,path in paths.items():
        print(f'Evaluating {name}...',flush=True)
        df=val.copy() if name=='validation' else load_data(path)
        y=df.true_hcr
        ranking.append(dict(dataset=name,average_precision=average_precision_score(y,df.p_hcr),
                            roc_auc=roc_auc_score(y,df.p_hcr)))
        for label,t in [('baseline',BASE),('selected',best)]:
            pred=(df.p_hcr>=t).astype(int)
            df[f'pred_{label}']=pred
            df[f'error_{label}']=np.select([(y==1)&(pred==0),(y==0)&(pred==1)],['FN','FP'],default='')
            rows.append(dict(dataset=name,configuration=label,**metrics(df,t)))
            for tag in TAGS:
                mask=df[tag]==1; support=int(mask.sum()); passed=int(pred[mask].sum())
                coverage.append(dict(dataset=name,configuration=label,tag=tag,support=support,
                                     passed=passed,blocked=support-passed,gate_recall=passed/support if support else np.nan))
        df.to_csv(OUT/f'{name}_predictions.csv',index=False)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'gate_metrics.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'category_gate_coverage.csv',index=False)
    pd.DataFrame(ranking).to_csv(OUT/'ranking_metrics.csv',index=False)
    print(result.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f'Outputs: {OUT}')

if __name__=='__main__':
    main()
