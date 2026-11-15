"""Verify actual clause inference against saved integrated HCR predictions.
Run separately for baseline and enhanced profiles. No training or speech API calls.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from config import HCR_PROFILE, TAU_HCR, TAU_TAG, HCR_MODEL_FILENAME
from main_stream import classify_text_clause
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
TAGS = 'AC US FA EX TR WB IN'.split()
TOL = 1e-5

def main():
    out = ROOT / 'results' / 'runtime_verification'
    out.mkdir(parents=True, exist_ok=True)
    profile = HCR_PROFILE
    exp, configuration = ('A', 'original_integrated') if profile == 'baseline' else ('D', 'enhanced_integrated')
    summaries = []
    for dataset, primary in [('cchit', 'US EX TR WB'), ('synthetic', 'AC FA IN')]:
        saved = pd.read_csv(ROOT / 'results/integrated' / f'{dataset}_{configuration}_predictions.csv')
        sub = pd.read_csv(ROOT / 'results/subcategory' / exp / f'experiment_{exp}_{dataset}_predictions.csv').set_index('id')
        if not saved.id.is_unique or not sub.index.is_unique or set(saved.id) != set(sub.index):
            raise ValueError('Saved prediction IDs do not align')
        rows = []
        for i, r in enumerate(saved.itertuples(index=False), 1):
            expected = {t for t in TAGS if getattr(r, t+'_predicted') == 1}
            result = classify_text_clause(r.content)
            h = result['hcr']
            actual = set(h['tags'])
            p = float(h['p_hcr'])
            passed = p >= TAU_HCR
            probs = h['subtag_probs']
            errors = [abs(float(probs[t])-float(sub.loc[r.id,t+'_probability'])) for t in TAGS] if passed and set(probs)==set(TAGS) else []
            prob_match = (len(errors)==7 and max(errors)<=TOL) if passed else not probs
            row = dict(id=r.id, content=r.content, expected_gate_probability=r.p_hcr, actual_gate_probability=p, gate_probability_match=abs(p-r.p_hcr)<=TOL, expected_gate_pass=int(r.gate_pass), actual_gate_pass=int(passed), gate_decision_match=passed==bool(r.gate_pass), expected_tags=' '.join(t for t in TAGS if t in expected), actual_tags=' '.join(t for t in TAGS if t in actual), tags_match=actual==expected, subtag_probabilities_match=prob_match, max_subtag_probability_error=max(errors) if errors else None, frnfr_label=result['frnfr']['label'], frnfr_confidence=result['frnfr']['confidence'])
            for t in TAGS:
                row[t]=getattr(r,t)
                row[t+'_predicted']=int(t in actual)
                row[t+'_actual_probability']=probs.get(t)
            rows.append(row)
            if i%25==0 or i==len(saved): print(f'{profile} {dataset}: {i}/{len(saved)}',flush=True)
        df=pd.DataFrame(rows)
        df.to_csv(out/f'{profile}_{dataset}_runtime_predictions.csv',index=False)
        pr,re,f1,_=precision_recall_fscore_support(df[TAGS],df[[t+'_predicted' for t in TAGS]],zero_division=0)
        ix=[TAGS.index(t) for t in primary.split()]
        summaries.append(dict(profile=profile,dataset=dataset,n=len(df),model=HCR_MODEL_FILENAME,gate_threshold=TAU_HCR,tag_threshold=TAU_TAG,gate_probability_matches=int(df.gate_probability_match.sum()),gate_decision_matches=int(df.gate_decision_match.sum()),tag_matches=int(df.tags_match.sum()),subtag_probability_matches=int(df.subtag_probabilities_match.sum()),macro_precision=pr[ix].mean(),macro_recall=re[ix].mean(),macro_f1=f1[ix].mean()))
        mismatch=df[~(df.gate_probability_match & df.gate_decision_match & df.tags_match & df.subtag_probabilities_match)]
        mismatch.to_csv(out/f'{profile}_{dataset}_mismatches.csv',index=False)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/f'{profile}_runtime_summary.csv',index=False)
    print(summary.to_string(index=False))
    if any(s[k]!=s['n'] for s in summaries for k in ['gate_probability_matches','gate_decision_matches','tag_matches','subtag_probability_matches']):
        print('Differences detected; inspect mismatch CSVs before interpreting results.')
    else: print('All saved HCR predictions and probabilities reproduced within tolerance.')

if __name__=='__main__': main()
