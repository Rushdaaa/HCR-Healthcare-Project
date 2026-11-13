import csv, re, random, hashlib, json, zipfile, ast
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from artifact_tool import Blob, SpreadsheetFile
ROOT=Path('/mnt/data'); OUT=ROOT/'healthcare_splits'; OUT.mkdir(exist_ok=True)
TAGS=['AC','US','FA','EX','TR','WB','IN']; HEADER=['id','content',*TAGS,'source']
def read(name):
 return [r for r in SpreadsheetFile.import_xlsx(Blob.load(str(ROOT/name))).worksheets.items[0].get_used_range().values[1:] if r[1]]
def norm(s): return re.sub(r'\W+',' ',s.lower()).strip()
raw=read('CCHIT_artifacts_V1.1 (2).xlsx'); original=read('CCHIT_artifacts.xlsx'); orig={(r[0],norm(r[1])) for r in original}; c=[r[:9]+['CCHIT'] for r in raw if r[0]<1790]; h=[r[:9]+['synthetic_HCR'] for r in raw if r[0]>=1790]; print('original matching',sum((r[0],norm(r[1])) in orig for r in c)); assert len(set(r[0] for r in raw))==len(raw)
# Deduplicate exact normalized text, retain lowest ID; fail on conflicting labels.
groups=defaultdict(list)
for r in c: groups[norm(r[1])].append(r)
removed=[]; unique=[]
for g in groups.values():
 g.sort(key=lambda r:r[0]); assert all(r[2:9]==g[0][2:9] for r in g),g
 unique.append(g[0]); removed.extend(g[1:])
# Prior scenario examples: exact normalized or high similarity match, only development training.
with zipfile.ZipFile(ROOT/'code.zip') as z: tree=ast.parse(z.read('code/eval_scenario_healthcare.py').decode())
scenarios=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HEALTHCARE_UTTERANCES' for t in n.targets))
forced=set(); matches=[]
for s in scenarios:
 ns=norm(re.sub(r'^\d+,','',s)); best=max(unique,key=lambda r:SequenceMatcher(None,ns,norm(r[1])).ratio()); score=SequenceMatcher(None,ns,norm(best[1])).ratio(); print('scenario',best[0],round(score,3));
 if score>=.90: forced.add(best[0]); matches.append([best[0],score,s])
# Group highly similar text (character TF-IDF cosine >= .90), and force groups overlapping synthetic text into training.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
allrows=unique+h; X=TfidfVectorizer(analyzer='char',ngram_range=(3,5)).fit_transform([norm(r[1]) for r in allrows]); sim=cosine_similarity(X[:len(unique)],X); parent=list(range(len(unique)))
def find(i):
 while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
 return i
def union(i,j): parent[find(i)]=find(j)
for i,j in zip(*np.where(sim[:,:len(unique)]>=.90)):
 if i<j: union(i,j)
for i in range(len(unique)):
 if np.any(sim[i,len(unique):]>=.90): forced.add(unique[i][0])
clusters=defaultdict(list)
for i,r in enumerate(unique): clusters[find(i)].append(r)
fixed=[g for g in clusters.values() if any(r[0] in forced for r in g)]; free=[g for g in clusters.values() if not any(r[0] in forced for r in g)]
# deterministic randomized group allocation, optimize size and label support across partitions
rng=random.Random(42); total=len(unique); targets=np.array([round(total*.64),round(total*.16),0]); targets[2]=total-targets[0]-targets[1]; totals=np.array([sum(r[j] for r in unique) for j in range(2,9)]+[sum(not any(r[2:9]) for r in unique)]); desired=np.outer(np.array([.64,.16,.20]),totals); best=None
# greedy rare-first with random jitter, score against desired counts; ensure rare labels in each when feasible
vec=lambda g: np.array([sum(r[j] for r in g) for j in range(2,9)]+[sum(not any(r[2:9]) for r in g)])
base=[r for g in fixed for r in g]; fixedcounts=vec(base)
for trial in range(400):
 parts=[base.copy(),[],[]]; sizes=np.array([len(base),0,0]); counts=np.array([fixedcounts.copy(),np.zeros(8,dtype=int),np.zeros(8,dtype=int)])
 order=sorted(free,key=lambda g: -(sum(vec(g)/np.maximum(totals,1))*10+rng.random()*.15))
 for g in order:
  v=vec(g); n=len(g); costs=[]
  for k in range(3):
   delta=((counts[k]+v-desired[k])**2-(counts[k]-desired[k])**2)/np.maximum(desired[k],1)
   sizecost=((sizes[k]+n-targets[k])**2-(sizes[k]-targets[k])**2)/max(targets[k],1)
   costs.append(delta.sum()+sizecost*8+max(0,sizes[k]+n-targets[k])*20+rng.random()*.03)
  k=int(np.argmin(costs)); parts[k].extend(g); sizes[k]+=n; counts[k]+=v
 score=np.sum((counts-desired)**2/np.maximum(desired,1))+20*np.sum(abs(sizes-targets))+100*sum(counts[k,j]==0 for k in range(3) for j in range(7) if totals[j]>=3)
 if best is None or score<best[0]: best=(score,parts,sizes.copy(),counts.copy())
_,parts,sizes,counts=best; print('sizes',sizes,'counts',counts,'removed',len(removed),'forced',len(base),'clusters',len(clusters)); train,val,test=parts
assert len({r[0] for r in train+val+test})==len(unique)
assert not ({r[0] for r in train}&{r[0] for r in val+test})
assert not ({r[0] for r in val}&{r[0] for r in test})
def write(name,rows,header=HEADER):
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f: w=csv.writer(f);w.writerow(header);w.writerows(rows)
for name,rows in [('cchit_train.csv',train),('cchit_validation.csv',val),('cchit_test.csv',test),('combined_train.csv',train+h),('synthetic_hcr.csv',h),('excluded_duplicates.csv',removed)]: write(name,sorted(rows,key=lambda r:r[0]))
write('split_manifest.csv',[[r[0],p,r[-1]] for p,rs in [('train',train),('validation',val),('test',test),('train',h),('excluded_duplicate',removed)] for r in sorted(rs,key=lambda r:r[0])],['id','partition','source'])
write('label_counts.csv',[[p,len(rs),*vec(rs).tolist()] for p,rs in [('CCHIT train',train),('CCHIT validation',val),('CCHIT test',test),('combined train',train+h)]],['partition','rows',*TAGS,'all_zero'])
write('prior_scenario_matches.csv',matches,['id','similarity','scenario_text'])
(OUT/'README.txt').write_text(f'''Healthcare HCR split, 2026-11-12\nSource: CCHIT_artifacts_V1.1 (2).xlsx\nSHA256: {hashlib.sha256((ROOT/'CCHIT_artifacts_V1.1 (2).xlsx').read_bytes()).hexdigest()}\nSeed: 42. Original CCHIT only for validation/test. All 553 synthetic rows are training only.\nExact normalized duplicate CCHIT texts removed (lowest ID retained); {len(removed)} excluded.\nCharacter TF-IDF cosine >= 0.90 groups kept together; prior scenario matches and CCHIT groups similar to synthetic rows assigned to training. This is a heuristic, not proof of no semantic leakage.\nTarget 64/16/20; achieved {sizes.tolist()}. Label-aware group allocation; no model predictions used.\nUse combined_train.csv for adapted training, cchit_validation.csv for threshold selection, cchit_test.csv for final evaluation. Do not train or tune on test.\nLabels unchanged from Natalia's revised workbook. AC and FA have zero CCHIT positives; report per-label support and undefined positive-class recall/F1, and macro-F1 over supported labels (US, EX, TR, WB, IN) explicitly. If also reporting seven-label macro with zero_division=0, label it clearly. IN and EX have very low support.\nReview test labels independently before final evaluation; freeze any corrections before viewing model predictions. Do not select thresholds on test.\n''',encoding='utf-8')
with zipfile.ZipFile(ROOT/'HCR_Healthcare_Splits.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.iterdir(): z.write(p,p.name)
 z.write(ROOT/'create_healthcare_splits.py','create_healthcare_splits.py')
