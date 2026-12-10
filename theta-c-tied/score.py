"""Exact released-gallery finite-cohort report. Not called by preflight."""
import itertools,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from config import bytes_digest,put,load,PRIOR,ROOT

def normal(v):
    norms=np.linalg.norm(v,axis=-1,keepdims=True)
    if np.any(norms==0) or not np.isfinite(norms).all(): raise ValueError('invalid scoring norm')
    return v/norms

def ranked(s,kind,truth,ids,metadata,known=False):
    keep=kind!='unknown' if known else np.ones(len(s),dtype=bool)
    order=np.lexsort((np.arange(len(s)), -s))
    order=order[keep[order]]
    i=order[0]; a=order[kind[order]==truth][0]; b=order[kind[order]!=truth][0]
    def candidate(j):
        return dict(row=int(j),model_idx=int(ids[j]),type=str(kind[j]),score=float(s[j]),
                    domain=metadata['domain'][j],task_group=metadata['task_group'][j])
    return dict(hit=bool(kind[i]==truth),nearest=candidate(i),top2_gap=float(s[i]-s[order[1]]),
                type_margin=float(s[a]-s[b]),closest_same=candidate(a),closest_other=candidate(b),
                top10=[int(x) for x in order[:10]],exact_top_ties=int(np.sum(s[keep]==s[i])))

def contrast(raw,groups):
    types=sorted(set(groups))
    w=lambda inds:float(np.mean([np.mean([raw[i] for i in inds if groups[i]==t]) for t in sorted({groups[i] for i in inds})]))
    return dict(counts={t:{'n':groups.count(t),'sum':sum(raw[i] for i in range(len(groups)) if groups[i]==t),
                          'within_type_range':[min(raw[i] for i in range(len(groups)) if groups[i]==t),
                                               max(raw[i] for i in range(len(groups)) if groups[i]==t)]} for t in types},
      type_balanced=w(list(range(len(groups)))),leave_one_out=[w([i for i in range(len(groups)) if i!=j]) for j in range(len(groups))],
      drop_one_stratum={t:w([i for i in range(len(groups)) if groups[i]!=t]) for t in types})

def evaluate(cfg,out,digest):
    path=PRIOR/'inputs/200M.parquet'; expected=cfg['assets'][str(path.relative_to(ROOT))]
    if bytes_digest(path)!=expected: raise ValueError('200M gallery changed')
    t=pq.read_table(path); n=len(t)
    if n!=50000: raise ValueError('unexpected gallery count')
    ids=t['model_idx'].to_numpy()
    m=t['latent'].combine_chunks().values.to_numpy().reshape(n,128)
    labels={k:[x or 'unknown' for x in t[k].to_pylist()] for k in ('model_type','domain','task_group')}
    kind=np.array(labels['model_type'])
    mat={dtype:normal(m.astype(dtype)) for dtype in ('float64','float32')}
    raw={}; results=[]; group=[]
    for i,row in enumerate(cfg['cohort']):
        grp=row['model_type']; group.append(grp)
        rec=dict(repo_id=row['repo_id'],revision=row['revision'],type=grp,type_gallery_rate=float(np.mean(kind==grp)),arms={},contrasts={})
        vec={}
        for arm in cfg['arm_order']:
            p=out/'embeddings'/f'{i:02d}_{arm}.npy'; meta=load(p.with_suffix('.json'))
            if meta['configuration_sha256']!=digest or meta['output_sha256']!=bytes_digest(p) or                meta['idx']!=i or meta['arm']!=arm or meta['windows']!=row['expected_windows_per_arm']:
                raise ValueError('embedding provenance mismatch')
            z=np.load(p,allow_pickle=False); vec[arm]=z.astype('float64')
            obs=dict(norm=float(np.linalg.norm(vec[arm])),scores={})
            for dtype,M in mat.items():
                s=M@normal(z.astype(dtype))
                raw[f'{i:02d}_{arm}_{dtype}']=s
                obs['scores'][dtype]=ranked(s,kind,grp,ids,labels)
                if dtype=='float64': obs['scores']['known_only_fp64']=ranked(s,kind,grp,ids,labels,True)
            obs['fp32_same_top1']=obs['scores']['float32']['nearest']['row']==obs['scores']['float64']['nearest']['row']
            rec['arms'][arm]=obs
        for arm in ('B','C-Tied'):
            a=rec['arms']['A']['scores']['float64']; b=rec['arms'][arm]['scores']['float64']
            delta=float(np.linalg.norm(normal(vec[arm])-normal(vec['A'])))
            rec['contrasts'][arm]=dict(hit_A=a['hit'],hit_X=b['hit'],paired_hit_delta=int(b['hit'])-int(a['hit']),
                                     cosine_distance=.5*delta**2,between_arm_score_delta_bound=delta)
        results.append(rec)
    p=dict(cases=results,contrasts={a:contrast([r['contrasts'][a]['paired_hit_delta'] for r in results],group)
       for a in ('B','C-Tied')})
    put(out/'retrieval.json',p)
    np.savez_compressed(out/'retrieval_scores.npz',model_idx=ids,**raw)
    report=['# Theta B1P exploratory pilot','', 'Fixed six-case cohort only. No population, causal, or metadata-sufficiency inference.',
            '','| Model | A hit / margin | B hit / margin | C-Tied hit / margin |','|---|---:|---:|---:|']
    for r in results:
        f=lambda x:f"{int(x['hit'])} / {x['type_margin']:.7g}"
        report.append('| '+r['repo_id']+' | '+' | '.join(f(r['arms'][n]['scores']['float64']) for n in cfg['arm_order'])+' |')
    report+=['',f"A accuracy: {sum(r['arms']['A']['scores']['float64']['hit'] for r in results)}/6.",
      'Treat weak A retrieval as feasibility only. No architecture-wide generalization or independent-pretraining claim.',
      'Every observed pair, raw margins and ranking precision sensitivity are in retrieval.json.']
    (out/'EXPLORATORY_PILOT_REPORT.md').write_text('\n'.join(report)+'\n')
