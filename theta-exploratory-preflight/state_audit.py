"""Run the actual v2 intervention builders on pinned CPU models, without Theta."""
import collections, hashlib, json, math, os, platform, sys, time
from pathlib import Path
import torch, transformers

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/'theta-candidate-b-validation'
FRAME=ROOT/'theta-frame-revision'
sys.path.insert(0,str(PRIOR/'runs/v2'))
import b1_theta_probe as v2

def fingerprint():
    kv=dict(tuple(x.strip() for x in line.split(':',1)) for line in
            Path('/proc/cpuinfo').read_text().split('\n\n')[0].splitlines() if ':' in line)
    h=lambda s: hashlib.sha256(s.encode()).hexdigest()
    return dict(cpu_name=kv['model name'],cpu_vendor=kv['vendor_id'],cpu_family=kv['cpu family'],
      cpu_model=kv['model'],cpu_stepping=kv['stepping'],cpu_flags_sha256=h(' '.join(sorted(kv['flags'].split()))),
      platform=platform.platform(),python=platform.python_version(),torch=torch.__version__,
      torch_config_sha256=h(torch.__config__.show()))

def setup():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(9)
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.set_grad_enabled(False)
    if torch.cuda.is_available() or any(os.environ.get(k)!='4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        raise RuntimeError('not the approved CPU thread profile')

def aliases(state):
    stores=collections.defaultdict(list)
    for k,t in state.items():
        if t.numel():
            stores[(str(t.device),t.untyped_storage().data_ptr())].append(k)
    return sorted([sorted(v) for v in stores.values() if len(v)>1])

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def rows():
    return [x for x in json.loads((FRAME/'evidence/CANDIDATE_SAMPLE_MANIFEST.json').read_text())['candidates'] if x['role']=='primary']

def local(x):
    return FRAME/'target-cache/hub'/('models--'+x['repo'].replace('/','--'))/'snapshots'/x['revision']

def model_audit(x):
    started=time.monotonic()
    p=local(x)
    if sha(p/'model.safetensors')!=x['weight_sha256'] or sha(p/'config.json')!=x['config_sha256']:
        raise ValueError('checksum mismatch: '+x['repo'])
    conf=transformers.AutoConfig.from_pretrained(str(p),local_files_only=True,trust_remote_code=False)
    cls=getattr(transformers,x['arch'])
    model, info=cls.from_pretrained(str(p),config=conf, local_files_only=True, use_safetensors=True,
                                  output_loading_info=True,dtype=torch.float32)
    if any(info.values()) or conf.architectures[0]!=x['arch'] or conf.model_type!=x['type']:
        raise ValueError('invalid load: '+x['repo'])
    a={k:t.detach().cpu() for k,t in model.eval().state_dict().items()}
    schema=hashlib.sha256(json.dumps([(k,tuple(a[k].shape),str(a[k].dtype)) for k in v2.float_keys(a)]).encode()).hexdigest()
    if schema!=x['schema_sha256']:
        raise ValueError('state schema drift: '+x['repo'])
    rec=dict(repo=x['repo'],revision=x['revision'],declared_tie_word_embeddings=getattr(conf,'tie_word_embeddings',None),
             seed_index=0,planned_windows_per_arm=x['printed_windows_verified'],state_schema_sha256=schema)
    st={'lape':{}}
    rec['A']={'shared_storage_groups':aliases(a)}
    ag=aliases(a)
    for arm in ('B','C'):
        y,lape,_=v2.build_arm(arm,0,x['repo'],a,st,cls,conf)
        if lape is not st['lape']:
            raise ValueError('structure mapping replaced')
        sem=v2.intervention_semantics(a,y,arm)
        if not all(sem[k] for k in ('keys_equal','shapes_equal','dtypes_equal')) or (arm=='C' and not sem['per_tensor_multiset_preserved']):
            raise ValueError('original intervention invariants failed')
        yg=aliases(y)
        edges=[]
        for g in ag:
            k=g[0]
            for j in g[1:]:
                if a[k].shape!=a[j].shape or a[k].stride()!=a[j].stride() or a[k].storage_offset()!=a[j].storage_offset():
                    raise ValueError('shared non-identical views need independent review')
                count=int((y[k]!=y[j]).sum())
                edges.append(dict(keys=[k,j],n_values=a[k].numel(),different_values=count,
                                  fraction_different=count/a[k].numel(),
                                  actual_shared_storage=any(k in t and j in t for t in yg),
                                  original_values_equal=torch.equal(a[k],a[j])))
        rec[arm]=dict(shared_storage_groups=yg,preserves_alias_graph=ag==yg,tie_edges=edges,
                      derived_seed=v2.stable_seed(arm,x['repo'],0)%(2**31) if arm=='B' else v2.stable_seed(arm,x['repo'],0),
                      **sem)
        del y
    rec['seconds']=time.monotonic()-started
    return rec

def main():
    setup()
    host=fingerprint()
    ref=json.loads((FRAME/'evidence/verified_execution_profile.json').read_text())['current_fingerprint']
    ev=HERE/'evidence'
    (ev/'host.json').write_text(json.dumps({'current':host,'accepted':ref,'equals':host==ref,
       'runtime_attention':'NOT_RUN','golden':'NOT_RUN'},indent=2))
    out=ev/'tie_audit.jsonl'
    with out.open('x') as f:
        for x in rows():
            rec=model_audit(x)
            f.write(json.dumps(rec)+'\n'); f.flush()
            print(rec['repo'],rec['A']['shared_storage_groups'],rec['B']['preserves_alias_graph'],rec['C']['preserves_alias_graph'],flush=True)
    if 'theta' in sys.modules:
        raise RuntimeError('unexpected Theta import')

if __name__=='__main__': main()
