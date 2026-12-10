"""Real immutable v2 pooling route, exact intervention and independent fixture verification."""
import argparse,csv,hashlib,math,os,random,sys,time
from pathlib import Path
import numpy as np
import torch,transformers
from config import *
from c_tied import shuffle,require_preserved,exact_alias_groups
from supervisor import log

sys.path.insert(0,str(PREV))
from state_audit import fingerprint
sys.path.insert(0,str(PRIOR/'runs/v2'))
import b1_theta_probe as v2

def setup(cfg):
    torch.set_num_threads(4); torch.set_num_interop_threads(9)
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.set_grad_enabled(False)
    torch.manual_seed(20261210); np.random.seed(20261210); random.seed(20261210)
    if (fingerprint()!=cfg['host'] or torch.cuda.is_available() or os.environ.get('HF_HUB_OFFLINE')!='1' or
        any(os.environ.get(x)!='4' for x in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))):
        raise ValueError('approved hardware/software profile drift')

def open_model(row):
    p=loc(row)
    for f,k in [('model.safetensors','checkpoint_sha256'),('config.json','model_config_sha256')]:
        if bytes_digest(p/f)!=row[k]: raise ValueError('checkpoint drift: '+row['repo_id'])
    cfg=transformers.AutoConfig.from_pretrained(str(p),local_files_only=True,trust_remote_code=False)
    c=getattr(transformers,row['arch_class'])
    m,info=c.from_pretrained(str(p),config=cfg,dtype=torch.float32,use_safetensors=True,local_files_only=True,
                              output_loading_info=True)
    if any(info.values()) or cfg.model_type!=row['model_type'] or cfg.architectures[0]!=row['arch_class']:
        raise RuntimeError('pinned model failed to load cleanly')
    m.eval()
    a={k:v.detach().cpu() for k,v in m.state_dict().items()}
    info=[(k,tuple(a[k].shape),str(a[k].dtype)) for k in v2.float_keys(a)]
    h=hashlib.sha256(json.dumps(info).encode()).hexdigest()
    n=sum(v2.tokens_per_tensor(shape) for _,shape,_ in info)
    if h!=row['float_state_schema_sha256'] or math.ceil(n/2048)!=row['expected_windows_per_arm']:
        raise RuntimeError('state schema/window mismatch')
    return a,cfg,c,n

def state_hash(a):
    h=hashlib.sha256()
    for k,t in a.items():
        h.update(canonical([k,list(t.shape),str(t.dtype)])); h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()

def arm(r,a,config,cls,name):
    rid=r['repo_id']
    if name=='A': return a
    if name=='B':
        if v2.stable_seed('B',rid,0)%(2**31)!=r['B_effective_seed']: raise ValueError('B seed drift')
        return v2.build_arm('B',0,rid,a,{'lape':{}},cls,config)[0]
    if name=='C-Tied':
        if v2.stable_seed('C',rid,0)!=r['C_master_seed']: raise ValueError('C seed drift')
        return shuffle(a,r['C_master_seed'],v2.stable_seed)
    raise ValueError('arm out of scope')

def semantic(a,y,name):
    g=require_preserved(a,y)
    s=v2.intervention_semantics(a,y,'C' if name=='C-Tied' else name)
    if not all(s[k] for k in ('keys_equal','shapes_equal','dtypes_equal')) or         (name=='C-Tied' and not s['per_tensor_multiset_preserved']):
        raise RuntimeError('intervention violates frozen legacy invariants')
    for group in g:
        if not all(torch.equal(y[group[0]],y[k]) for k in group):
            raise RuntimeError('inconsistent tied values')
    return {**s,'alias_groups':[{'keys':list(x),'numel':y[x[0]].numel(),'stride':list(y[x[0]].stride()),
                                'offset':y[x[0]].storage_offset()} for x in g]}

def semantics_stage(cfg,out):
    # Verify trusted LAPE membership independent of the encoder runtime.
    leaf=next(k for k in cfg['assets'] if k.endswith('/preprocessing/lape_index.json'))
    lape=set(load(ROOT/leaf))
    for row in cfg['cohort']:
        start=time.monotonic()
        a,c,cls,n=open_model(row); ah=state_hash(a)
        if any(f'name: {k}, shape: {tuple(a[k].shape)}' not in lape for k in v2.float_keys(a)):
            raise RuntimeError('checkpoint LAPE coverage failure')
        rec=dict(repo_id=row['repo_id'],revision=row['revision'],tokens=n,windows=row['expected_windows_per_arm'],
                 start=start,arms={})
        for name in cfg['arm_order']:
            y=arm(row,a,c,cls,name)
            rec['arms'][name]=semantic(a,y,name)
            del y
        if ah!=state_hash(a): raise RuntimeError('A changed during intervention construction')
        rec['A_state_sha256']=ah
        rec['end']=time.monotonic()
        log(out/'semantics.jsonl',rec)
        print(row['repo_id'],[(n,len(x['alias_groups'])) for n,x in rec['arms'].items()],flush=True)
        del a,c,cls

def pipe_load(cfg):
    from theta import WeightSpacePipeline
    leaf=next(k for k in cfg['assets'] if k.endswith('/preprocessing/lape_index.json'))
    p=WeightSpacePipeline.from_pretrained((ROOT/leaf).parents[1],use_amp=False,local_files_only=True).to('cpu')
    if (p.model.training or p.config['use_amp'] or p.config['window_config']['window_size']!=2048 or
        {(t.device.type,t.dtype) for t in p.model.parameters()}!={('cpu',torch.float32)}):
        raise RuntimeError('encoder runtime differs from frozen configuration')
    from theta.model.sampler import NormalGaussianSampler
    if sum(isinstance(x,NormalGaussianSampler) for x in p.model.modules())!=1:
        raise RuntimeError('posterior sampler differs')
    return p

def encode(pipe,a,lape,nwindows,structure_only=False):
    enc=pipe.encode(v2.StateDictModule(a),lape=lape,batch_size=1)
    ws=pipe.prepare_state(enc.state_dict,lape)
    valid=[w.mask.any(-1) for w in ws]
    if len(ws)!=nwindows or len(enc.latents)!=nwindows:
        raise RuntimeError('unexpected actual window count')
    wmeta=hashlib.sha256()
    for w in ws:
        for t in (w.mask,w.pos,*[x[1] for x in sorted(w.signals.items())]):
            wmeta.update(canonical([list(t.shape),str(t.dtype)]))
            wmeta.update(t.contiguous().numpy().tobytes())
    z=v2.pooled_embedding(enc.latents,valid)
    if z.shape!=(128,) or z.dtype!=np.float32 or not np.isfinite(z).all() or not np.linalg.norm(z):
        raise RuntimeError('invalid pooled encoder output')
    return z,dict(windows=nwindows,tokens=sum(int(v.sum()) for v in valid),structure_sha256=wmeta.hexdigest())

def golden(cfg,out,stage):
    pipe=pipe_load(cfg)
    row=next(csv.DictReader((PRIOR/'evidence/sample.csv').open()))
    fixture_dir=PRIOR/'hf/hub'/('models--'+row['repo_id'].replace('/','--'))/'snapshots'/row['revision']
    c=transformers.AutoConfig.from_pretrained(str(fixture_dir),local_files_only=True)
    m=getattr(transformers,row['arch_class']).from_pretrained(str(fixture_dir),config=c,
            dtype=torch.float32,local_files_only=True,use_safetensors=True).eval()
    a={k:t.detach().cpu() for k,t in m.state_dict().items()}
    st=torch.load(next((PRIOR/'evidence/b1_work/struct').glob('*.pt')),weights_only=True)
    if st['revision']!=row['revision'] or st['keys']!=v2.float_keys(a): raise ValueError('golden input schema drift')
    lape=st['lape']
    with torch.inference_mode():
        w=pipe.prepare_state(a,lape)[0]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
            pipe.model.encode([w.tokens],[w.pos],signals=[w.signals],batch_size=1)
        kernels=sorted(x.key for x in p.key_averages() if 'attention' in x.key)
        dispatch=[x for x in kernels if x.startswith('aten::_scaled_dot_product')]
        if dispatch!=[cfg['execution']['backend']]:
            raise ValueError('runtime attention changed: '+str(kernels))
        rng=torch.get_rng_state().clone()
        z,info=encode(pipe,a,lape,FIXTURE_WINDOWS)
        if not torch.equal(rng,torch.get_rng_state()): raise ValueError('golden consumed global torch RNG')
    prev=np.load(DET/'runs/revalidated4/call_0.npy',allow_pickle=False)
    h=hashlib.sha256(z.tobytes()).hexdigest()
    rec=dict(stage=stage,pid=os.getpid(),ppid=os.getppid(),fixture_repo=row['repo_id'],fixture_revision=row['revision'],
             pooled_bytes_sha256=h,backend=kernels,relative_l2=float(np.linalg.norm(z.astype('f8')-prev)/np.linalg.norm(prev)),
             max_abs=float(np.max(np.abs(z.astype('f8')-prev))),**info)
    np.save(out/(stage+'.npy'),z,allow_pickle=False);put(out/(stage+'.json'),rec)
    if h!=cfg['reference']['pooled_bytes_sha256'] or z.tobytes()!=prev.tobytes():
        raise ValueError('golden-reference bitwise mismatch')

def experimental(cfg,out):
    from theta.lape import layer_string
    pipe=pipe_load(cfg)
    previous=[json.loads(l) for l in (out/'semantics.jsonl').read_text().splitlines()]
    if [r['repo_id'] for r in previous]!=[r['repo_id'] for r in cfg['cohort']]:
        raise ValueError('semantic attestation mismatch')
    target=out/'embeddings';target.mkdir()
    windows=0; encodes=0
    for i,row in enumerate(cfg['cohort']):
        a,c,cls,n=open_model(row)
        if state_hash(a)!=previous[i]['A_state_sha256']: raise RuntimeError('A state differs from audited input')
        strs={k:layer_string(k,tuple(a[k].shape)) for k in v2.float_keys(a)}
        found=pipe.lape_resolver.store.lookup(sorted(set(strs.values())))
        lape={k:found[s].clone() for k,s in strs.items()}
        ref=None
        for name in cfg['arm_order']:
            log(out/'arms.jsonl',dict(event='start',idx=i,arm=name,repo_id=row['repo_id'],t=time.monotonic()))
            y=arm(row,a,c,cls,name)
            sem=semantic(a,y,name)
            if sem!=previous[i]['arms'][name]: raise RuntimeError('intervention differs from semantic preflight')
            start=time.monotonic()
            z,info=encode(pipe,y,lape,row['expected_windows_per_arm'])
            sig=info['structure_sha256']
            if ref is None: ref=sig
            if sig!=ref or info['tokens']!=n: raise RuntimeError('actual window structure differs across arms')
            path=target/f'{i:02d}_{name}.npy'
            np.save(path,z,allow_pickle=False)
            side=dict(idx=i,arm=name,repo_id=row['repo_id'],configuration_sha256=load(out/'FROZEN_CONFIG.json')['sha256'],
                      output_sha256=bytes_digest(path),**info)
            put(path.with_suffix('.json'),side)
            log(out/'arms.jsonl',dict(event='end',t=time.monotonic(),encode_seconds=time.monotonic()-start,**side))
            encodes+=1;windows+=info['windows']
            del y
        del a,c,cls
    if encodes!=cfg['expected_encodes'] or windows!=cfg['expected_windows']: raise RuntimeError('execution coverage mismatch')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('verify','semantics','golden1','golden2','experimental','score'))
    p.add_argument('path',type=Path)
    a=p.parse_args(); out=a.path.resolve()
    if os.environ.get('THETA_SUPERVISOR_PID')!=str(os.getppid()): raise RuntimeError('worker requires live dispatcher')
    frozen=load(out/'FROZEN_CONFIG.json'); cfg=frozen['config']
    if digest(cfg)!=frozen['sha256']: raise ValueError('run config mismatch')
    setup(cfg)
    if a.stage=='verify':
        verify_manifest(out/'FROZEN_CONFIG.json')
        put(out/'verified.json',dict(sha256=frozen['sha256'],asset_count=len(cfg['assets']),host=fingerprint()))
    elif a.stage=='semantics': semantics_stage(cfg,out)
    elif a.stage in ('golden1','golden2'): golden(cfg,out,a.stage)
    else:
        from dispatch import validate_release,verify_golden
        validate_release(out/'AUTHORIZATION.json',frozen['sha256'])
        verify_golden(out,cfg)
        if a.stage=='experimental': experimental(cfg,out)
        else:
            from score import evaluate
            evaluate(cfg,out,frozen['sha256'])
if __name__=='__main__': main()
