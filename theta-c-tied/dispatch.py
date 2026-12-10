"""Serial B1P dispatcher. No Nix receipt, no experimental process."""
import argparse, json, os, re, time, sys
from pathlib import Path
from config import *
from supervisor import Attempt,single_attempt,log

def validate_release(path,sha):
    receipt=load(path)
    if set(receipt)!={'decision','configuration_sha256','nix_message_id'} or         receipt['decision']!='NIX_EXPLICITLY_AUTHORIZED_C_TIED_18_ENCODERS' or receipt['configuration_sha256']!=sha or         not re.fullmatch(r'Sentinel_[0-9a-fA-F]{32}',receipt['nix_message_id']):
        raise ValueError('missing explicit Nix authorization for the exact scope')
    return receipt

def verify_golden(path,cfg):
    import numpy as np
    r=[]
    for i in (1,2):
        n=f'golden{i}'; obs=load(path/(n+'.json'))
        x=np.load(path/(n+'.npy'),allow_pickle=False)
        expected=cfg['reference']['pooled_bytes_sha256']
        h=hashlib.sha256(x.tobytes()).hexdigest()
        if obs['stage']!=n or obs['pooled_bytes_sha256']!=expected or h!=expected or            x.shape!=(128,) or x.dtype!=np.float32 or obs['windows']!=17 or            [k for k in obs['backend'] if k.startswith('aten::_scaled_dot_product')]!=[FLASH]:
            raise ValueError('golden attestation invalid')
        r.append(obs)
    if len({x['pid'] for x in r})!=2 or {x['ppid'] for x in r}!={os.getpid()}:
        # In experimental worker the active supervisor is its parent, not itself.
        if len({x['pid'] for x in r})!=2 or {x['ppid'] for x in r}!={int(os.environ.get('THETA_SUPERVISOR_PID','-1'))}:
            raise ValueError('goldens not from two fresh children of this supervisor')
    return r

def validate_semantics(path,cfg):
    rs=[json.loads(l) for l in path.read_text().splitlines()]
    if [(r['repo_id'],r['revision'],r['windows']) for r in rs]!=[
        (x['repo_id'],x['revision'],x['expected_windows_per_arm']) for x in cfg['cohort']]:
        raise ValueError('semantic audit coverage mismatch')
    for r in rs:
        names=cfg['arm_order']
        if list(r['arms'])!=names: raise ValueError('semantic audit arm mismatch')
        a,b,c=[r['arms'][n] for n in names]
        if any(q['alias_groups']!=a['alias_groups'] for q in (b,c)) or not c['per_tensor_multiset_preserved']:
            raise ValueError('semantic audit did not preserve exact groups')
    return rs

def chain(run, out, cfg, sha, execute):
    if execute: validate_release(out/'AUTHORIZATION.json',sha)
    run('verify')
    if load(out/'verified.json')['sha256']!=sha: raise ValueError('input verifier attested another configuration')
    run('semantics')
    validate_semantics(out/'semantics.jsonl',cfg)
    run('golden1')
    run('golden2')
    verified=verify_golden(out,cfg)
    if execute:
        validate_release(out/'AUTHORIZATION.json',sha)
        run('experimental')
        run('score')
    return verified

def main():
    start=time.monotonic()
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('preflight','execute'))
    p.add_argument('out',type=Path)
    p.add_argument('--authorization',type=Path)
    p.add_argument('--expected-digest')
    a=p.parse_args()
    if a.mode=='execute' and not (a.authorization and a.expected_digest):
        raise ValueError('execution requires explicit release receipt and previously reviewed digest')
    if a.mode=='preflight' and (a.authorization or a.expected_digest):
        raise ValueError('preflight cannot take execution authorization')
    out=a.out.resolve()
    with single_attempt(HERE/'exclusive.lock',start):
        out.mkdir(parents=True,exist_ok=False)
        try:
            attempt=Attempt(out,start,CAPS)
            c=assets_and_scope()
            d=digest(c)
            put(out/'FROZEN_CONFIG.json',dict(sha256=d,config=c))
            if a.mode=='execute':
                if d!=a.expected_digest: raise ValueError('reviewed scope digest changed')
                put(out/'AUTHORIZATION.json',validate_release(a.authorization,d))
            env={**os.environ,'HF_HOME':str(PRIOR/'hf'),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
                 'THETA_SUPERVISOR_PID':str(os.getpid()),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'4',
                 'MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1'}
            rs=chain(lambda n:attempt.step(n,[sys.executable,'-B',str(HERE/'worker.py'),n,str(out)],env),
                     out,c,d,a.mode=='execute')
            events=out/'arms.jsonl'
            if a.mode=='execute':
                rs_resource=[json.loads(l) for l in (out/'resources.jsonl').read_text().splitlines()]
                arm_events=[json.loads(l) for l in events.read_text().splitlines()]
                summary=[]
                for s,t in zip(arm_events[::2],arm_events[1::2],strict=True):
                    samples=[r for r in rs_resource if r['stage']=='experimental' and r['event']=='sample' and s['t']<=r['t']<=t['t']]
                    if not samples: raise ValueError('missing per-arm resource telemetry')
                    summary.append({'repo_id':s['repo_id'],'arm':s['arm'],'wall_seconds':t['t']-s['t'],
                                    'rss_peak_bytes':max(q['rss_bytes'] for q in samples),
                                    'ram_min_fraction':min(q['available_fraction'] for q in samples),
                                    'swap_peak_bytes':max(q['swap_used_bytes'] for q in samples),
                                    'disk_min_bytes':min(q['disk_free_bytes'] for q in samples),'samples':len(samples)})
                put(out/'arm_resources.json',summary)
            put(out/'ruling.json',dict(status='EXPERIMENT_COMPLETE' if a.mode=='execute' else 'PREFLIGHT_PASS_AWAITING_NIX',
                  elapsed=time.monotonic()-start,config_sha256=d,golden=rs,
                  experimental_encodes=18 if a.mode=='execute' else 0,experimental_windows=2400 if a.mode=='execute' else 0))
        except BaseException as e:
            log(out/'execution_failures.jsonl',dict(event='hold',t=time.monotonic(),reason=f'{type(e).__name__}: {e}'))
            raise
if __name__=='__main__': main()
