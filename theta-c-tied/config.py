"""Freeze authority-independent scope and byte checks for the same worker environment."""
import hashlib,importlib.util,importlib.metadata,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREV=ROOT/'theta-exploratory-preflight'
PRIOR=ROOT/'theta-candidate-b-validation'
FRAME=ROOT/'theta-frame-revision'
DET=ROOT/'theta-determinism'
sys.path.insert(0,str(FRAME/'safeguards'))
from run_guard import canonical,digest,bytes_digest

PENDING_APPROVAL='AWAITING_EXPLICIT_NIX_AUTHORIZATION'
CAPS=dict(rss_bytes=6500000000,swap_growth_bytes=1073741824,minimum_available_fraction=.1,
          minimum_disk_free_bytes=1073741824,wall_seconds=9900,max_concurrent_jobs=1)
GOLDEN='4f5b3c5bcc6f2660464d0decc6f41d2472e194ece1ef33cbce44fb7c90e109ea'
FLASH='aten::_scaled_dot_product_flash_attention_for_cpu'
FIXTURE_WINDOWS=17

def put(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def loc(row):
    return FRAME/'target-cache/hub'/('models--'+row['repo_id'].replace('/','--'))/'snapshots'/row['revision']
def load(p): return json.loads(Path(p).read_text())
def additions(paths,existing):
    existing.update({str(p.relative_to(ROOT)):bytes_digest(p) for p in paths})
def assets_and_scope():
    prior=load(PREV/'evidence/freeze/FROZEN_PREFLIGHT_CONFIG.json')
    old=prior['configuration']
    if digest(old)!=prior['sha256']: raise ValueError('reviewed preflight manifest mismatched')
    s=PREV/'evidence/freeze/SAMPLE_MANIFEST.json'
    if bytes_digest(s)!=old['scope_manifest_sha256']: raise ValueError('cohort changed')
    rows=load(s)['rows']
    for r in rows:
        r['arm_order']=['A','B','C-Tied']
        r['seed_index']['C-Tied']=r['seed_index'].pop('C')
    if len(rows)!=6 or sum(r['expected_windows_per_arm'] for r in rows)!=800:
        raise ValueError('cohort coverage mismatch')
    assets=old['verified_assets_sha256'].copy()
    checkpoints=load(PRIOR/'evidence/verified_micro_assets.json')
    for x in checkpoints:
        p=PRIOR/'hf/hub'/('models--'+x['repo'].replace('/','--'))/'snapshots'/x['revision']/x['name']
        rel=str(p.relative_to(ROOT))
        if rel in assets and assets[rel]!=x['sha256']: raise ValueError('conflicting asset record')
        assets[rel]=x['sha256']
    for r in rows:
        for name,k in [('config.json','model_config_sha256'),('model.safetensors','checkpoint_sha256')]:
            assets[str((loc(r)/name).relative_to(ROOT))]=r[k]
    path_tests=[
        *[HERE/f for f in ('c_tied.py','worker.py','config.py','supervisor.py','dispatch.py','score.py','test_c_tied.py','test_dispatch.py','INTERVENTION_AMENDMENT.md')],
        PREV/'evidence/freeze/FROZEN_PREFLIGHT_CONFIG.json',PREV/'evidence/freeze/PREREGISTRATION_AMENDMENT_PROPOSAL.md',
        PREV/'state_audit.py',s,FRAME/'safeguards/run_guard.py',
        PRIOR/'evidence/experiment_manifest.json',PRIOR/'evidence/sample.csv',
        PRIOR/'runs/v2/PREREGISTRATION.md',PRIOR/'runs/v2/b1_theta_probe.py',PRIOR/'runs/v2/manifest.py',
        DET/'runs/revalidated4/call_0.npy',DET/'runs/short4/kernel_profile.json',
        *sorted((PRIOR/'evidence/b1_work/struct').glob('*.pt'))]
    theta=Path(importlib.util.find_spec('theta').origin).parent
    path_tests.extend(sorted(theta.rglob('*.py')))
    additions(path_tests,assets)
    p=old['accepted_config']
    return dict(schema='theta-b1p-c-tied/1',prior_preflight_sha256=prior['sha256'],
        cohort=rows,expected_encodes=18,expected_windows=2400,arm_order=['A','B','C-Tied'],
        host=p['host_fingerprint'],caps=CAPS,execution=dict(cpu=True,dtype='float32',amp=False,
        intraop=4,interop=9,omp=4,mkl=4,openblas=4,seeding={'audit_seed':20261210,'intervention_index':0},
        deterministic=True,deterministic_warn_only=False,posterior='mean',batch=1,window=2048,backend=FLASH),
        reference=dict(pooled_bytes_sha256=GOLDEN,windows=FIXTURE_WINDOWS,independent_processes=2),
        eval=p['evaluation'],dependencies=load(PRIOR/'evidence/experiment_manifest.json')['environment']['packages'],assets=assets)
def verify_manifest(p):
    frozen=load(p); c=frozen['config']
    if frozen['sha256']!=digest(c): raise ValueError('frozen configuration digest mismatch')
    if c['caps']!=CAPS or c['expected_encodes']!=18 or c['expected_windows']!=2400:
        raise ValueError('unsupported scope or cap')
    if any(importlib.metadata.version(n)!=v for n,v in c['dependencies'].items()):
        raise ValueError('runtime package version drift')
    for name,expected in c['assets'].items():
        f=Path(name)
        if f.is_absolute() or '..' in f.parts or bytes_digest(ROOT/f)!=expected:
            raise ValueError('artifact hash mismatch: '+name)
    return frozen
