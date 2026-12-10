"""One worker per attempt, deadline from dispatcher entry, Linux fail-closed telemetry."""
import ctypes, fcntl, json, os, resource, shutil, signal, subprocess, time
from pathlib import Path
from contextlib import contextmanager
HERE=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(HERE.parent/'theta-frame-revision/safeguards'))
from run_guard import linux_snapshot, require_limits

class Gone(Exception): pass
def snapshot(path,rss):
    return linux_snapshot(Path('/proc/meminfo').read_text(),rss,shutil.disk_usage(path).free)

def collect(pid,path):
    result=subprocess.check_output(['ps','-eo','pid=,pgid=,rss=,stat='],text=True,timeout=1)
    rows=[(int(k),int(g),int(r),s) for k,g,r,s in (l.split() for l in result.splitlines() if l.strip())]
    live=[(k,r) for k,g,r,s in rows if g==pid and 'Z' not in s]
    if not live: raise Gone('worker group absent')
    if len(live)!=1 or live[0][0]!=pid: raise RuntimeError('unexpected worker subprocess')
    return snapshot(path,live[0][1]*1024)

def child_init(parent):
    lib=ctypes.CDLL(None,use_errno=True)
    if lib.prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=parent:
        os._exit(99)

def log(path, record):
    with path.open('a',buffering=1) as f: f.write(json.dumps(record,allow_nan=False)+'\n')

class Attempt:
    def __init__(self,path,start,caps,collector=collect):
        self.path=Path(path)
        self.start=start; self.caps=caps; self.collect=collector
        self.baseline=snapshot(self.path,1)
        self.deadline=start+caps['wall_seconds']
        self.checked(self.baseline)
        log(self.path/'resources.jsonl',dict(stage='setup',event='baseline',t=time.monotonic(),**self.baseline))
    def checked(self,s):
        require_limits(s,self.baseline,self.caps,time.monotonic()-self.start)
    def step(self,stage,argv,env):
        self.checked(snapshot(self.path,1))
        parent=os.getpid()
        p=None; n=0
        try:
            with (self.path/(stage+'.log')).open('xb') as trace:
                p=subprocess.Popen(argv,cwd=HERE,env=env,stdout=trace,stderr=subprocess.STDOUT,
                                   start_new_session=True,preexec_fn=lambda:child_init(parent))
                log(self.path/'resources.jsonl',dict(stage=stage,event='start',pid=p.pid,t=time.monotonic()))
                while p.poll() is None:
                    try:
                        s=self.collect(p.pid,self.path)
                    except Gone:
                        rc=p.poll()
                        if rc is None:
                            try: rc=p.wait(timeout=.1)
                            except subprocess.TimeoutExpired:
                                raise RuntimeError('worker still active without RSS') from None
                        if not n: raise RuntimeError('worker never yielded live telemetry')
                        break
                    log(self.path/'resources.jsonl',dict(stage=stage,event='sample',t=time.monotonic(),**s))
                    self.checked(s); n+=1; time.sleep(.2)
                if not n: raise RuntimeError('worker never yielded live telemetry')
                if p.returncode!=0: raise RuntimeError(f'{stage} worker exited {p.returncode}')
                peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
                self.checked(snapshot(self.path,peak))
                log(self.path/'resources.jsonl',dict(stage=stage,event='end',t=time.monotonic(),pid=p.pid,samples=n,
                                                   children_lifetime_highwater_bytes=peak))
        except BaseException as e:
            if p is not None:
                try: os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                p.wait()
            log(self.path/'resources.jsonl',dict(stage=stage,event='abort',t=time.monotonic(),reason=f'{type(e).__name__}: {e}'))
            raise

@contextmanager
def single_attempt(path,start,budget=9900):
    with Path(path).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def halt(sig,frame):
            raise TimeoutError('absolute attempt deadline' if sig==signal.SIGALRM else 'supervisor terminated')
        signals=(signal.SIGALRM,signal.SIGTERM,signal.SIGINT,signal.SIGHUP)
        old={s:signal.signal(s,halt) for s in signals}
        try:
            left=start+budget-time.monotonic()
            if left<=0: raise TimeoutError('setup already exhausted attempt deadline')
            signal.setitimer(signal.ITIMER_REAL,left)
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            for s,h in old.items(): signal.signal(s,h)
