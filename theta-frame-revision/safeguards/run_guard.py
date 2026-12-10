"""Proposed exploratory-pilot preflight. Does not launch models or encode."""
import hashlib, json, math, os, re
from pathlib import Path
from typing import Any

FIELDS = {
 "schema", "checkpoint_revision", "checkpoint_sha256", "dataset_revision", "dataset_sha256",
 "lape_assets_sha256", "sample_manifest_sha256", "prereg_sha256", "code_sha256",
 "host_fingerprint", "torch_build", "backend", "dtype", "amp", "window_size",
 "threads", "interop_threads", "deterministic", "batch_size", "arms",
 "seeds_by_arm", "evaluation", "limits"
}
RENDER_FIELDS = {
  "cpu_vendor", "cpu_family", "cpu_model", "cpu_stepping", "cpu_name",
  "cpu_flags_sha256", "platform", "python", "torch", "torch_config_sha256"
}
H64=re.compile(r"^[0-9a-f]{64}$")
H40=re.compile(r"^[0-9a-f]{40}$")
def require(valid, msg):
 if not valid: raise ValueError(msg)
def canonical(x):
 return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=True).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def bytes_digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def positive_int(x):return type(x) is int and x>0
def validate_fingerprint(x):
 require(isinstance(x,dict) and set(x)==RENDER_FIELDS,"missing/extra host field")
 require(all(type(x[k]) is str and len(x[k])>0 for k in x),"unknown host identity component")
 require(all(H64.fullmatch(x[k]) for k in ("cpu_flags_sha256","torch_config_sha256")), "bad CPU/build hash")
def config_hash(c):
 require(isinstance(c,dict) and set(c)==FIELDS,"missing/extra run fields")
 for k in ("checkpoint_revision","dataset_revision"):
  require(isinstance(c[k],str) and H40.fullmatch(c[k]),"unpinned "+k)
 for k in ("checkpoint_sha256","dataset_sha256","sample_manifest_sha256","prereg_sha256"):
  require(isinstance(c[k],str) and H64.fullmatch(c[k]),"bad digest "+k)
 for k in ("lape_assets_sha256","code_sha256"):
  require(isinstance(c[k],dict) and c[k] and all(isinstance(v,str) and H64.fullmatch(v) for v in c[k].values()),"bad component digests "+k)
 validate_fingerprint(c["host_fingerprint"])
 require(c["schema"]=="theta-b1p-proposed/1","unexpected schema")
 for k in ("window_size","batch_size","interop_threads"):
  require(positive_int(c[k]),"bad "+k)
 require(c["threads"]=={"torch":4,"omp":4,"mkl":4,"openblas":4},"unexpected thread settings")
 require(c["backend"]=="auto_cpu_flash" and c["dtype"]=="float32" and c["amp"] is False and c["deterministic"] is True,"unverified numerical profile")
 require(isinstance(c["evaluation"],dict) and c["evaluation"],"unspecified evaluation")
 arms=c["arms"]; seeds=c["seeds_by_arm"]
 require(isinstance(arms,list) and arms and len(set(arms))==len(arms) and isinstance(seeds,dict) and set(seeds)==set(arms),"invalid arm/seed map")
 require(all(isinstance(v,list) and v and len(set(v))==len(v) and all(type(s) is int and s>=0 for s in v) for v in seeds.values()),"bad seeds")
 require(isinstance(c["limits"],dict) and c["limits"],"undefined budget")
 return digest(c)
def resume_allowed(c,out,sidecar):
 p=Path(out);s=Path(sidecar)
 require(p.is_file() and s.is_file(),"missing persisted evidence; use new isolated run")
 meta=json.loads(s.read_text())
 require(meta.get("config_sha256")==config_hash(c),"config changed; no resume")
 require(meta.get("output_sha256")==bytes_digest(p),"output changed; no resume")
 return True
def matches_verified_host(current,reference):
 validate_fingerprint(current);validate_fingerprint(reference)
 return digest(current)==digest(reference)
def require_revalidated(c, current_host, measured_backend, golden_digest, expected_golden,
                       evidence_from_this_worker=False, rerun_authorized=False):
 h=config_hash(c)
 require(matches_verified_host(current_host,c["host_fingerprint"]),"hardware/software changed: stop and repeat micro gate on new environment")
 require(measured_backend==c["backend"],"backend missing or changed: stop and revalidate")
 require(isinstance(expected_golden,str) and H64.fullmatch(expected_golden),"invalid golden reference digest")
 require(evidence_from_this_worker and golden_digest==expected_golden,"same-worker golden A not verified")
 require(rerun_authorized,"pilot not approved; no launch")
 return h
def linux_snapshot(text, rss_bytes, disk_free_bytes):
 parsed={}
 required={"MemTotal","MemAvailable","SwapTotal","SwapFree"}
 for ln in text.splitlines():
  if ":" not in ln:continue
  k,rest=ln.split(":",1)
  if k not in required:continue
  t=rest.split()
  require(len(t)==2 and t[1]=="kB" and t[0].isdigit(),"invalid meminfo unit or value")
  parsed[k]=int(t[0])*1024
 require(set(parsed)==required,"memory or swap visibility unavailable")
 require(type(rss_bytes) is int and rss_bytes>0,"process RSS unavailable")
 require(type(disk_free_bytes) is int and disk_free_bytes>=0,"disk visibility unavailable")
 require(0<parsed["MemAvailable"]<=parsed["MemTotal"] and parsed["SwapFree"]<=parsed["SwapTotal"],"inconsistent host resource readings")
 return dict(rss_bytes=rss_bytes,disk_free_bytes=disk_free_bytes,available_fraction=parsed["MemAvailable"]/parsed["MemTotal"],
             swap_total_bytes=parsed["SwapTotal"],swap_used_bytes=parsed["SwapTotal"]-parsed["SwapFree"])
def require_limits(s, start, caps, elapsed_seconds):
 fields={"rss_bytes","disk_free_bytes","available_fraction","swap_total_bytes","swap_used_bytes"}
 require(set(s)==fields and set(start)==fields and all(type(v) in (int,float) and math.isfinite(v) for h in (s,start) for v in h.values()),"missing/invalid resource sample")
 require(s["swap_total_bytes"]==start["swap_total_bytes"],"swap visibility/capacity changed")
 require(s["rss_bytes"]<caps["rss_bytes"],"RSS limit")
 require(s["swap_used_bytes"]-start["swap_used_bytes"]<caps["swap_growth_bytes"],"swap limit")
 require(s["available_fraction"]>=caps["minimum_available_fraction"],"RAM availability limit")
 require(s["disk_free_bytes"]>=caps["minimum_disk_free_bytes"],"disk limit")
 require(0<=elapsed_seconds<caps["wall_seconds"],"wall limit")
 return True
