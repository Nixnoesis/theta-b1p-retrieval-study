#!/usr/bin/env python3
"""Experiment manifest: single source of truth for revisions and run parameters (R6).

    python manifest.py init --theta-revision <40-hex sha> --dataset-revision <40-hex sha> \
        --out experiment_manifest.json [--device cpu] [--batch-size 1]
    python manifest.py resolve   # prints the current main-branch shas (network; UNTESTED helper)

Rules enforced by the scripts that consume the manifest:
  * every revision is a full 40-hex commit sha (branch names are rejected);
  * every Hub download / from_pretrained passes that sha, and the downloaded snapshot path is checked
    to contain `snapshots/<sha>` (recorded revision == enforced revision);
  * every output file carries a JSON sidecar with the manifest's `config_hash`; resuming with a
    different hash raises instead of silently reusing incompatible outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
HERE = Path(__file__).resolve().parent
OUTPUT_AFFECTING = ("theta_repo", "theta_revision", "dataset_repo", "dataset_revision", "backbone",
                    "device", "dtype", "use_amp", "window_size")
PACKAGE_SCRIPTS = ("b0_population_audit.py", "b1_theta_probe.py", "manifest.py")


def require_sha(value: str, what: str) -> str:
    if not isinstance(value, str) or not SHA_RE.match(value):
        raise ValueError(f"{what} must be a full 40-hex commit sha, got {value!r}")
    return value


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment_record() -> dict:
    from importlib import metadata

    pkgs = {}
    for name in ("numpy", "scipy", "pyarrow", "huggingface_hub", "torch", "transformers", "diffusers",
                 "safetensors", "wsl-theta"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    rec = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "packages": pkgs,
           "script_sha256": {s: file_sha256(HERE / s) for s in PACKAGE_SCRIPTS if (HERE / s).exists()}}
    try:
        import torch

        rec["torch_threads"] = torch.get_num_threads()
        rec["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        pass
    return rec


def create(theta_revision: str, dataset_revision: str, *, theta_repo="weightspacelabs/theta-200M",
           dataset_repo="weightspacelabs/theta-embeddings", backbone="theta-200M", device="cpu",
           dtype="float32", use_amp=False, batch_size=1, seeds=None, notes="") -> dict:
    m = {
        "schema": "theta-candidate-b-manifest/2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "upstream_code": {"repo": "github.com/weightspacelabs/theta",
                          "commit": "7953fb4206bb00522661e397c56a4da22c9bd74d", "pypi": "wsl-theta==1.0.2"},
        "theta_repo": theta_repo, "theta_revision": require_sha(theta_revision, "theta_revision"),
        "dataset_repo": dataset_repo, "dataset_revision": require_sha(dataset_revision, "dataset_revision"),
        "backbone": backbone, "device": device, "dtype": dtype, "use_amp": bool(use_amp),
        "window_size": 2048, "batch_size": int(batch_size),
        "seeds": seeds or {"B": [0, 1], "C": [0, 1], "E1": [0, 1], "E2": [0]},
        "notes": notes,
        "environment": environment_record(),
    }
    if dtype != "float32" or use_amp:
        raise ValueError("pre-registered protocol uses float32 without AMP (pipeline default)")
    m["config_hash"] = config_hash(m)
    return m


def config_hash(m: dict) -> str:
    return hashlib.sha256(json.dumps({k: m[k] for k in OUTPUT_AFFECTING}, sort_keys=True).encode()).hexdigest()[:16]


def load(path) -> dict:
    m = json.loads(Path(path).read_text())
    require_sha(m["theta_revision"], "theta_revision")
    require_sha(m["dataset_revision"], "dataset_revision")
    if m.get("config_hash") != config_hash(m):
        raise ValueError("manifest edited after creation: config_hash mismatch; re-run `manifest.py init`")
    return m


def check_snapshot(path, revision: str) -> None:
    """Enforcement check: a huggingface_hub cache path must sit under snapshots/<revision>/."""
    if f"snapshots/{revision}" not in Path(path).as_posix():
        raise RuntimeError(f"downloaded file {path} is not from pinned revision {revision}")


def sidecar_path(target) -> Path:
    return Path(str(target) + ".meta.json")


def write_sidecar(target, manifest: dict, extra: dict) -> None:
    sidecar_path(target).write_text(json.dumps({"config_hash": manifest["config_hash"], **extra}, default=str))


def reusable(target, manifest: dict, overwrite: bool) -> bool:
    """True -> skip (compatible output exists). Raises on an incompatible existing output."""
    t = Path(target)
    if not t.exists() or overwrite:
        return False
    sc = sidecar_path(t)
    if not sc.exists():
        raise RuntimeError(f"{t} exists without sidecar; refuse to reuse (use --overwrite)")
    meta = json.loads(sc.read_text())
    if meta.get("config_hash") != manifest["config_hash"]:
        raise RuntimeError(f"{t} was produced under config {meta.get('config_hash')} != {manifest['config_hash']}")
    return True


def macos_memory_snapshot() -> dict:
    """Swap usage and system memory-free percentage on macOS; empty dict elsewhere."""
    if sys.platform != "darwin":
        return {}
    out = {}
    try:
        s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"used = ([\d.]+)M", s)
        out["swap_used_mb"] = float(m.group(1)) if m else None
    except Exception:  # noqa: BLE001
        out["swap_used_mb"] = None
    try:
        s = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"free percentage: (\d+)%", s)
        out["memory_free_pct"] = int(m.group(1)) if m else None
    except Exception:  # noqa: BLE001
        out["memory_free_pct"] = None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--theta-revision", required=True)
    i.add_argument("--dataset-revision", required=True)
    i.add_argument("--theta-repo", default="weightspacelabs/theta-200M")
    i.add_argument("--backbone", default="theta-200M")
    i.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    i.add_argument("--batch-size", type=int, default=1)
    i.add_argument("--notes", default="")
    i.add_argument("--out", default="experiment_manifest.json")
    sub.add_parser("resolve")
    args = ap.parse_args(argv)
    if args.cmd == "resolve":
        from huggingface_hub import HfApi

        api = HfApi()
        print(json.dumps({"theta-200M": api.model_info("weightspacelabs/theta-200M").sha,
                          "theta-embeddings": api.dataset_info("weightspacelabs/theta-embeddings").sha}, indent=1))
        return 0
    m = create(args.theta_revision, args.dataset_revision, theta_repo=args.theta_repo, backbone=args.backbone,
               device=args.device, batch_size=args.batch_size, notes=args.notes)
    Path(args.out).write_text(json.dumps(m, indent=1))
    print(f"wrote {args.out} config_hash={m['config_hash']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
