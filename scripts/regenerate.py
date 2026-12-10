"""Check public reproduction inputs or explicitly regenerate the frozen cohort."""
import argparse
import csv
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "theta-c-tied/authorized_pilot_20261210/FROZEN_CONFIG.json"
EXPECTED_CONFIG = "48e3dbedeab52e9ad0ad45c6d2a67255b0be39b77e69ed715253f06d976bb26b"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_inputs():
    frozen = json.loads(FROZEN.read_text())
    cfg = frozen["config"]
    canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != EXPECTED_CONFIG or frozen["sha256"] != EXPECTED_CONFIG:
        raise ValueError("Frozen configuration digest changed")
    with (ROOT / "ASSET_ACQUISITION_MANIFEST.csv").open(newline="") as stream:
        assets = list(csv.DictReader(stream))
    if len(assets) != 21 or len({a["destination_path"] for a in assets}) != 21:
        raise ValueError("Wrong acquisition scope")
    for item in assets:
        path = ROOT / item["destination_path"]
        if (not path.is_file() or path.stat().st_size != int(item["expected_bytes"])
            or digest(path) != item["expected_sha256"]
            or cfg["assets"][item["destination_path"]] != item["expected_sha256"]):
            raise ValueError(f"Missing or changed pinned input: {item['destination_path']}")
    for rel, expected in cfg["assets"].items():
        if rel.endswith(".py") and "site-packages/" not in rel and (ROOT / rel).exists():
            if digest(ROOT / rel) != expected:
                raise ValueError(f"Original implementation differs: {rel}")
    return cfg


def regenerate(cfg, output):
    if (sys.version_info[:3], sys.platform, platform.machine()) != ((3, 13, 5), "darwin", "arm64"):
        raise RuntimeError("The portable reproduction entry supports the admitted Darwin ARM64 profile")
    packages = dict(cfg["dependencies"])
    packages["torch"] = "2.15.0"
    for name, expected in packages.items():
        if metadata.version(name) != expected:
            raise RuntimeError(f"Runtime version mismatch: {name}")
    theta = metadata.distribution("wsl-theta")
    for rel, expected in cfg["assets"].items():
        if "/site-packages/theta/" in rel and digest(theta.locate_file(rel.split("/site-packages/")[1])) != expected:
            raise RuntimeError(f"Theta wheel source drift: {rel}")
    torch_dist = metadata.distribution("torch")
    torch_source = json.loads(torch_dist.read_text("direct_url.json"))
    wheels = json.loads((ROOT / "environment/wheels.json").read_text())
    if torch_source["url"] != wheels["torch"]["url"]:
        raise RuntimeError("PyTorch install provenance differs from pinned Darwin build")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Start the process with PYTHONHASHSEED=0")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    sys.path.insert(0, str(ROOT / "theta-c-tied"))
    import numpy as np
    import torch
    from dispatch import validate_semantics
    from worker import experimental, semantics_stage

    torch.set_num_threads(cfg["execution"]["intraop"])
    torch.set_num_interop_threads(cfg["execution"]["interop"])
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_grad_enabled(False)
    seed = cfg["execution"]["seeding"]["audit_seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if (torch.cuda.is_available() or torch.get_default_device().type != "cpu"
        or torch.get_default_dtype() != torch.float32 or torch.is_autocast_enabled("cpu")):
        raise RuntimeError("CPU float32 profile required")
    expected_build = json.loads((ROOT / "environment/darwin-profile.json").read_text())["torch_build"]
    if torch.__config__.show() != expected_build:
        raise RuntimeError("PyTorch build profile differs")
    if output.is_relative_to(ROOT):
        raise ValueError("Choose a new output directory outside the immutable package")
    output.mkdir(exist_ok=False)
    shutil.copyfile(FROZEN, output / "FROZEN_CONFIG.json")
    semantics_stage(cfg, output)
    regenerated_semantics = validate_semantics(output / "semantics.jsonl", cfg)
    recorded_semantics = validate_semantics(
        ROOT / "darwin-runtime-3135/golden-amended/experimental.sealed/semantics.jsonl", cfg)
    for observed, expected in zip(regenerated_semantics, recorded_semantics, strict=True):
        for key in ("A_state_sha256", "tokens", "windows", "arms"):
            if observed[key] != expected[key]:
                raise RuntimeError(f"Semantic evidence changed: {observed['repo_id']} / {key}")
    experimental(cfg, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Explicitly regenerate into a new external directory")
    args = parser.parse_args()
    cfg = check_inputs()
    print("21/21 pinned input files verified. Frozen configuration digest matched.", flush=True)
    if args.output:
        regenerate(cfg, args.output.resolve())


if __name__ == "__main__":
    main()
