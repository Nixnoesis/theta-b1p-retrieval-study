# Reproducing the archived retrieval result

## Inspect the release

Extract the release to a new directory. From its root, verify the release files with `shasum -a 256 -c SHA256SUMS.txt` on macOS or `sha256sum -c SHA256SUMS.txt` on Linux. The release manifest covers every file except the manifest itself. Run this before adding locally acquired assets. The 58-entry scientific freeze inventory describes the historical experiment, with external and intentionally withheld items distinguished here. [Publication release manifest](SHA256SUMS.txt) · [Scientific freeze inventory](FROZEN_SHA256SUMS.txt)

You can inspect all 18 reported rankings without acquiring additional inputs. To recompute rankings, install NumPy 2.5.3 and PyArrow 26.0.1 in an isolated CPython 3.13.5 environment. The full Darwin regeneration requirements are in [environment/requirements-darwin-arm64.txt](environment/requirements-darwin-arm64.txt).

## Acquire the fixed gallery

Use the exact dataset row in [ASSET_ACQUISITION_MANIFEST.csv](ASSET_ACQUISITION_MANIFEST.csv). The source is the immutable `weightspacelabs/theta-embeddings` revision `63b277bd5efa1ccb8f87e362c76e59667d74b70d`, file `theta-200M/population.parquet`. The expected size is 24,887,161 bytes, SHA-256 `24aadaaf8aa2603dd56f5b01d0825d96ac303ca1848fb2def62e52ed08f41d7e`.

The following command reads the pinned URLs, writes into a temporary directory next to the destination, checks the expected size and SHA-256, and then places the verified file. It skips an existing file only if it verifies. Pass `--all` in place of `--gallery-only` only when you intend to acquire all 21 pinned inputs (about 4 GB) for regeneration and have assessed the applicable terms. The bundle itself contains neither the gallery nor the model and LAPE files.

```bash
python - --gallery-only <<'PY'
import csv, hashlib, os, shutil, sys, tempfile, urllib.request
from pathlib import Path

def verify(path, row):
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != int(row["expected_bytes"]) or sha != row["expected_sha256"]:
        raise ValueError(f"Hash or size mismatch: {path}")

mode, = sys.argv[1:]
if mode not in {"--gallery-only", "--all"}:
    raise SystemExit("Choose --gallery-only or --all")
with Path("ASSET_ACQUISITION_MANIFEST.csv").open(newline="") as stream:
    rows = [row for row in csv.DictReader(stream)
            if mode == "--all" or row["repo_type"] == "dataset"]
if len(rows) != (21 if mode == "--all" else 1):
    raise ValueError("Unexpected manifest scope")
for row in rows:
    dest = Path(row["destination_path"])
    if dest.is_absolute() or ".." in dest.parts or not row["download_url"].startswith("https://huggingface.co/"):
        raise ValueError("Expected an in-tree path and a pinned Hugging Face URL")
    if dest.exists():
        verify(dest, row)
        print("Already verified", dest)
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        tmp = Path(work) / "download"
        with urllib.request.urlopen(row["download_url"], timeout=60) as response, tmp.open("xb") as out:
            shutil.copyfileobj(response, out)
        verify(tmp, row)
        os.link(tmp, dest)
    print("Acquired and verified", dest)
PY
```

## Score verification without encoding

```bash
python -B scientific-review/verify_scoring.py
```

With the exact gallery, the public files should yield 12 verified vectors, 1,476 windows, 36 ranking profiles, eight directly verified A–B/A–C-Tied distances and six disclosed missing vectors. The full-cohort aggregate is checked from the archived hits, revalidated from vectors where available. Verification checks the original embedding hashes, receipts and score seal. A release contains all 18 receipt files even when the corresponding vector is withheld.

A reader who already has lawful access to exact archived vectors and their receipts can use the following mode. Place all 18 vectors and corresponding JSON sidecars in the reader-supplied directory. Verify each local file against the archive manifest; respect the source terms when seeking the excluded vectors. The strict mode should produce 18 verified vectors, 2,400 windows, 54 ranking profiles and 12 verified pair distances.

```bash
python -B scientific-review/verify_scoring.py --embeddings PATH_TO_EMBEDDINGS --require-complete
```

## Future local regeneration

This section is for an independently authorized local rerun. The public package check has no encoding step.

1. Acquire the 21 pinned manifest inputs under applicable rights. Keep the frozen relative destinations. If the license-unknown checkpoint cannot be used in your situation, retain the published exclusions and report the shorter verification scope.
2. Use `uv python install 3.13.5`, then `uv venv --python 3.13.5`. Activate the new environment and install `environment/requirements-darwin-arm64.txt` with `uv pip install -r environment/requirements-darwin-arm64.txt`. The two direct wheels are pinned by URL and SHA-256. Keep CPU float32, deterministic mode and the original attention backend. The archived Darwin profile describes the tested build. The historical Linux profile remains in the frozen config. [Exact wheel provenance](environment/wheels.json) · [Darwin profile](environment/darwin-profile.json)
3. Validate the exact inputs with `python -B scripts/regenerate.py`. This mode checks hashes and performs no model encoding. [Pinned input checker and opt-in regeneration](scripts/regenerate.py)
4. For a future independent encode run, use an adequately monitored ARM64 macOS host on AC. The original pilot used one worker, a 6.5 GB RSS limit, a 1 GiB swap-growth limit, at least 10% available memory, at least 1 GiB free disk and an external deadline. Independently profile the actual CPU Flash Attention route and validate the numerical environment before interpreting any regenerated result. This portable entry calls the unchanged experimental methods; it does not recreate the original launchd supervision history or regenerate the archived calibration fixture.
5. Choose a new external output directory and run `PYTHONHASHSEED=0 python -B scripts/regenerate.py --output ../theta-b1p-reproduction`. It compares regenerated semantics against the archived semantics before invoking the original 18-encode method. With fresh results, run `python -B scientific-review/verify_scoring.py --regenerated --require-complete --embeddings ../theta-b1p-reproduction/embeddings` for a strict comparison with archived rankings and the original scoring tolerances. A difference is a reproduction result to investigate. The scoring tolerances are not a substitute for the separately defined golden thresholds.

The earlier golden fixture used an archived external AMD reference and a serialized LAPE structure. The raw fixture files are not part of this public bundle. Its traceable receipts and the amendment are preserved. Full clean-host regeneration and cross-platform equivalence beyond one golden fixture remain unverified. [Original failed and amended gates](PROVENANCE.md)
