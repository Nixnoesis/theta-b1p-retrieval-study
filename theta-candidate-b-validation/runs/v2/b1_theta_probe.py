#!/usr/bin/env python3
"""Stage B1 - controlled interventions on Theta-200M embeddings (Candidate B), package v2.

VALIDATION STATE (see AUDIT_RESPONSE.md): pure helpers and the attribution statistics are unit-
tested; `encode` is smoke-tested against a RANDOMLY INITIALISED tiny ThetaModel from the public
wsl-theta==1.0.2 API (file-identical to repo commit 7953fb4); `analyze`, `fidelity` and
`micro-report` are tested end-to-end on fabricated inputs with known ground truth. Nothing has been
run with the released Theta-200M checkpoint, the bundled LAPE store or real Hub models; `select`
and real-model loading are UNTESTED.

Every subcommand takes --manifest (manifest.py); revisions come only from there and from the
per-model `revision` column of sample.csv (full 40-hex shas, enforced).

Subcommands
  select        candidate sample from the Hub (UNTESTED helper)
  structure     phase 1: keys/shapes/token counts + LAPE vectors from the bundled store (no Theta)
  encode        phase 2: Theta encodes with explicit lape= (store never loaded); arms A B C E1 E2
  micro-report  B1-mu gate: semantics, determinism, resources, cost projection
  fidelity      G1: implementation sanity / numerical compatibility / protocol support (no identity claim)
  analyze       retrieval attribution with baseline-adequacy gate, OOD indicators, scoped statistics
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manifest as mf  # noqa: E402

SNAPSHOT_DATE = "2026-11-11"
WINDOW = 2048
ARM_LABELS = {
    "B": "architecture default re-initialisation (original structure and LAPE)",
    "C": "within-tensor value shuffle (original structure and LAPE; per-tensor marginals kept)",
    "E1": "LAPE vectors deranged within exact-shape classes (original weights)",
    "E2": "all LAPE vectors zero (original weights; out-of-distribution)",
}
# Pre-registered constants (PREREGISTRATION v2 section 7). Not tuned on pilot data.
ZONE_HIGH, ZONE_LOW = 0.8, 0.2
LAMBDA_REF = 0.5            # denominator must reach half of the population-level above-chance signal
LAMBDA_SENSITIVITY = (0.25, 0.75)
REL_PRECISION_MAX = 0.5     # CI half-width of Delta_A <= 0.5 * Delta_A
MIN_PAIRED_PER_TYPE = 3
MIN_USABLE_TYPES = 6

# ---------------------------------------------------------------------------------------------
# Label heuristics (DEVIATION: official rule for domain/task_group is UNKNOWN; secondary only)
# ---------------------------------------------------------------------------------------------
DOMAIN_BY_PIPELINE = {
    "text": {"text-classification", "token-classification", "fill-mask", "question-answering",
             "text-generation", "text2text-generation", "summarization", "translation",
             "sentence-similarity", "zero-shot-classification", "table-question-answering"},
    "vision": {"image-classification", "object-detection", "image-segmentation", "depth-estimation",
               "image-feature-extraction", "keypoint-detection", "mask-generation",
               "unconditional-image-generation", "image-to-image", "video-classification"},
    "audio": {"automatic-speech-recognition", "audio-classification", "text-to-speech",
              "text-to-audio", "audio-to-audio", "voice-activity-detection"},
    "multimodal": {"image-to-text", "visual-question-answering", "zero-shot-image-classification",
                   "image-text-to-text", "document-question-answering", "text-to-image",
                   "zero-shot-object-detection", "video-text-to-text"},
    "tabular": {"tabular-classification", "tabular-regression"},
}
GENERATIVE = {"text-generation", "text2text-generation", "summarization", "translation", "text-to-image",
              "text-to-speech", "text-to-audio", "image-to-text", "image-text-to-text",
              "unconditional-image-generation", "image-to-image"}
DISCRIMINATIVE = {"text-classification", "token-classification", "image-classification", "audio-classification",
                  "object-detection", "image-segmentation", "zero-shot-classification",
                  "zero-shot-image-classification", "question-answering", "automatic-speech-recognition",
                  "fill-mask", "video-classification", "tabular-classification"}


def heuristic_domain(pipeline_tag):
    for dom, tags in DOMAIN_BY_PIPELINE.items():
        if pipeline_tag in tags:
            return dom
    return "unknown"


def heuristic_task_group(pipeline_tag):
    if pipeline_tag in GENERATIVE:
        return "generative"
    if pipeline_tag in DISCRIMINATIVE:
        return "discriminative"
    return "unknown" if not pipeline_tag else "other"


# ---------------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------------
def slug(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def float_keys(state_dict) -> list[str]:
    return [k for k, t in state_dict.items()
            if hasattr(t, "is_floating_point") and t.is_floating_point() and t.numel()]


def tokens_per_tensor(shape, tokensize: int = 256, pack_max_row_width: int = 2) -> int:
    numel = int(np.prod(shape)) if len(shape) else 1
    rows = 1 if len(shape) <= 1 else shape[0]
    feat = numel // rows
    if feat <= pack_max_row_width:
        return math.ceil(numel / tokensize)
    return rows * math.ceil(feat / tokensize)


def estimate_windows(n_params: int) -> int:
    """Rough window count from a parameter count (row padding ignored -> lower bound)."""
    return max(1, math.ceil(n_params / 256 / WINDOW))


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    if n < 2:
        raise ValueError("derangement needs n >= 2")
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def derange_lape_within_shape(keys, shapes, lape: dict, token_counts: dict, seed: int):
    """Arm E1. Holds W, S, P and the multiset of LAPE vectors fixed (hence the token-weighted LAPE
    mean exactly); reassigns name-derived vectors among same-shape tensors. Returns (lape, dose)."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple, list[str]] = {}
    for k in keys:
        groups.setdefault(tuple(shapes[k]), []).append(k)
    new = dict(lape)
    changed = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        perm = derangement(len(members), rng)
        for i, k in enumerate(members):
            new[k] = lape[members[perm[i]]]
            changed += token_counts[k]
    total = sum(token_counts[k] for k in keys)
    return new, (changed / total if total else 0.0)


def shuffle_within_tensors(state_dict, seed: int):
    """Arm C: permute values inside each float tensor (multiset, norm, mean kept per tensor)."""
    import torch

    out = {}
    for k, t in state_dict.items():
        if hasattr(t, "is_floating_point") and t.is_floating_point() and t.numel():
            g = torch.Generator().manual_seed(stable_seed(seed, k) % (2**31))
            flat = t.reshape(-1)
            out[k] = flat[torch.randperm(flat.numel(), generator=g)].reshape(t.shape).clone()
        else:
            out[k] = t
    return out


def intervention_semantics(sd_a, sd_x, arm: str) -> dict:
    """Checks recorded for every encode (micro-pilot gate): what changed and what was preserved."""
    import torch

    keys_a, keys_x = float_keys(sd_a), float_keys(sd_x)
    rec = {"keys_equal": keys_a == keys_x,
           "shapes_equal": all(tuple(sd_a[k].shape) == tuple(sd_x[k].shape) for k in keys_a if k in sd_x),
           "dtypes_equal": all(sd_a[k].dtype == sd_x[k].dtype for k in keys_a if k in sd_x)}
    tot = sum(sd_a[k].numel() for k in keys_a)
    rec["fraction_values_changed"] = float(sum(int((sd_a[k] != sd_x[k]).sum()) for k in keys_a) / tot) if tot else 0.0
    if arm == "C":
        rec["per_tensor_multiset_preserved"] = all(
            torch.equal(sd_a[k].flatten().sort().values, sd_x[k].flatten().sort().values) for k in keys_a)
    return rec


def structural_signature(keys, shapes) -> str:
    return hashlib.sha256(json.dumps([[k, list(shapes[k])] for k in keys]).encode()).hexdigest()[:16]


def pooled_embedding(latents, valid_masks) -> np.ndarray:
    import torch

    parts = [z[m.to(z.device)].float().cpu() for z, m in zip(latents, valid_masks)]
    return torch.cat(parts).mean(0).numpy().astype(np.float32)


def cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def cosine_matrix(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return A @ B.T


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def multiset_jaccard(a, b) -> float:
    from collections import Counter

    ca, cb = Counter(a), Counter(b)
    union = sum((ca | cb).values())
    return sum((ca & cb).values()) / union if union else 1.0


def peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def mcnemar_exact(h1, h2) -> dict:
    from scipy.stats import binomtest

    h1, h2 = np.asarray(h1, bool), np.asarray(h2, bool)
    b = int(np.sum(h1 & ~h2)); c = int(np.sum(~h1 & h2))
    return {"a_only": b, "arm_only": c, "p_value": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}


# ---------------------------------------------------------------------------------------------
# Attribution statistics (R2, R4, R5)
# ---------------------------------------------------------------------------------------------
def _type_balanced(acc_by_type: dict) -> float:
    return float(np.mean(list(acc_by_type.values()))) if acc_by_type else float("nan")


def _estimates(recs_by_type: dict):
    """Type-balanced Acc_A, Acc_X, chance from {type: (hA[], hX[], chance[])}."""
    a = {t: v[0].mean() for t, v in recs_by_type.items()}
    x = {t: v[1].mean() for t, v in recs_by_type.items()}
    c = {t: v[2].mean() for t, v in recs_by_type.items()}
    return _type_balanced(a), _type_balanced(x), _type_balanced(c)


def _rho(acc_a, acc_x, chance):
    d = acc_a - chance
    return (acc_x - chance) / d if d > 0 else float("nan")


def _conservative_ci(values: np.ndarray, alpha: float):
    """Percentile CI that keeps undefined replicates: they count as -inf for the lower bound and
    +inf for the upper bound (never silently dropped)."""
    lo_arr = np.where(np.isfinite(values), values, -np.inf)
    hi_arr = np.where(np.isfinite(values), values, np.inf)
    return [float(np.quantile(lo_arr, alpha / 2, method="lower")),
            float(np.quantile(hi_arr, 1 - alpha / 2, method="higher"))]


def classify_zone(ci) -> str:
    lo, hi = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "INCONCLUSIVE"
    if lo >= ZONE_HIGH:
        return "HIGH_RETENTION"
    if hi <= ZONE_LOW:
        return "RETRIEVAL_SENSITIVE"
    if lo > ZONE_LOW and hi < ZONE_HIGH:
        return "PARTIAL_RETENTION"
    return "INCONCLUSIVE"


def baseline_gate(delta_a: float, delta_a_ci, delta_ref: float | None, lam: float = LAMBDA_REF) -> dict:
    """Pre-registered adequacy gate for interpreting rho (PREREGISTRATION v2 7.1)."""
    reasons = []
    if delta_ref is None or not np.isfinite(delta_ref):
        return {"passed": False, "reasons": ["NO_B0_REFERENCE"], "lambda": lam}
    if delta_ref <= 0:
        return {"passed": False, "reasons": ["REFERENCE_PHENOMENON_ABSENT"], "lambda": lam}
    lo, hi = delta_a_ci
    if not lo > 0:
        reasons.append("DELTA_A_NOT_RESOLVABLY_POSITIVE")
    if not lo >= lam * delta_ref:
        reasons.append("DELTA_A_BELOW_LAMBDA_TIMES_REFERENCE")
    if not (delta_a > 0 and (hi - lo) / 2 <= REL_PRECISION_MAX * delta_a):
        reasons.append("DELTA_A_TOO_IMPRECISE")
    return {"passed": not reasons, "reasons": reasons, "lambda": lam, "delta_ref": delta_ref,
            "threshold": lam * delta_ref}


def permitted_claim(arm: str, outcome: str, ood_flags: list[str], fidelity: str) -> str:
    """The strongest statement the pre-registration allows for one arm. No causal wording."""
    what = ARM_LABELS.get(arm, arm)
    caveat = "" if not ood_flags else f" OOD indicators present ({', '.join(ood_flags)}): treat as a robustness observation, not attribution."
    fid = "" if fidelity == "PROTOCOL_COMPATIBILITY_SUPPORTED_IDENTITY_UNVERIFIED" else \
        f" Protocol fidelity status: {fidelity}."
    if outcome == "BASELINE_INADEQUATE_FOR_ATTRIBUTION":
        return f"Arm {arm}: no attribution statement; the original retrieval signal was not adequate to interpret retention.{fid}"
    if outcome in ("ARM_COVERAGE_INSUFFICIENT", "UNCLASSIFIED"):
        return f"Arm {arm}: no attribution statement ({outcome}).{fid}"
    if outcome == "HIGH_RETENTION":
        return (f"Arm {arm} ({what}): above-chance model_type 1-NN agreement was largely retained. Retrieval in this "
                f"sampling frame does not require the specific trained values, under this intervention. This does not "
                f"show that structural metadata alone suffices, nor that Theta ignores weights.{caveat}{fid}")
    if outcome == "RETRIEVAL_SENSITIVE":
        return (f"Arm {arm} ({what}): retrieval was sensitive to this weight intervention. This does not show that "
                f"trained weights carry label-predictive information beyond structure; out-of-distribution "
                f"displacement is an alternative explanation.{caveat}{fid}")
    if outcome == "PARTIAL_RETENTION":
        return f"Arm {arm} ({what}): partial retention; report effect sizes only.{caveat}{fid}"
    return f"Arm {arm} ({what}): inconclusive; report effect sizes only.{caveat}{fid}"


def attribution_analysis(records: list[dict], arm: str, delta_ref: float | None, alpha: float = 0.025,
                         B: int = 2000, seed: int = 0, ood_flags=(), fidelity: str = "UNASSESSED") -> dict:
    """records: [{"type", "chance", "hit_A", "hit_X"}] per query; hits are seed-averaged rates in
    [0,1] or NaN when missing. Pairs are formed per query; unmatched queries are counted.

    Estimand: type-balanced retention within the selected model types' eligible sampling frames
    (types are fixed strata; models resampled within type). Type-level cluster bootstrap is reported
    separately as a descriptive heterogeneity interval.
    """
    rng = np.random.default_rng(seed)
    by_type: dict = {}
    unmatched = {}
    for r in records:
        t = r["type"]
        if np.isfinite(r["hit_A"]) and np.isfinite(r["hit_X"]):
            by_type.setdefault(t, []).append((r["hit_A"], r["hit_X"], r["chance"]))
        else:
            unmatched[t] = unmatched.get(t, 0) + 1
    usable = {t: tuple(np.array(c) for c in zip(*v)) for t, v in by_type.items() if len(v) >= MIN_PAIRED_PER_TYPE}
    excluded = {t: len(v) for t, v in by_type.items() if len(v) < MIN_PAIRED_PER_TYPE}
    out = {"arm": arm, "n_types_usable": len(usable), "types_excluded_lt_min_pairs": excluded,
           "unmatched_queries_by_type": unmatched, "alpha": alpha}
    if len(usable) < MIN_USABLE_TYPES:
        out["outcome"] = "ARM_COVERAGE_INSUFFICIENT"
        out["permitted_claim"] = permitted_claim(arm, out["outcome"], list(ood_flags), fidelity)
        return out
    acc_a, acc_x, chance = _estimates(usable)
    out.update(acc_A=acc_a, acc_X=acc_x, chance=chance, delta_A=acc_a - chance, delta_X=acc_x - acc_a,
               rho=_rho(acc_a, acc_x, chance))
    out["per_type"] = {t: {"n_paired": int(len(v[0])), "acc_A": float(v[0].mean()), "acc_X": float(v[1].mean()),
                           "chance": float(v[2].mean()), "delta_A": float(v[0].mean() - v[2].mean()),
                           "rho": _rho(v[0].mean(), v[1].mean(), v[2].mean())} for t, v in usable.items()}
    # stratified bootstrap (within-type resampling, paired)
    reps = np.empty((B, 3))
    types = list(usable)
    for b in range(B):
        samp = {}
        for t in types:
            v = usable[t]
            pick = rng.integers(0, len(v[0]), len(v[0]))
            samp[t] = (v[0][pick], v[1][pick], v[2][pick])
        reps[b] = _estimates(samp)
    d_a = reps[:, 0] - reps[:, 2]
    rho_reps = np.where(d_a > 0, (reps[:, 1] - reps[:, 2]) / np.where(d_a > 0, d_a, 1), np.nan)
    q = [alpha / 2, 1 - alpha / 2]
    out["ci"] = {"acc_A": list(map(float, np.quantile(reps[:, 0], q))),
                 "acc_X": list(map(float, np.quantile(reps[:, 1], q))),
                 "delta_A": list(map(float, np.quantile(d_a, q))),
                 "delta_X": list(map(float, np.quantile(reps[:, 1] - reps[:, 0], q))),
                 "rho": _conservative_ci(rho_reps, alpha)}
    out["bootstrap_replicates_nonpositive_denominator"] = int(np.sum(~(d_a > 0)))
    out["bootstrap_B"] = B
    gate = baseline_gate(out["delta_A"], out["ci"]["delta_A"], delta_ref)
    out["baseline_gate"] = gate
    out["baseline_gate_sensitivity"] = {str(l): baseline_gate(out["delta_A"], out["ci"]["delta_A"], delta_ref, l)["passed"]
                                        for l in LAMBDA_SENSITIVITY}
    if not gate["passed"]:
        out["outcome"] = "UNCLASSIFIED" if gate["reasons"] == ["NO_B0_REFERENCE"] else "BASELINE_INADEQUATE_FOR_ATTRIBUTION"
    else:
        out["outcome"] = classify_zone(out["ci"]["rho"])
    # descriptive: type-cluster bootstrap and leave-one-type-out
    creps = []
    for _ in range(B):
        pick = rng.integers(0, len(types), len(types))
        samp = {i: usable[types[j]] for i, j in enumerate(pick)}
        creps.append(_rho(*_estimates(samp)))
    out["descriptive_type_cluster_ci_rho"] = _conservative_ci(np.array(creps), alpha)
    loto = {}
    for t in types:
        rest = {k: v for k, v in usable.items() if k != t}
        loto[t] = _rho(*_estimates(rest))
    out["leave_one_type_out_rho"] = loto
    if out["outcome"] in ("HIGH_RETENTION", "RETRIEVAL_SENSITIVE", "PARTIAL_RETENTION"):
        flips = [t for t, r in loto.items() if not np.isfinite(r) or
                 (out["outcome"] == "HIGH_RETENTION" and r < ZONE_HIGH) or
                 (out["outcome"] == "RETRIEVAL_SENSITIVE" and r > ZONE_LOW) or
                 (out["outcome"] == "PARTIAL_RETENTION" and not ZONE_LOW < r < ZONE_HIGH)]
        out["not_robust_to_dropping_types"] = flips
    out["ood_flags"] = list(ood_flags)
    out["permitted_claim"] = permitted_claim(arm, out["outcome"], list(ood_flags), fidelity)
    return out


def ood_indicators(a_norms, x_norms, a_maxcos, x_maxcos, pop_norm_range, a_top1_share, x_top1_share) -> dict:
    """Descriptive OOD indicators for one arm relative to the arm-A embeddings of the same models
    (real post-snapshot models) and the population norm range. None is a definitive detector."""
    a_norms, x_norms, a_maxcos, x_maxcos = map(np.asarray, (a_norms, x_norms, a_maxcos, x_maxcos))
    flags = []
    lo, hi = pop_norm_range
    frac_norm_out = float(np.mean((x_norms < lo) | (x_norms > hi)))
    if frac_norm_out > 0.5:
        flags.append("NORM_OUTSIDE_POPULATION_RANGE")
    if np.median(x_maxcos) < np.quantile(a_maxcos, 0.05):
        flags.append("FAR_FROM_POPULATION_MANIFOLD")
    if x_top1_share is not None and x_top1_share >= 0.5 and (a_top1_share is None or a_top1_share < 0.5):
        flags.append("NN_LABEL_ATTRACTOR")
    return {"flags": flags, "fraction_norm_outside_population_range": frac_norm_out,
            "median_norm_A": float(np.median(a_norms)), "median_norm_X": float(np.median(x_norms)),
            "median_max_cos_A": float(np.median(a_maxcos)), "median_max_cos_X": float(np.median(x_maxcos)),
            "top1_label_share_A": a_top1_share, "top1_label_share_X": x_top1_share}


def fidelity_status(sanity: dict, anchors: dict, references: dict, manifold: dict) -> dict:
    """G1 (R3). anchors/references: {repo_id: {"model_type", "max_cos"}}; references are
    post-snapshot models (cannot be population rows). manifold: {"median_norm_in_range", "median_max_cos_ok"}.
    Identity of any population row is never verifiable (no model ids)."""
    out = {"identity_verification": "NOT_POSSIBLE_WITHOUT_POPULATION_MODEL_IDS"}
    if not all(sanity.values()):
        out.update(status="FAIL_IMPLEMENTATION_SANITY", failed=[k for k, v in sanity.items() if not v])
        return out
    if not (manifold.get("median_norm_in_range") and manifold.get("median_max_cos_ok")):
        out.update(status="PROTOCOL_INCOMPATIBLE", manifold=manifold)
        return out
    supported = []
    for rid, a in anchors.items():
        refs = [r["max_cos"] for r in references.values() if r["model_type"] == a["model_type"]]
        if len(refs) < 2:
            continue
        if (1 - a["max_cos"]) <= 0.1 * min(1 - x for x in refs):
            supported.append(rid)
    out["anchors_separated_from_references"] = supported
    out["status"] = ("PROTOCOL_COMPATIBILITY_SUPPORTED_IDENTITY_UNVERIFIED" if len(supported) >= 2
                     else "NUMERICALLY_COMPATIBLE_PROTOCOL_NOT_FULLY_VERIFIED")
    return out


# ---------------------------------------------------------------------------------------------
# Sample I/O
# ---------------------------------------------------------------------------------------------
SAMPLE_FIELDS = ["repo_id", "revision", "arch_class", "model_type", "pipeline_tag", "domain_label",
                 "task_group_label", "created_at", "n_params", "split"]


def read_sample(path, splits=None, require_revision=True) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty sample CSV")
    missing = [c for c in ("repo_id", "model_type", "split", "revision") if c not in rows[0]]
    if missing:
        raise ValueError(f"sample CSV missing columns {missing}")
    if splits is not None:
        rows = [r for r in rows if r["split"] in set(splits)]
    if require_revision:
        for r in rows:
            mf.require_sha(r["revision"], f"revision of {r['repo_id']}")
    return rows


# ---------------------------------------------------------------------------------------------
# select (UNTESTED)
# ---------------------------------------------------------------------------------------------
def cmd_select(args) -> int:
    from huggingface_hub import HfApi

    api = HfApi()
    rng = np.random.default_rng(args.seed)
    rows = []
    for mt in args.model_types:
        cands = []
        for m in api.list_models(filter=[mt, "transformers", "safetensors"], sort="downloads", limit=args.scan):
            try:
                info = api.model_info(m.id)
            except Exception as e:  # noqa: BLE001
                print(f"[select] skip {m.id}: {e}", file=sys.stderr); continue
            created = str(getattr(info, "created_at", "") or "")[:10]
            n_params = getattr(getattr(info, "safetensors", None), "total", None)
            cfg = getattr(info, "config", None) or {}
            if cfg.get("model_type") != mt or not created or created <= args.after:
                continue
            if n_params is None or n_params > args.max_params:
                continue
            cands.append({"repo_id": info.id, "revision": info.sha, "arch_class": (cfg.get("architectures") or [""])[0],
                          "model_type": mt, "pipeline_tag": info.pipeline_tag or "",
                          "domain_label": heuristic_domain(info.pipeline_tag),
                          "task_group_label": heuristic_task_group(info.pipeline_tag),
                          "created_at": created, "n_params": n_params})
        cands.sort(key=lambda r: r["repo_id"])            # deterministic before the seeded draw
        picked = [cands[i] for i in rng.permutation(len(cands))[: args.per_type]]
        for j, r in enumerate(picked):
            r["split"] = "pilot" if j < args.pilot_per_type else "confirmatory"
        rows += picked
        print(f"[select] {mt}: {len(cands)} eligible, {len(picked)} picked", file=sys.stderr)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SAMPLE_FIELDS); w.writeheader(); w.writerows(rows)
    return 0


# ---------------------------------------------------------------------------------------------
# Model loading (UNTESTED with real Hub models)
# ---------------------------------------------------------------------------------------------
def load_hf_model(repo_id: str, revision: str, arch_class: str | None):
    """Like notebooks/embed.ipynb section 4: transformers class from config.architectures[0], fp32, eval,
    CPU, at the pinned revision."""
    import torch
    import transformers

    mf.require_sha(revision, f"revision of {repo_id}")
    config = transformers.AutoConfig.from_pretrained(repo_id, revision=revision)
    name = arch_class or (config.architectures or [None])[0]
    cls = getattr(transformers, name, None) if name else None
    cls = cls or transformers.AutoModel
    try:
        model = cls.from_pretrained(repo_id, revision=revision, dtype=torch.float32)
    except TypeError:
        model = cls.from_pretrained(repo_id, revision=revision, torch_dtype=torch.float32)
    return model.float().eval(), config, cls


def reinit_state_dict(cls, config, seed: int, reference):
    import torch

    torch.manual_seed(seed)
    model = cls._from_config(config).float()
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if list(sd) != list(reference):
        raise ValueError("re-initialised key order differs from original")
    for k in sd:
        if tuple(sd[k].shape) != tuple(reference[k].shape) or sd[k].dtype != reference[k].dtype:
            raise ValueError(f"re-initialised tensor mismatch at {k}")
    return sd


def StateDictModule(sd):
    """nn.Module whose state_dict() returns the prepared dict (pipeline.encode only needs that)."""
    import torch

    class _M(torch.nn.Module):
        def __init__(self, sd):
            super().__init__()
            self._sd = sd

        def state_dict(self, *a, **k):
            return dict(self._sd)

    return _M(sd)


# ---------------------------------------------------------------------------------------------
# structure (phase 1)
# ---------------------------------------------------------------------------------------------
def lape_dir(manifest) -> Path:
    from huggingface_hub import hf_hub_download

    files = [hf_hub_download(manifest["theta_repo"], f"preprocessing/{f}", revision=manifest["theta_revision"])
             for f in ("lape_config.json", "lape_index.json", "lape.safetensors")]
    for f in files:
        mf.check_snapshot(f, manifest["theta_revision"])
    return Path(files[0]).parent


def cmd_structure(args) -> int:
    import torch
    from theta.lape import LAPE_CONFIG, LAPEStore, layer_string

    manifest = mf.load(args.manifest)
    pre = lape_dir(manifest)
    cfg = json.loads((pre / "lape_config.json").read_text())
    cfg_check = {k: cfg.get(k) == LAPE_CONFIG.get(k) for k in ("string_format", "dim", "api_model", "tokenizer_revision")}
    store = LAPEStore(pre)
    work = Path(args.work); out = work / "struct"; out.mkdir(parents=True, exist_ok=True)
    log = open(work / "structure_log.jsonl", "a")
    log.write(json.dumps({"event": "start", "config_hash": manifest["config_hash"], "lape_config_matches_package": cfg_check,
                          "memory": mf.macos_memory_snapshot()}) + "\n")
    for row in read_sample(args.sample, args.splits):
        rid = row["repo_id"]
        target = out / f"{slug(rid)}.pt"
        if mf.reusable(target, manifest, args.overwrite):
            continue
        rec = {"repo_id": rid, "revision": row["revision"], "status": "ok"}
        try:
            model, config, cls = load_hf_model(rid, row["revision"], row.get("arch_class"))
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            keys = float_keys(sd)
            shapes = {k: tuple(sd[k].shape) for k in keys}
            strings = {k: layer_string(k, shapes[k]) for k in keys}
            found = store.lookup(sorted(set(strings.values())))
            missing = [k for k in keys if strings[k] not in found]
            rec.update(n_tensors=len(keys), n_missing_lape=len(missing),
                       n_params=int(sum(int(np.prod(s)) for s in shapes.values())),
                       config_model_type=getattr(config, "model_type", None))
            if rec["config_model_type"] != row["model_type"]:
                rec["status"] = "excluded_model_type_mismatch"
            elif missing:
                rec["status"] = "excluded_missing_lape"; rec["missing_examples"] = missing[:5]
            else:
                tok = {k: tokens_per_tensor(shapes[k]) for k in keys}
                torch.save({"repo_id": rid, "revision": row["revision"], "keys": keys, "shapes": shapes,
                            "token_counts": tok, "lape": {k: found[strings[k]].clone() for k in keys},
                            "signature": structural_signature(keys, shapes), "model_type": row["model_type"],
                            "arch_class": cls.__name__}, target)
                mf.write_sidecar(target, manifest, {"repo_id": rid, "revision": row["revision"]})
                rec.update(n_tokens=int(sum(tok.values())), n_windows=math.ceil(sum(tok.values()) / WINDOW),
                           signature=structural_signature(keys, shapes))
            del model, sd
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"; rec["error"] = repr(e)[:500]
        rec["peak_rss_gb"] = round(peak_rss_gb(), 3)
        rec["memory"] = mf.macos_memory_snapshot()
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"[structure] {rid}: {rec['status']}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------------------------
# encode (phase 2)
# ---------------------------------------------------------------------------------------------
def encode_one(pipeline, sd, lape, batch_size: int, verify_pooling: bool = False):
    module = StateDictModule(sd)
    t0 = time.time()
    encoded = pipeline.encode(module, lape=lape, batch_size=batch_size)
    seconds = time.time() - t0
    windows = pipeline.prepare_state(encoded.state_dict, lape)
    valid = [w.mask.any(dim=-1) for w in windows]
    emb = pooled_embedding(encoded.latents, valid)
    info = {"seconds": round(seconds, 2), "n_windows": len(windows),
            "n_valid_tokens": int(sum(int(v.sum()) for v in valid)),
            "finite": bool(np.isfinite(emb).all()), "shape": list(emb.shape)}
    info["seconds_per_window"] = round(seconds / max(1, len(windows)), 3)
    if verify_pooling:  # independent route: model.encode on prepared windows, masked mean
        import torch

        z = pipeline.model.encode([w.tokens for w in windows], [w.pos for w in windows],
                                  signals=[w.signals for w in windows], batch_size=batch_size)
        direct = torch.cat([zi[w.mask.any(-1)].float() for zi, w in zip(z, windows)]).mean(0).numpy()
        info["pooling_max_abs_diff_independent_route"] = float(np.max(np.abs(direct - emb)))
    del encoded
    return emb, info


def lape_store_untouched(pipeline) -> bool:
    store = pipeline.lape_resolver.store
    return store is None or ("embeddings" not in store.__dict__ and "index" not in store.__dict__)


def build_arm(arm, seed, rid, sd_a, st, cls, config):
    import torch

    lape, dose = st["lape"], None
    if arm == "A":
        sd = sd_a
    elif arm == "B":
        sd = reinit_state_dict(cls, config, seed=stable_seed("B", rid, seed) % (2**31), reference=sd_a)
    elif arm == "C":
        sd = shuffle_within_tensors(sd_a, seed=stable_seed("C", rid, seed))
    elif arm == "E1":
        sd = sd_a
        lape, dose = derange_lape_within_shape(st["keys"], st["shapes"], st["lape"], st["token_counts"],
                                               seed=stable_seed("E1", rid, seed))
    elif arm == "E2":
        sd = sd_a
        lape = {k: torch.zeros_like(v) for k, v in st["lape"].items()}
        dose = 1.0
    else:
        raise ValueError(arm)
    return sd, lape, dose


def cmd_encode(args) -> int:
    import torch
    from theta import WeightSpacePipeline

    manifest = mf.load(args.manifest)
    torch.set_grad_enabled(False)
    pipeline = WeightSpacePipeline.from_pretrained(manifest["theta_repo"], revision=manifest["theta_revision"])
    pipeline = pipeline.to(manifest["device"])
    work = Path(args.work)
    emb_dir = work / "emb"; emb_dir.mkdir(parents=True, exist_ok=True)
    log = open(work / "encode_manifest.jsonl", "a")
    model_cfg = pipeline.model.config
    log.write(json.dumps({"event": "start", "config_hash": manifest["config_hash"], "theta_revision": manifest["theta_revision"],
                          "theta_d_model": getattr(model_cfg, "d_model", None), "theta_num_layers": getattr(model_cfg, "num_layers", None),
                          "theta_n_params": int(sum(p.numel() for p in pipeline.model.parameters())),
                          "use_amp": pipeline.config["use_amp"], "device": manifest["device"],
                          "batch_size": args.batch_size, "environment": mf.environment_record(),
                          "memory": mf.macos_memory_snapshot()}) + "\n")
    for row in read_sample(args.sample, args.splits):
        rid = row["repo_id"]
        sp = work / "struct" / f"{slug(rid)}.pt"
        if not sp.exists():
            continue
        mf.reusable(sp, manifest, overwrite=False)  # raises if structure came from another config
        st = torch.load(sp, weights_only=False)
        if st["revision"] != row["revision"]:
            raise RuntimeError(f"{rid}: revision differs between phases")
        model, config, cls = load_hf_model(rid, row["revision"], st["arch_class"])
        sd_a = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if float_keys(sd_a) != st["keys"]:
            raise RuntimeError(f"{rid}: key list differs between phases")
        arms = ["A"] if row["split"] == "anchor" else args.arms
        jobs = [(a, s) for a in arms for s in ([0] if a == "A" else manifest["seeds"].get(a, [0])[: args.max_seeds])]
        for arm, s in jobs:
            target = emb_dir / f"{slug(rid)}__{arm}__s{s}.npy"
            if mf.reusable(target, manifest, args.overwrite):
                continue
            before = mf.macos_memory_snapshot()
            sd, lape, dose = build_arm(arm, s, rid, sd_a, st, cls, config)
            emb, info = encode_one(pipeline, sd, lape, args.batch_size, verify_pooling=args.verify_pooling and arm == "A")
            sem = intervention_semantics(sd_a, sd, arm) if arm in ("B", "C") else {}
            np.save(target, emb)
            meta = {"repo_id": rid, "revision": row["revision"], "arm": arm, "seed": s, "lape_dose": dose,
                    "raw_norm": float(np.linalg.norm(emb)), **info}
            mf.write_sidecar(target, manifest, meta)
            rec = {**meta, "split": row["split"], "semantics": sem, "peak_rss_gb": round(peak_rss_gb(), 3),
                   "store_untouched": lape_store_untouched(pipeline), "memory_before": before,
                   "memory_after": mf.macos_memory_snapshot()}
            if arm == "A" and args.repeat_a:
                emb2, _ = encode_one(pipeline, sd, lape, args.batch_size)
                rec["repeat_A_bitwise_equal"] = bool(np.array_equal(emb, emb2))
                rec["repeat_A_max_abs_diff"] = float(np.max(np.abs(emb - emb2)))
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"[encode] {rid} {arm} s{s}: {info['seconds']}s, {info['n_windows']} windows", file=sys.stderr)
        if args.compare_device:
            emb_cpu = np.load(emb_dir / f"{slug(rid)}__A__s0.npy")
            pipeline.to(args.compare_device)
            emb_dev, info = encode_one(pipeline, sd_a, st["lape"], args.batch_size)
            pipeline.to(manifest["device"])
            target = emb_dir.parent / "device_compare" / f"{slug(rid)}__A__{args.compare_device}.npy"
            target.parent.mkdir(exist_ok=True)
            np.save(target, emb_dev)
            log.write(json.dumps({"repo_id": rid, "event": "device_compare", "device": args.compare_device,
                                  "cosine_to_primary": cosine(emb_cpu, emb_dev),
                                  "max_abs_diff": float(np.max(np.abs(emb_cpu - emb_dev))), **info}) + "\n")
        del model, sd_a
    return 0


# ---------------------------------------------------------------------------------------------
# micro-report (B1-mu gate, R7)
# ---------------------------------------------------------------------------------------------
def read_jsonl(path) -> list[dict]:
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def cost_projection(sample_rows, sec_per_window: float, arms_per_model: int) -> dict:
    out = {}
    for split in ("pilot", "confirmatory"):
        rows = [r for r in sample_rows if r["split"] == split]
        win = sum(estimate_windows(int(float(r.get("n_params") or 0))) for r in rows)
        out[split] = {"models": len(rows), "windows_lower_bound": win,
                      "hours": round(win * arms_per_model * sec_per_window / 3600, 2)}
    return out


def cmd_micro_report(args) -> int:
    manifest = mf.load(args.manifest)
    work = Path(args.work)
    enc = [r for r in read_jsonl(work / "encode_manifest.jsonl") if r.get("split") == "micro"]
    start = [r for r in read_jsonl(work / "encode_manifest.jsonl") if r.get("event") == "start"]
    struct = [r for r in read_jsonl(work / "structure_log.jsonl") if r.get("repo_id")]
    checks = {}
    checks["checkpoint_revision_enforced"] = bool(start) and start[-1].get("theta_revision") == manifest["theta_revision"]
    checks["theta_size_matches_200M"] = bool(start) and abs((start[-1].get("theta_n_params") or 0) - 216_200_000) < 2_000_000
    checks["lape_coverage"] = any(r.get("status") == "ok" for r in struct)
    arms_done = {r["arm"] for r in enc}
    checks["arms_A_B_C_present"] = {"A", "B", "C"} <= arms_done
    checks["finite_and_shape"] = bool(enc) and all(r.get("finite") and r.get("shape") == [128] for r in enc)
    checks["store_untouched"] = bool(enc) and all(r.get("store_untouched") for r in enc)
    sem_b = [r["semantics"] for r in enc if r["arm"] == "B"]
    sem_c = [r["semantics"] for r in enc if r["arm"] == "C"]
    checks["B_semantics"] = bool(sem_b) and all(s["keys_equal"] and s["shapes_equal"] and s["dtypes_equal"]
                                                and s["fraction_values_changed"] > 0.5 for s in sem_b)
    checks["C_semantics"] = bool(sem_c) and all(s["keys_equal"] and s.get("per_tensor_multiset_preserved")
                                                and s["fraction_values_changed"] > 0.5 for s in sem_c)
    rep = [r for r in enc if "repeat_A_bitwise_equal" in r]
    checks["repeat_A_deterministic"] = bool(rep) and all(r["repeat_A_bitwise_equal"] for r in rep)
    pool = [r for r in enc if "pooling_max_abs_diff_independent_route" in r]
    checks["pooling_independent_route_agrees"] = bool(pool) and all(r["pooling_max_abs_diff_independent_route"] < 1e-5 for r in pool)
    peak = max([r.get("peak_rss_gb", 0) for r in enc] + [r.get("peak_rss_gb", 0) for r in struct] + [0])
    checks["peak_rss_below_6_5_gb"] = peak < 6.5
    swaps = [(r.get("memory_after") or {}).get("swap_used_mb") for r in enc]
    swaps = [s for s in swaps if s is not None]
    swap0 = (start[-1].get("memory") or {}).get("swap_used_mb") if start else None
    swap_growth = (max(swaps) - swap0) if swaps and swap0 is not None else None
    checks["swap_growth_below_1gb"] = swap_growth is None or swap_growth < 1024
    free = [(r.get("memory_after") or {}).get("memory_free_pct") for r in enc]
    free = [f for f in free if f is not None]
    checks["memory_free_pct_min_at_least_10"] = not free or min(free) >= 10
    spw = float(np.median([r["seconds_per_window"] for r in enc])) if enc else float("nan")
    arms_per_model = 1 + 2 + 2 + 2  # A + 2xB + 2xC + 2xE1 (pre-registered)
    dev = [r for r in read_jsonl(work / "encode_manifest.jsonl") if r.get("event") == "device_compare"]
    report = {"config_hash": manifest["config_hash"], "checks": checks, "all_required_passed": all(checks.values()),
              "peak_rss_gb": peak, "swap_growth_mb": swap_growth, "median_seconds_per_window": spw,
              "device_compare": dev,
              "mps_usable": bool(dev) and all(d["cosine_to_primary"] >= 0.9999 for d in dev),
              "cost_projection_hours": cost_projection(read_sample(args.sample, require_revision=False), spw, arms_per_model)
              if np.isfinite(spw) else None,
              "note": "Projection uses a lower-bound window count from n_params; real counts come from structure."}
    (work / "micro_report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"all_required_passed": report["all_required_passed"], "failed": [k for k, v in checks.items() if not v],
                      "median_seconds_per_window": spw, "projection": report["cost_projection_hours"]}, indent=1))
    return 0 if report["all_required_passed"] else 2


# ---------------------------------------------------------------------------------------------
# analysis helpers shared by fidelity / analyze
# ---------------------------------------------------------------------------------------------
def load_embeddings(work: Path, manifest: dict) -> dict:
    E: dict[tuple[str, str], list[tuple[int, np.ndarray]]] = {}
    for p in sorted((work / "emb").glob("*.npy")):
        meta_p = mf.sidecar_path(p)
        if not meta_p.exists():
            raise RuntimeError(f"{p} has no sidecar")
        meta = json.loads(meta_p.read_text())
        if meta["config_hash"] != manifest["config_hash"]:
            raise RuntimeError(f"{p} produced under config {meta['config_hash']}; refuse to mix")
        s_, arm, seed = p.stem.rsplit("__", 2)
        E.setdefault((s_, arm), []).append((int(seed[1:]), np.load(p)))
    return {k: [v for _, v in sorted(vs)] for k, vs in E.items()}


class PopulationIndex:
    def __init__(self, path):
        from b0_population_audit import ExactGallery, load_population, normalize

        pop = load_population(path)
        self.labels = pop["labels"]
        self.raw_norms = np.linalg.norm(pop["X"], axis=1)
        self.Pn = normalize(pop["X"])
        self.gallery = ExactGallery(self.Pn, pop["X"])
        self.norm_range = tuple(np.quantile(self.raw_norms, [0.005, 0.995]))

    def nearest(self, vec, banned_rows=None):
        """Exact 1-NN index (lowest index among exact ties) and its cosine; banned rows excluded."""
        q = (vec / np.linalg.norm(vec))[None].astype(np.float32)
        banned_fn = None
        if banned_rows is not None and len(banned_rows):
            cols = np.unique(self.gallery.col_of_row[banned_rows])
            mask = np.zeros(self.gallery.u, bool); mask[cols] = True
            banned_fn = lambda s, e: np.broadcast_to(mask, (e - s, len(mask)))  # noqa: E731
        idx = int(self.gallery.nearest(q, None, banned_fn)[0])
        return idx, float(self.Pn[idx] @ q[0]) if idx >= 0 else float("nan")


def b0_reference_delta(b0_results_path, backbone: str, label: str) -> float | None:
    if not b0_results_path:
        return None
    res = json.loads(Path(b0_results_path).read_text())
    o = res[backbone]["B0_1_official_1nn"][label]
    return float(o["acc_micro"] - o["baseline_loo_frequency_micro"])


# ---------------------------------------------------------------------------------------------
# fidelity (G1, R3)
# ---------------------------------------------------------------------------------------------
def compute_fidelity(work: Path, manifest: dict, sample_rows, pop: PopulationIndex) -> dict:
    enc = read_jsonl(work / "encode_manifest.jsonl")
    E = load_embeddings(work, manifest)
    a_rows = [r for r in enc if r.get("arm") == "A"]
    sanity = {"finite_and_shape": bool(a_rows) and all(r.get("finite") and r.get("shape") == [128] for r in a_rows),
              "store_untouched": bool(a_rows) and all(r.get("store_untouched") for r in a_rows)}
    rep = [r for r in a_rows if "repeat_A_bitwise_equal" in r]
    if rep:
        sanity["repeat_A_deterministic"] = all(r["repeat_A_bitwise_equal"] for r in rep)
    pool = [r for r in a_rows if "pooling_max_abs_diff_independent_route" in r]
    if pool:
        sanity["pooling_independent_route_agrees"] = all(r["pooling_max_abs_diff_independent_route"] < 1e-5 for r in pool)
    anchors, refs, norms, maxcos = {}, {}, [], []
    for r in sample_rows:
        key = (slug(r["repo_id"]), "A")
        if key not in E:
            continue
        v = E[key][0]
        _, mc = pop.nearest(v)
        entry = {"model_type": r["model_type"], "max_cos": mc}
        (anchors if r["split"] == "anchor" else refs)[r["repo_id"]] = entry
        norms.append(float(np.linalg.norm(v))); maxcos.append(mc)
    rng = np.random.default_rng(0)
    bg_rows = rng.choice(len(pop.Pn), min(2000, len(pop.Pn)), replace=False)
    bg_nn = pop.gallery.nearest(pop.Pn[bg_rows], query_rows=bg_rows)
    bg_cos = np.sum(pop.Pn[bg_rows] * pop.Pn[bg_nn], axis=1)
    lo, hi = pop.norm_range
    manifold = {"median_norm_in_range": bool(norms) and lo <= float(np.median(norms)) <= hi,
                "median_max_cos_ok": bool(maxcos) and float(np.median(maxcos)) >= float(np.quantile(bg_cos, 0.01)),
                "population_1nn_cos_p01": float(np.quantile(bg_cos, 0.01)),
                "population_norm_range_p005_p995": [float(lo), float(hi)]}
    out = fidelity_status(sanity, anchors, refs, manifold)
    out.update(sanity=sanity, manifold=manifold, n_anchors=len(anchors), n_references=len(refs),
               note="Anchors' population matches are used only for this gate; not reported as identities (Issue #11 boundary).")
    return out


def cmd_fidelity(args) -> int:
    manifest = mf.load(args.manifest)
    work = Path(args.work)
    pop = PopulationIndex(args.population)
    out = compute_fidelity(work, manifest, read_sample(args.sample), pop)
    (work / "fidelity.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"status": out["status"]}))
    return 0


# ---------------------------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------------------------
def cmd_analyze(args) -> int:
    import torch

    manifest = mf.load(args.manifest)
    work = Path(args.work)
    pop = PopulationIndex(args.population)
    E = load_embeddings(work, manifest)
    sample = read_sample(args.sample, args.splits)
    queries = [r for r in sample if (slug(r["repo_id"]), "A") in E]
    if not queries:
        print("no encoded queries", file=sys.stderr); return 1
    fid_path = work / "fidelity.json"
    fidelity = json.loads(fid_path.read_text())["status"] if fid_path.exists() else "UNASSESSED"
    res = {"config_hash": manifest["config_hash"], "splits": args.splits, "n_queries": len(queries),
           "dup_exclusion_eps": args.dup_eps, "fidelity_status": fidelity, "alpha": args.alpha,
           "estimand": "type-balanced retention within the selected model types' eligible sampling frames"}
    arms = sorted({a for (_, a) in E} - {"A"})
    excl = {}
    for r in queries:
        a = E[(slug(r["repo_id"]), "A")][0]
        sims = pop.Pn @ (a / np.linalg.norm(a))
        excl[r["repo_id"]] = np.flatnonzero(1 - sims <= args.dup_eps) if args.dup_eps > 0 else np.array([], int)
    res["queries_with_excluded_gallery_rows"] = int(sum(len(v) > 0 for v in excl.values()))

    nn_cache = {}

    def nn_of(rid, arm, i, vec):
        key = (rid, arm, i)
        if key not in nn_cache:
            nn_cache[key] = pop.nearest(vec, excl[rid])
        return nn_cache[key]

    label_cols = {"model_type": "model_type", "domain": "domain_label", "task_group": "task_group_label"}
    retrieval = {}
    for lname, col in label_cols.items():
        lab_pop = pop.labels[lname]
        freq = dict(zip(*np.unique(lab_pop, return_counts=True)))
        qs = [r for r in queries if r.get(col) and r[col] != "unknown"]
        if not qs:
            continue
        delta_ref = b0_reference_delta(args.b0_results, manifest["backbone"], lname)
        entry = {"n": len(qs), "delta_ref_from_B0": delta_ref, "primary": lname == "model_type", "arms": {}}

        def hits_for(arm):
            out = []
            for r in qs:
                vecs = E.get((slug(r["repo_id"]), arm), [])
                if not vecs:
                    out.append(np.nan); continue
                idxs = [nn_of(r["repo_id"], arm, i, v)[0] for i, v in enumerate(vecs)]
                out.append(float(np.mean([j >= 0 and lab_pop[j] == r[col] for j in idxs])))
            return np.array(out, float)

        hA = hits_for("A")
        conc = {}
        for arm in ["A"] + arms:
            preds = [lab_pop[j] for r in qs for i, v in enumerate(E.get((slug(r["repo_id"]), arm), []))
                     if (j := nn_of(r["repo_id"], arm, i, v)[0]) >= 0]
            if preds:
                vals, cnt = np.unique(np.array(preds, dtype=object), return_counts=True)
                o = np.argsort(-cnt)
                conc[arm] = {"top_labels": [[str(vals[i]), int(cnt[i])] for i in o[:3]],
                             "top1_share": float(cnt[o[0]] / cnt.sum()), "n_distinct": int(len(vals))}
        entry["nn_label_concentration"] = conc
        for arm in arms:
            hX = hits_for(arm)
            a_norm, x_norm, a_mc, x_mc = [], [], [], []
            for r in qs:
                va = E[(slug(r["repo_id"]), "A")][0]
                a_norm.append(np.linalg.norm(va)); a_mc.append(nn_of(r["repo_id"], "A", 0, va)[1])
                for i, v in enumerate(E.get((slug(r["repo_id"]), arm), [])):
                    x_norm.append(np.linalg.norm(v)); x_mc.append(nn_of(r["repo_id"], arm, i, v)[1])
            ood = ood_indicators(a_norm, x_norm, a_mc, x_mc, pop.norm_range,
                                 conc.get("A", {}).get("top1_share"), conc.get(arm, {}).get("top1_share")) if x_norm else {"flags": []}
            recs = [{"type": r["model_type"], "chance": freq.get(r[col], 0) / len(lab_pop), "hit_A": a, "hit_X": x}
                    for r, a, x in zip(qs, hA, hX)]
            att = attribution_analysis(recs, arm, delta_ref, alpha=args.alpha, B=args.bootstrap, seed=args.seed,
                                       ood_flags=ood["flags"], fidelity=fidelity)
            ok = np.isfinite(hA) & np.isfinite(hX)
            att["mcnemar_seed_majority"] = mcnemar_exact(hA[ok] >= 0.5, hX[ok] >= 0.5)
            att["ood_indicators"] = ood
            entry["arms"][arm] = att
        retrieval[lname] = entry
    res["retrieval_vs_population"] = retrieval

    # sensitivity distances relative to natural within-type variability (H3)
    sens = {}
    for arm in arms:
        d = [1 - cosine(E[(slug(r["repo_id"]), "A")][0], v) for r in queries for v in E.get((slug(r["repo_id"]), arm), [])]
        if d:
            sens[arm] = {"median_cos_dist_to_A": float(np.median(d)), "n": len(d)}
    a_vecs = {r["model_type"]: [] for r in queries}
    for r in queries:
        a_vecs[r["model_type"]].append(E[(slug(r["repo_id"]), "A")][0])
    within = [1 - cosine(x, y) for vs in a_vecs.values() for i, x in enumerate(vs) for y in vs[i + 1:]]
    res["sensitivity"] = {"by_arm": sens, "natural_within_type_median_cos_dist_A": float(np.median(within)) if within else None}

    # matched-gallery comparison with metadata-only baselines (H1, sample-internal)
    structs = {}
    for r in queries:
        sp = work / "struct" / f"{slug(r['repo_id'])}.pt"
        if sp.exists():
            structs[r["repo_id"]] = torch.load(sp, weights_only=False)
    ids = [r["repo_id"] for r in queries if r["repo_id"] in structs]
    internal = {}
    if len(ids) >= 3:
        theta_A = np.stack([E[(slug(i), "A")][0] for i in ids])
        lape_mean = []
        for i in ids:
            st = structs[i]
            w = np.array([st["token_counts"][k] for k in st["keys"]], float)
            V = np.stack([st["lape"][k].float().numpy()[:512] for k in st["keys"]])
            V = V / np.linalg.norm(V, axis=1, keepdims=True)
            lape_mean.append((w[:, None] * V).sum(0) / w.sum())
        lape_mean = np.stack(lape_mean)
        shapes_ms = [[tuple(structs[i]["shapes"][k]) for k in structs[i]["keys"]] for i in ids]
        sym = [set((k, tuple(structs[i]["shapes"][k])) for k in structs[i]["keys"]) for i in ids]
        n = len(ids)
        sims = {"theta_A": cosine_matrix(theta_A, theta_A), "D_lape_token_mean": cosine_matrix(lape_mean, lape_mean),
                "D_shape_multiset": np.array([[multiset_jaccard(shapes_ms[a], shapes_ms[b]) for b in range(n)] for a in range(n)]),
                "D_names_and_shapes": np.array([[jaccard(sym[a], sym[b]) for b in range(n)] for a in range(n)])}
        row = {r["repo_id"]: r for r in queries}
        for lname, col in label_cols.items():
            lab = np.array([row[i].get(col) or "unknown" for i in ids], dtype=object)
            known = lab != "unknown"
            if known.sum() < 3:
                continue
            out = {}
            for name, S in sims.items():
                S = S.astype(float).copy()
                np.fill_diagonal(S, -np.inf)
                S[:, ~known] = -np.inf
                h, tie_rates = [], []
                for q in np.flatnonzero(known):
                    best = np.flatnonzero(S[q] == S[q].max())
                    h.append(np.mean(lab[best] == lab[q]))       # expected hit under uniform tie-breaking
                    tie_rates.append(len(best) > 1)
                out[name] = {"acc_expected_uniform_ties": float(np.mean(h)), "fraction_queries_with_ties": float(np.mean(tie_rates))}
            cnt = dict(zip(*np.unique(lab[known], return_counts=True)))
            out["chance_loo"] = float(np.mean([(cnt[l] - 1) / (known.sum() - 1) for l in lab[known]]))
            out["n"] = int(known.sum())
            internal[lname] = out
        sig = np.array([structs[i]["signature"] for i in ids])
        internal["identical_signature_groups"] = {s: [ids[j] for j in np.flatnonzero(sig == s)]
                                                  for s in np.unique(sig) if (sig == s).sum() >= 3}
    res["sample_internal_matched_gallery"] = internal
    res["scope_statement"] = ("Inference is limited to the selected model types' eligible sampling frames (post-snapshot, "
                              "<= max_params, LAPE-covered). It does not extend to other model types, to the training "
                              "population, or to Theta-1B/3B. Type-cluster intervals are descriptive.")
    (work / "b1_results.json").write_text(json.dumps(res, indent=1, default=str))
    summary = {lname: {arm: {"outcome": a["outcome"], "rho": a.get("rho"), "ci_rho": a.get("ci", {}).get("rho")}
                       for arm, a in e["arms"].items()} for lname, e in retrieval.items()}
    print(json.dumps(summary, indent=1, default=str))
    return 0


# ---------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", required=True)
    common.add_argument("--work", default="b1_work")
    common.add_argument("--sample", default="sample.csv")

    s = sub.add_parser("select", parents=[common])
    s.add_argument("--model-types", nargs="+", required=True)
    s.add_argument("--per-type", type=int, default=8)
    s.add_argument("--pilot-per-type", type=int, default=2)
    s.add_argument("--max-params", type=int, default=100_000_000)
    s.add_argument("--after", default=SNAPSHOT_DATE)
    s.add_argument("--scan", type=int, default=300)
    s.add_argument("--seed", type=int, default=20261210)
    s.add_argument("--out", default="sample.csv")

    s = sub.add_parser("structure", parents=[common])
    s.add_argument("--splits", nargs="+", required=True)
    s.add_argument("--overwrite", action="store_true")

    s = sub.add_parser("encode", parents=[common])
    s.add_argument("--splits", nargs="+", required=True)
    s.add_argument("--arms", nargs="+", default=["A", "B", "C", "E1"], choices=["A", "B", "C", "E1", "E2"])
    s.add_argument("--max-seeds", type=int, default=2)
    s.add_argument("--batch-size", type=int, default=1)
    s.add_argument("--repeat-a", action="store_true", help="encode arm A twice and record determinism")
    s.add_argument("--verify-pooling", action="store_true", help="independent pooling route for arm A")
    s.add_argument("--compare-device", choices=["mps"], default=None)
    s.add_argument("--overwrite", action="store_true")

    s = sub.add_parser("micro-report", parents=[common])

    s = sub.add_parser("fidelity", parents=[common])
    s.add_argument("--population", required=True)

    s = sub.add_parser("analyze", parents=[common])
    s.add_argument("--population", required=True)
    s.add_argument("--b0-results", default=None, help="b0_results.json: source of the baseline-adequacy reference")
    s.add_argument("--splits", nargs="+", required=True)
    s.add_argument("--dup-eps", type=float, default=0.0)
    s.add_argument("--bootstrap", type=int, default=2000)
    s.add_argument("--alpha", type=float, default=0.025)
    s.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    fn = {"select": cmd_select, "structure": cmd_structure, "encode": cmd_encode, "micro-report": cmd_micro_report,
          "fidelity": cmd_fidelity, "analyze": cmd_analyze}[args.cmd]
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
