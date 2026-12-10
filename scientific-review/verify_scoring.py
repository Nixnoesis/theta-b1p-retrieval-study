"""Verify published Theta B1P scores against reader-supplied frozen inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "darwin-runtime-3135/golden-amended"
INPUT = RUN / "experimental.sealed"
SCORE = RUN / "score.sealed"
GALLERY = "theta-candidate-b-validation/inputs/200M.parquet"
SCORE_ATOL = {"float64": 5e-14, "float32": 2e-6}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def l2_rows(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))


def cosine(gallery, row_norms, query):
    # Multiply before dividing. The sealed scorer normalizes first and uses BLAS.
    return np.einsum("ij,j->i", gallery, query) / (row_norms * l2_rows(query))


def rank(scores, labels, correct, ids, extra, eligible):
    rows = np.flatnonzero(eligible)
    order = rows[np.argsort(-scores[rows], kind="stable")]
    same = order[labels[order] == correct]
    other = order[labels[order] != correct]
    require(len(same) and len(other), "missing category or contrast rows")

    def candidate(row):
        return dict(row=int(row), model_idx=int(ids[row]), type=str(labels[row]),
                    score=float(scores[row]), domain=extra["domain"][row],
                    task_group=extra["task_group"][row])

    return dict(hit=bool(labels[order[0]] == correct), nearest=candidate(order[0]),
                top2_gap=float(scores[order[0]] - scores[order[1]]),
                type_margin=float(scores[same[0]] - scores[other[0]]),
                closest_same=candidate(same[0]), closest_other=candidate(other[0]),
                top10=order[:10].tolist(), exact_top_ties=int(np.sum(scores[rows] == scores[order[0]])))


def compare(actual, expected, atol, path):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"{path}: mismatched keys")
        for key in expected:
            compare(actual[key], expected[key], atol, f"{path}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{path}: mismatched lengths")
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            compare(a, e, atol, f"{path}[{index}]")
    elif isinstance(expected, float):
        require(abs(actual - expected) <= atol, f"{path}: {actual} != {expected}")
    else:
        require(actual == expected, f"{path}: {actual!r} != {expected!r}")


def contrast(values, types):
    values, types = np.asarray(values), np.asarray(types)
    strata = sorted(set(types))
    rows = np.arange(len(types))

    def average(mask):
        return float(np.mean([values[mask & (types == name)].mean()
                              for name in strata if np.any(mask & (types == name))]))

    per_type = {}
    for name in strata:
        sub = values[types == name]
        per_type[name] = dict(n=len(sub), sum=int(sub.sum()),
                              within_type_range=[int(sub.min()), int(sub.max())])
    return dict(counts=per_type, type_balanced=average(rows >= 0),
                leave_one_out=[average(rows != i) for i in rows],
                drop_one_stratum={name: average(types != name) for name in strata})


def controls():
    gallery = np.array([[1., 0.], [2., 0.], [0., 3.], [-1., 0.]])
    query = np.array([7., 0.])
    scores = cosine(gallery, l2_rows(gallery), query)
    require(np.array_equal(scores, [1, 1, 0, -1]), "analytic cosine failed")
    labels = np.array(["unknown", "bert", "vit", "bert"])
    ids = np.array([99, 7, 2, 0])
    tags = {k: ["unknown"] * 4 for k in ("domain", "task_group")}
    full = rank(scores, labels, "bert", ids, tags, np.ones(4, dtype=bool))
    known = rank(scores, labels, "bert", ids, tags, labels != "unknown")
    require(full["nearest"]["model_idx"] == 99 and full["exact_top_ties"] == 2
            and not full["hit"] and full["type_margin"] == 0, "exact tie and unknown policy failed")
    require(known["nearest"]["model_idx"] == 7 and known["hit"]
            and known["type_margin"] == 1, "known-only policy failed")
    cases = [
        ("wrong row/ID", {"nearest": 2, "delta": 0.0}, {"nearest": 1, "delta": 0.0}),
        ("wrong margin", {"nearest": 1, "delta": 0.1}, {"nearest": 1, "delta": 0.0}),
    ]
    for name, observed, expected in cases:
        try:
            compare(observed, expected, 5e-14, name)
        except ValueError:
            continue
        raise ValueError(f"failed negative control: {name}")
    return 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, default=ROOT / GALLERY)
    parser.add_argument("--embeddings", type=Path, default=INPUT / "embeddings")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--regenerated", action="store_true",
                        help="Use new NPY hashes from regenerated receipts and compare scientific results.")
    args = parser.parse_args()
    control_count = controls()
    frozen = load(ROOT / "theta-c-tied/authorized_pilot_20261210/FROZEN_CONFIG.json")
    cfg = frozen["config"]
    canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    require(hashlib.sha256(canonical).hexdigest() == frozen["sha256"], "Frozen config differs")
    require(args.gallery.is_file() and digest(args.gallery) == cfg["assets"][GALLERY],
            "Acquire the exact gallery listed in the acquisition manifest")
    for item, stage in (("experimental", INPUT), ("score", SCORE)):
        receipt = load(stage / "receipt.json")
        require(receipt["job"] == item and receipt["configuration_sha256"] == frozen["sha256"]
                and digest(stage / "payload") == receipt["sha256"], f"Invalid {item} seal")
    exp = load(INPUT / "payload")
    require(len(exp["files"]) == 36 and exp["encodes"] == 18 and exp["windows"] == 2400,
            "Incomplete original evidence")
    require(digest(SCORE / "retrieval.json") == load(SCORE / "payload")["outputs"]["retrieval.json"],
            "Archived retrieval changed")

    table = pq.read_table(args.gallery)
    require(len(table) == 50000, "Unexpected gallery length")
    ids = table["model_idx"].to_numpy()
    require(len(np.unique(ids)) == len(ids), "Duplicate gallery ID")
    data = table["latent"].combine_chunks().values.to_numpy().reshape(len(table), 128)
    labels = np.array([v or "unknown" for v in table["model_type"].to_pylist()])
    extras = {k: [v or "unknown" for v in table[k].to_pylist()] for k in ("domain", "task_group")}
    all_rows = np.ones(len(table), dtype=bool)
    known = labels != "unknown"
    galleries = {p: data.astype(p) for p in SCORE_ATOL}
    norms = {p: l2_rows(v) for p, v in galleries.items()}
    require(all(np.all(np.isfinite(x) & (x > 0)) for x in norms.values()), "Invalid gallery norm")
    reported = load(SCORE / "retrieval.json")
    groups = [row["model_type"] for row in cfg["cohort"]]
    paired = {arm: [] for arm in cfg["arm_order"][1:]}
    actual_pairs = 0
    maxima = {p: 0. for p in SCORE_ATOL}
    checked, withheld = [], []
    windows = 0
    for i, row in enumerate(cfg["cohort"]):
        truth = row["model_type"]
        expected = reported["cases"][i]
        require((row["repo_id"], row["revision"], truth) ==
                (expected["repo_id"], expected["revision"], expected["type"]), f"Row mapping: {i}")
        compare(float(np.count_nonzero(labels == truth) / len(table)), expected["type_gallery_rate"], 0,
                f"Gallery class prevalence {truth}")
        vectors = {}
        for arm in cfg["arm_order"]:
            name = f"{i:02d}_{arm}.npy"
            vector_file = args.embeddings / name
            receipt_file = vector_file.with_suffix(".json")
            if not vector_file.is_file():
                # Only these six vectors were withheld during release review.
                require(i in (2, 4) and not args.require_complete and not args.regenerated,
                        f"Missing vector: {name}")
                withheld.append(name)
                continue
            meta = load(receipt_file)
            actual_sha = digest(vector_file)
            require((meta["idx"], meta["arm"], meta["repo_id"], meta["configuration_sha256"], meta["windows"]) ==
                    (i, arm, row["repo_id"], frozen["sha256"], row["expected_windows_per_arm"])
                    and actual_sha == meta["output_sha256"], f"Input receipt mismatch: {name}")
            if not args.regenerated:
                require(actual_sha == exp["files"][name]
                        and digest(receipt_file) == exp["files"][receipt_file.name], f"Archive drift: {name}")
            query = np.load(vector_file, allow_pickle=False)
            require(query.dtype == np.float32 and query.shape == (128,) and
                    np.isfinite(query).all() and np.any(query), f"Invalid embedding: {name}")
            vectors[arm] = query.astype("float64")
            expected_scores = expected["arms"][arm]["scores"]
            for precision, atol in SCORE_ATOL.items():
                s = cosine(galleries[precision], norms[precision], query.astype(precision))
                variants = [(precision, all_rows)]
                if precision == "float64":
                    variants.append(("known_only_fp64", known))
                for variant, mask in variants:
                    observed = rank(s, labels, truth, ids, extras, mask)
                    saved = expected_scores[variant]
                    compare(observed, saved, 2 * atol, f"{name}/{variant}")
                    maxima[precision] = max(maxima[precision], abs(observed["type_margin"] - saved["type_margin"]))
            checked.append(name)
            windows += meta["windows"]
        for arm in paired:
            hit_a = expected["arms"]["A"]["scores"]["float64"]["hit"]
            hit_x = expected["arms"][arm]["scores"]["float64"]["hit"]
            paired[arm].append(int(hit_x) - int(hit_a))
            if "A" in vectors and arm in vectors:
                a = vectors["A"] / l2_rows(vectors["A"])
                x = vectors[arm] / l2_rows(vectors[arm])
                rec = dict(hit_A=hit_a, hit_X=hit_x, paired_hit_delta=paired[arm][-1],
                           cosine_distance=float(1 - np.dot(a, x)),
                           between_arm_score_delta_bound=float(l2_rows(x - a)))
                compare(rec, expected["contrasts"][arm], 5e-14, f"{i}/{arm}/contrast")
                actual_pairs += 1
    require(len(checked) + len(withheld) == 18, "Incomplete disposition")
    for arm, values in paired.items():
        compare(contrast(values, groups), reported["contrasts"][arm], 5e-14, f"aggregate/{arm}")
    print(json.dumps(dict(controls=control_count, verified_vectors=len(checked), verified_windows=windows,
                          verified_ranking_profiles=len(checked)*3, verified_pair_distances=actual_pairs,
                          archive_aggregate_source="validated rankings where vectors available, archived hits otherwise",
                          archived_hit_totals={arm:sum(r["arms"][arm]["scores"]["float64"]["hit"]
                                                      for r in reported["cases"]) for arm in cfg["arm_order"]},
                          withheld_vectors=withheld, max_recomputed_margin_difference=maxima), indent=2))


if __name__ == "__main__":
    main()
