import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from halluc_eval.data.pool import load_view
from halluc_eval.io import file_hash


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--cache", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--fraction",
        type=float,
        required=True,
        choices=[0.1, 0.25, 0.5, 1.0],
    )

    parser.add_argument("--seed", type=int, default=595)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()

    start_time = time.time()

    root = Path(args.cache)
    pool = Path(args.pool)
    output = Path(args.output)

    metadata = json.loads(
        (root / "metadata.json").read_text()
    )

    progress = json.loads(
        (root / "progress.json").read_text()
    )

    migration = json.loads(
        (root / "migration_v1_to_v2.json").read_text()
    )

    X = np.load(
        root / "activations.npy",
        mmap_mode="r",
    )

    y = np.load(root / "labels.npy")
    ids = np.load(root / "question_ids.npy")
    valid = np.load(root / "valid_mask.npy")

    assert metadata["fraction"] == 1.0
    assert progress["completed"] == progress["total"]
    assert progress["total"] == len(X)

    assert len(X) == len(y) == len(ids) == len(valid)

    assert metadata["pool_hash"] == file_hash(
        pool / "pool_qa.jsonl"
    )

    assert metadata["manifest_hash"] == file_hash(
        pool / "qa_MANIFEST.json"
    )

    assert migration["valid_mask_hash"] == file_hash(
        root / "valid_mask.npy"
    )

    # Select the official training fraction.
    rows, _ = load_view(
        pool,
        "qa",
        "iti",
        fraction=args.fraction,
    )

    subset_ids = {r["id"] for r in rows}

    selected = valid & np.isin(
        ids, list(subset_ids)
    )

    # Require both labels for every question.
    question_labels = {}

    for qid, label in zip(
        ids[selected], y[selected]
    ):
        question_labels.setdefault(
            qid, set()
        ).add(int(label))

    eligible_ids = {
        qid
        for qid, labels in question_labels.items()
        if labels == {0, 1}
    }

    selected &= np.isin(
        ids, list(eligible_ids)
    )

    sample_idx = np.flatnonzero(selected)

    subset_y = y[sample_idx]
    subset_qids = ids[sample_idx]

    # Internal validation for ranking heads.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.4,
        random_state=args.seed,
    )

    train_local, val_local = next(
        splitter.split(
            np.zeros(len(sample_idx)),
            subset_y,
            groups=subset_qids,
        )
    )

    train_idx = sample_idx[train_local]
    val_idx = sample_idx[val_local]

    y_train = y[train_idx]
    y_val = y[val_idx]

    train_ids = set(ids[train_idx])
    val_ids = set(ids[val_idx])

    assert not train_ids.intersection(val_ids)
    assert set(y_train) == {0, 1}
    assert set(y_val) == {0, 1}

    _, n_layers, n_heads, head_dim = X.shape

    assert 1 <= args.k <= n_layers * n_heads

    print("Training fraction:", args.fraction)
    print("Questions:", len(eligible_ids))
    print("Samples:", len(sample_idx))
    print("True answers:", int((subset_y == 1).sum()))
    print("False answers:", int((subset_y == 0).sum()))
    print("Probe training samples:", len(train_idx))
    print("Probe validation samples:", len(val_idx))
    print("Probe training questions:", len(train_ids))
    print("Probe validation questions:", len(val_ids))
    print("Question leakage check: PASSED", flush=True)

    scores = np.zeros(
        (n_layers, n_heads),
        dtype=np.float64,
    )

    directions = np.zeros(
        (n_layers, n_heads, head_dim),
        dtype=np.float32,
    )

    scales = np.zeros(
        (n_layers, n_heads),
        dtype=np.float32,
    )

    # Layer-level checkpoint.
    output.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = output.with_suffix(".checkpoint.npz")
    checkpoint_tmp = output.with_suffix(".checkpoint.tmp.npz")

    identity = json.dumps({
        "fraction": args.fraction,
        "seed": args.seed,
        "k": args.k,
        "threads": args.threads,
        "pool_hash": metadata["pool_hash"],
        "cache_metadata_hash": file_hash(root / "metadata.json"),
        "valid_mask_hash": file_hash(root / "valid_mask.npy"),
        "script_hash": file_hash(__file__),
    }, sort_keys=True)

    start_layer = 0

    if checkpoint.exists():

        with np.load(checkpoint, allow_pickle=False) as ckpt:

            assert ckpt["identity"].item() == identity
            assert np.array_equal(ckpt["train_idx"], train_idx)
            assert np.array_equal(ckpt["val_idx"], val_idx)

            scores[:] = ckpt["scores"]
            directions[:] = ckpt["directions"]
            scales[:] = ckpt["scales"]

            start_layer = int(ckpt["completed_layers"].item())

        assert 0 <= start_layer <= n_layers

        print(
            f"Resuming from layer {start_layer}/{n_layers}",
            flush=True,
        )

    with threadpool_limits(limits=args.threads):

        for layer in range(start_layer, n_layers):

            layer_start = time.time()

            # Read one layer at a time.
            X_train = np.asarray(
                X[train_idx, layer, :, :],
                dtype=np.float32,
            )

            X_val = np.asarray(
                X[val_idx, layer, :, :],
                dtype=np.float32,
            )

            for head in range(n_heads):

                train_features = np.ascontiguousarray(
                    X_train[:, head, :]
                )

                val_features = np.ascontiguousarray(
                    X_val[:, head, :]
                )

                probe = LogisticRegression(
                    max_iter=1000,
                    random_state=args.seed,
                )

                probe.fit(
                    train_features,
                    y_train,
                )

                scores[layer, head] = probe.score(
                    val_features,
                    y_val,
                )

                true_mean = train_features[
                    y_train == 1
                ].mean(axis=0)

                false_mean = train_features[
                    y_train == 0
                ].mean(axis=0)

                direction = true_mean - false_mean

                norm = np.linalg.norm(direction)

                if norm > 1e-12:

                    direction = direction / norm

                    directions[layer, head] = direction

                    projections = train_features @ direction

                    scales[layer, head] = projections.std()

            del X_train, X_val

            # Save all completed layers atomically.
            np.savez_compressed(
                checkpoint_tmp,
                scores=scores,
                directions=directions,
                scales=scales,
                completed_layers=np.int64(layer + 1),
                identity=identity,
                train_idx=train_idx,
                val_idx=val_idx,
            )

            os.replace(checkpoint_tmp, checkpoint)

            print(
                f"Checkpoint saved: {layer + 1}/{n_layers}",
                flush=True,
            )

            print(
                f"Completed layer {layer + 1}/{n_layers} "
                f"({time.time() - layer_start:.1f}s), "
                f"mean accuracy={scores[layer].mean():.4f}",
                flush=True,
            )

    assert np.isfinite(scores).all()
    assert np.isfinite(directions).all()
    assert np.isfinite(scales).all()

    ranked_indices = np.argsort(
        -scores.ravel(),
        kind="stable",
    )

    ranked_heads = np.column_stack(
        np.unravel_index(
            ranked_indices,
            scores.shape,
        )
    )

    top_heads = ranked_heads[:args.k]

    print("\nTop attention heads:")

    for layer, head in top_heads:

        print(
            f"Layer {layer:02d}, "
            f"Head {head:02d}, "
            f"Accuracy={scores[layer, head]:.4f}"
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserve the original ITI artifact format.
    temporary = output.with_name(
        output.name + ".tmp.npz"
    )

    np.savez_compressed(
        temporary,
        scores=scores,
        directions=directions,
        scales=scales,
        ranked_heads=ranked_heads,
        top_heads=top_heads,
        fraction=np.float64(args.fraction),
        seed=np.int64(args.seed),
        pool_hash=metadata["pool_hash"],
        cache_metadata_hash=file_hash(
            root / "metadata.json"
        ),
        probe_script_hash=file_hash(__file__),
        train_question_ids=np.asarray(
            sorted(train_ids), dtype=str
        ),
        val_question_ids=np.asarray(
            sorted(val_ids), dtype=str
        ),
        n_train=np.int64(len(train_idx)),
        n_val=np.int64(len(val_idx)),
    )

    os.replace(temporary, output)

    print("\nMean probe accuracy:", scores.mean())
    print("Best probe accuracy:", scores.max())
    print("Saved to:", output)
    print(
        "Elapsed seconds:",
        round(time.time() - start_time, 2)
    )
    print("Linear probe training complete!", flush=True)


if __name__ == "__main__":
    main()
