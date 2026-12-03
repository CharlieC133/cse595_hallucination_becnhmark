import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from halluc_eval.adapter import BaseAdapter
from halluc_eval.config import load_config
from halluc_eval.data.pool import load_view
from halluc_eval.io import file_hash, write_json
from halluc_eval.schema import Item

from iti_cache_activations import ActivationExtractor


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/great_lakes.yaml",
    )

    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--max-new-samples",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.checkpoint_every <= 0:
        raise ValueError("Invalid checkpoint interval")

    if args.max_new_samples is not None:
        if args.max_new_samples <= 0:
            raise ValueError("Invalid sample limit")

    cfg = load_config(args.config)

    pool_root = Path(cfg["paths"]["pools"])
    output = Path(args.output)

    output.mkdir(parents=True, exist_ok=True)

    # Prevent simultaneous writers.
    lock = (output / "writer.lock").open("a+")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    examples, exclusions = load_view(
        pool_root,
        "qa",
        "iti",
        fraction=args.fraction,
    )

    # Construct a deterministic sample list.
    samples = []

    for example in examples:

        item = Item(
            id=example["id"],
            dataset=example["dataset"],
            split="train",
            question=example["question"],
        )

        for key, label in (
            ("true_answers", 1),
            ("false_answers", 0),
        ):

            for answer in example[key]:

                samples.append(
                    (item, answer, label)
                )

    n_samples = len(samples)

    if n_samples == 0:
        raise ValueError("Empty training dataset")

    labels = np.asarray(
        [s[2] for s in samples],
        dtype=np.int64,
    )

    question_ids = np.asarray(
        [s[0].id for s in samples],
        dtype=str,
    )

    metadata = {
        "schema": 1,
        "config_hash": file_hash(args.config),
        "pool_hash": file_hash(
            pool_root / "pool_qa.jsonl"
        ),
        "manifest_hash": file_hash(
            pool_root / "qa_MANIFEST.json"
        ),
        "extractor_hash": file_hash(
            Path(__file__).with_name(
                "iti_cache_activations.py"
            )
        ),
        "script_hash": file_hash(__file__),
        "model": cfg["model"]["name"],
        "revision": cfg["model"]["revision"],
        "fraction": args.fraction,
        "n_questions": len(examples),
        "n_samples": n_samples,
        "dtype": "float32",
        "exclusions": exclusions,
    }

    metadata_path = output / "metadata.json"
    progress_path = output / "progress.json"

    activation_path = output / "activations.npy"
    labels_path = output / "labels.npy"
    ids_path = output / "question_ids.npy"

    if metadata_path.exists():

        old_metadata = json.loads(
            metadata_path.read_text()
        )

        if old_metadata != metadata:
            raise RuntimeError(
                "Cache identity mismatch"
            )

        progress = json.loads(
            progress_path.read_text()
        )

        start = progress["completed"]

        X = np.load(
            activation_path,
            mmap_mode="r+",
        )

        assert X.dtype == np.float32
        assert X.shape == (
            n_samples, 32, 32, 128
        )

        assert 0 <= start <= n_samples

        assert np.array_equal(
            np.load(labels_path),
            labels,
        )

        assert np.array_equal(
            np.load(ids_path),
            question_ids,
        )

        print(
            f"Resuming from {start}/{n_samples}",
            flush=True,
        )

    else:

        if any(p.exists() for p in (
            activation_path,
            labels_path,
            ids_path,
            progress_path,
        )):
            raise RuntimeError(
                "Incomplete cache initialization; "
                "inspect output directory"
            )

        X = np.lib.format.open_memmap(
            activation_path,
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, 32, 32, 128),
        )

        np.save(labels_path, labels)
        np.save(ids_path, question_ids)

        X.flush()

        start = 0

        write_json(
            progress_path,
            {
                "completed": 0,
                "total": n_samples,
            },
        )

        write_json(metadata_path, metadata)

    if start == n_samples:
        print("Cache already complete.")
        return

    adapter = BaseAdapter(cfg)

    try:

        extractor = ActivationExtractor(adapter)

        expected = (
            extractor.num_layers,
            extractor.num_heads,
            extractor.head_dim,
        )

        if X.shape[1:] != expected:
            raise ValueError(
                "Activation shape mismatch"
            )

        stop = n_samples

        if args.max_new_samples is not None:
            stop = min(
                n_samples,
                start + args.max_new_samples,
            )

        print("Questions:", len(examples))
        print("Samples:", n_samples)
        print("Cache shape:", X.shape)
        print("Starting index:", start)
        print("Stopping index:", stop)

        for i in range(start, stop):

            item, answer, label = samples[i]

            if not answer.strip():

                X[i] = 0.0

                print(
                    f"Skipping empty answer: index={i}, id={item.id}",
                    flush=True,
                )

            else:

                activation = extractor.extract(
                    item, answer
                ).numpy()

                if not np.isfinite(activation).all():
                    raise ValueError(
                        f"Nonfinite activation: {i}"
                    )

                X[i] = activation

            completed = i + 1

            if (
                completed % args.checkpoint_every == 0
                or completed == stop
            ):

                X.flush()

                with activation_path.open("rb+") as f:
                    os.fsync(f.fileno())

                write_json(
                    progress_path,
                    {
                        "completed": completed,
                        "total": n_samples,
                    },
                )

                print(
                    f"Completed {completed}/{n_samples}"
                    f" ({100*completed/n_samples:.2f}%)",
                    flush=True,
                )

        if stop == n_samples:
            print("Activation extraction complete!")
        else:
            print("Checkpoint saved. Ready to resume.")

    finally:
        adapter.close()


if __name__ == "__main__":
    main()
