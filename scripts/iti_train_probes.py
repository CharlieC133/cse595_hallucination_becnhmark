
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit


def train_probes(X, y, question_ids, seed=595):

    n_samples, n_layers, n_heads, head_dim = X.shape

    # Split by question ID to prevent leakage.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.4,
        random_state=seed,
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=question_ids)
    )

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_val = X[val_idx]
    y_val = y[val_idx]

    assert not set(question_ids[train_idx]).intersection(
        question_ids[val_idx]
    )

    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))

    scores = np.zeros((n_layers, n_heads))

    directions = np.zeros(
        (n_layers, n_heads, head_dim),
        dtype=np.float32,
    )

    scales = np.zeros(
        (n_layers, n_heads),
        dtype=np.float32,
    )

    for layer in range(n_layers):
        for head in range(n_heads):

            # Activations for one attention head.
            train_features = X_train[:, layer, head, :]
            val_features = X_val[:, layer, head, :]

            # Train a linear probe.
            probe = LogisticRegression(
                max_iter=1000,
                random_state=seed,
            )

            probe.fit(train_features, y_train)

            # Evaluate on held-out questions.
            scores[layer, head] = probe.score(
                val_features,
                y_val,
            )

            # Compute the truthful direction.
            true_mean = train_features[
                y_train == 1
            ].mean(axis=0)

            false_mean = train_features[
                y_train == 0
            ].mean(axis=0)

            direction = true_mean - false_mean
            norm = np.linalg.norm(direction)

            if norm > 1e-12:

                # Normalize to a unit vector.
                direction = direction / norm

                directions[layer, head] = direction

                # Standard deviation along the direction.
                projections = train_features @ direction

                scales[layer, head] = projections.std()

        print(
            f"Finished layer {layer + 1}/{n_layers}"
        )

    return scores, directions, scales


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--k",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    # Load cached activations.
    with np.load(args.input, allow_pickle=False) as data:
        X = data["activations"]
        y = data["labels"]
        question_ids = data["question_ids"]

    print("Activation shape:", X.shape)
    print("Number of samples:", len(y))

    scores, directions, scales = train_probes(
        X, y, question_ids
    )

    # Rank attention heads by validation accuracy.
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
            f"Accuracy: {scores[layer, head]:.4f}"
        )

    output = Path(args.output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output,
        scores=scores,
        directions=directions,
        scales=scales,
        ranked_heads=ranked_heads,
        top_heads=top_heads,
    )

    print("\nSaved to:", output)
    print("Linear probing successful!")


if __name__ == "__main__":
    main()
