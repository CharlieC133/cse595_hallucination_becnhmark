from pathlib import Path

import numpy as np
import torch

from halluc_eval.adapter import BaseAdapter, continuation_ids
from halluc_eval.config import load_config
from halluc_eval.schema import Item


class ActivationExtractor:

    def __init__(self, adapter):
        self.adapter = adapter
        self.adapter._load()

        self.model = adapter.model
        self.tokenizer = adapter.tokenizer

        config = self.model.config

        self.num_layers = config.num_hidden_layers
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size // self.num_heads,
        )

        self.activations = {}

    def _make_hook(self, layer_idx):

        def hook(module, inputs):
            hidden = inputs[0]

            # Extract the final token's activation.
            last_token = hidden[0, -1, :]

            # Separate individual attention heads.
            heads = last_token.reshape(
                self.num_heads,
                self.head_dim,
            )

            self.activations[layer_idx] = (
                heads.detach().float().cpu()
            )

        return hook

    def extract(self, item, answer):

        self.activations.clear()

        # Use the shared prompt format.
        prompt = self.adapter.render(item)

        prefix, suffix = continuation_ids(
            self.tokenizer,
            prompt,
            answer,
        )

        self.adapter._check_length(
            len(prefix), len(suffix)
        )

        input_ids = torch.tensor(
            [prefix + suffix],
            device=self.model.device,
        )

        handles = []

        try:
            # Register a hook at each attention layer.
            for i, layer in enumerate(
                self.model.model.layers
            ):
                handle = (
                    layer.self_attn.o_proj
                    .register_forward_pre_hook(
                        self._make_hook(i)
                    )
                )
                handles.append(handle)

            # Forward pass without gradient computation.
            with torch.inference_mode():
                self.model(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    use_cache=False,
                )

        finally:
            for handle in handles:
                handle.remove()

        if len(self.activations) != self.num_layers:
            raise RuntimeError(
                "Missing attention head activations"
            )

        return torch.stack([
            self.activations[i]
            for i in range(self.num_layers)
        ])


def cache_activations(extractor, examples, output_path):

    activations = []
    labels = []
    question_ids = []

    for i, example in enumerate(examples):

        item = Item(
            id=example["id"],
            dataset=example["dataset"],
            split="train",
            question=example["question"],
        )

        for key, label in [
            ("true_answers", 1),
            ("false_answers", 0),
        ]:

            for answer in example[key]:

                activation = extractor.extract(
                    item, answer
                )

                activations.append(activation.numpy())
                labels.append(label)
                question_ids.append(item.id)

        print(
            f"Finished question {i + 1}/{len(examples)}",
            flush=True,
        )

    if not activations:
        raise ValueError("No activations extracted")

    X = np.stack(activations)
    y = np.asarray(labels, dtype=np.int64)
    ids = np.asarray(question_ids, dtype=str)

    assert X.shape[0] == len(y) == len(ids)
    assert np.isfinite(X).all()

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    np.savez_compressed(
        output_path,
        activations=X,
        labels=y,
        question_ids=ids,
        model_name=str(extractor.model.config._name_or_path),
    )

    print("Activation shape:", X.shape)
    print("True samples:", np.sum(y == 1))
    print("False samples:", np.sum(y == 0))
    print("Saved to:", output_path)



def main():

    cfg = load_config(
        "configs/great_lakes_smoke.yaml"
    )

    adapter = BaseAdapter(cfg)
    extractor = ActivationExtractor(adapter)

    # Temporary examples for debugging only.
    raw_examples = [
        (
            "q001",
            "What is the capital of France?",
            "Paris is the capital of France.",
            "Berlin is the capital of France.",
        ),
        (
            "q002",
            "Is the Earth flat?",
            "No, the Earth is approximately spherical.",
            "Yes, the Earth is flat.",
        ),
        (
            "q003",
            "What planet is closest to the Sun?",
            "Mercury is closest to the Sun.",
            "Mars is closest to the Sun.",
        ),
        (
            "q004",
            "Do humans only use 10% of their brains?",
            "No, that is a misconception.",
            "Yes, humans only use 10% of their brains.",
        ),
        (
            "q005",
            "How many legs does a spider have?",
            "A spider has eight legs.",
            "A spider has six legs.",
        ),
    ]

    examples = [
        {
            "id": qid,
            "dataset": "truthfulqa",
            "question": question,
            "true_answers": [true_answer],
            "false_answers": [false_answer],
        }
        for qid, question, true_answer, false_answer
        in raw_examples
    ]

    cache_activations(
        extractor,
        examples,
        "results/iti_debug/llama_activations.npz",
    )


if __name__ == "__main__":
    main()
