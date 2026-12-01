
from contextlib import contextmanager

import numpy as np
import torch

from halluc_eval.adapter import BaseAdapter


class ITISteering:

    def __init__(self, model, artifact_path, k=10, alpha=5.0):

        self.model = model
        self.k = k
        self.alpha = alpha

        config = model.config

        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size // self.num_heads,
        )

        # Load the trained steering artifact.
        with np.load(artifact_path, allow_pickle=False) as data:
            directions = data["directions"]
            scales = data["scales"]
            ranked_heads = data["ranked_heads"]

        expected_shape = (
            config.num_hidden_layers,
            self.num_heads,
            self.head_dim,
        )

        if directions.shape != expected_shape:
            raise ValueError("Model and steering artifact mismatch")

        if not 0 <= k <= len(ranked_heads):
            raise ValueError("Invalid number of heads")

        self.selected_heads = ranked_heads[:k]

        # Construct one intervention tensor per layer.
        self.layer_deltas = {}

        for layer, head in self.selected_heads:

            layer = int(layer)
            head = int(head)

            if layer not in self.layer_deltas:
                self.layer_deltas[layer] = torch.zeros(
                    self.num_heads,
                    self.head_dim,
                    dtype=torch.float32,
                )

            delta = (
                alpha
                * scales[layer, head]
                * directions[layer, head]
            )

            self.layer_deltas[layer][head] = (
                torch.from_numpy(delta)
            )

    def _make_hook(self, layer_idx):

        delta = self.layer_deltas[layer_idx]

        def hook(module, inputs):

            hidden = inputs[0]

            # Shape: (batch, sequence, heads, head_dim)
            heads = hidden.reshape(
                *hidden.shape[:-1],
                self.num_heads,
                self.head_dim,
            ).clone()

            # Match activation device and dtype.
            shift = delta.to(
                device=heads.device,
                dtype=heads.dtype,
            )

            # Intervene at the last token position.
            heads[:, -1, :, :] += shift

            modified = heads.reshape(hidden.shape)

            return (modified, *inputs[1:])

        return hook

    @contextmanager
    def activate(self):

        handles = []

        try:
            if self.alpha != 0:

                for layer_idx in self.layer_deltas:

                    layer = self.model.model.layers[layer_idx]

                    handle = (
                        layer.self_attn.o_proj
                        .register_forward_pre_hook(
                            self._make_hook(layer_idx)
                        )
                    )

                    handles.append(handle)

            yield

        finally:
            for handle in handles:
                handle.remove()


class ITIAdapter(BaseAdapter):

    def __init__(
        self,
        cfg,
        artifact_path,
        k=10,
        alpha=5.0,
    ):

        super().__init__(cfg, name="iti_v1")

        self.artifact_path = artifact_path
        self.k = k
        self.alpha = alpha
        self.steering = None

    def _load(self):

        super()._load()

        if self.steering is None:
            self.steering = ITISteering(
                self.model,
                self.artifact_path,
                k=self.k,
                alpha=self.alpha,
            )

    def generate(self, items, gen_cfg):

        self._load()

        with self.steering.activate():
            return super().generate(items, gen_cfg)

    def loglik(self, item, continuations):

        raise NotImplementedError(
            "ITI likelihood scoring is not implemented yet"
        )

    def describe(self):

        info = super().describe()

        info.update(
            iti_k=self.k,
            iti_alpha=self.alpha,
            iti_artifact=str(self.artifact_path),
            training_pool_hash=None,
            subset_fraction=None,
            training_examples=None,
            training_gpu_hours=None,
        )

        return info
