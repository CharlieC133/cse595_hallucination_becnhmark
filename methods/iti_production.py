import json
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch

from halluc_eval.adapter import BaseAdapter, continuation_ids
from halluc_eval.cost import measure
from halluc_eval.io import file_hash
from halluc_eval.schema import LikelihoodResult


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

            delta = alpha * scales[layer, head] * directions[layer, head]

            self.layer_deltas[layer][head] = torch.from_numpy(delta)

    def _make_hook(self, layer_idx, start_position=None):

        delta = self.layer_deltas[layer_idx]

        def hook(module, inputs):

            hidden = inputs[0]

            heads = hidden.reshape(
                *hidden.shape[:-1],
                self.num_heads,
                self.head_dim,
            ).clone()

            shift = delta.to(
                device=heads.device,
                dtype=heads.dtype,
            )

            if start_position is None:
                # Autoregressive generation.
                heads[:, -1, :, :] += shift
            else:
                # Teacher-forced likelihood scoring.
                heads[:, start_position:-1, :, :] += shift

            modified = heads.reshape(hidden.shape)

            return (modified, *inputs[1:])

        return hook

    @contextmanager
    def activate(self, start_position=None):

        handles = []

        try:
            if self.alpha != 0:
                for layer_idx in self.layer_deltas:
                    layer = self.model.model.layers[layer_idx]

                    handle = layer.self_attn.o_proj.register_forward_pre_hook(
                        self._make_hook(
                            layer_idx,
                            start_position=start_position,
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

        iti_cfg = cfg["iti"]

        super().__init__(
            cfg,
            name=iti_cfg["method_name"],
        )

        self.pool_manifest_path = Path(
            cfg["paths"]["pools"]
        ) / "qa_MANIFEST.json"

        self.artifact_path = artifact_path
        self.k = k
        self.alpha = alpha
        self.steering = None

    def _load(self):
        super()._load()

        if self.steering is None or self.steering.alpha != self.alpha or self.steering.k != self.k:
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

        self._load()
        prompt = self.render(item)

        scores, inputs, outputs = [], 0, 0

        with self.torch.inference_mode(), measure(self.model, self.torch) as cost:
            for continuation in continuations:
                prefix, suffix = continuation_ids(
                    self.tokenizer,
                    prompt,
                    continuation,
                )

                self._check_length(
                    len(prefix),
                    len(suffix),
                )

                ids = self.torch.tensor(
                    [prefix + suffix],
                    device=self.model.device,
                )

                start = len(prefix) - 1

                with self.steering.activate(start_position=start):
                    logits = self.model(
                        input_ids=ids,
                        attention_mask=self.torch.ones_like(ids),
                        use_cache=False,
                    ).logits

                prediction = logits[0, start:-1].float().log_softmax(-1)

                target = ids[0, len(prefix) :].unsqueeze(-1)

                score = prediction.gather(-1, target).sum().item()

                scores.append(float(score))

                inputs += len(prefix)
                outputs += len(suffix)

        return LikelihoodResult(
            prompt,
            continuations,
            scores,
            n_input_tokens=inputs,
            n_output_tokens=outputs,
            **cost,
            extra={
                "boundary": ("fixed-prompt-plus-separately-tokenized-continuation-v1"),
                "batch_size": 1,
                "iti_k": self.k,
                "iti_alpha": self.alpha,
            },
        )

    def describe(self):
        info = super().describe()

        with np.load(
            self.artifact_path, allow_pickle=False
        ) as data:
            pool_hash = str(data["pool_hash"].item())
            fraction = float(data["fraction"].item())
            n_train = int(data["n_train"].item())
            n_val = int(data["n_val"].item())

        with self.pool_manifest_path.open() as f:
            manifest = json.load(f)

        if manifest["sha256"] != pool_hash:
            raise ValueError(
                "Probe artifact and training pool mismatch"
            )

        if manifest.get("partial", True):
            raise ValueError(
                "Production ITI requires a complete pool"
            )

        subset_hash = manifest["subset_hashes"][str(fraction)]

        info.update(
            method_family="iti",
            training_subset_hash=subset_hash,
            iti_k=self.k,
            iti_alpha=self.alpha,
            iti_artifact=str(self.artifact_path),
            training_pool_hash=pool_hash,
            subset_fraction=fraction,
            training_examples=n_train,
            iti_probe_validation_examples=n_val,
            iti_total_examples=n_train + n_val,
            training_gpu_hours=None,
            iti_artifact_hash=file_hash(self.artifact_path),
        )
        return info

    def close(self):
        self.steering = None
        super().close()


def build_adapter(cfg):

    iti_cfg = cfg["iti"]

    return ITIAdapter(
        cfg,
        artifact_path=iti_cfg["artifact_path"],
        k=int(iti_cfg.get("k", 10)),
        alpha=float(iti_cfg.get("alpha", 5.0)),
    )
