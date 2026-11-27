import importlib.util
import os
from pathlib import Path
from typing import Protocol

from . import prompts
from .cost import measure
from .io import digest, file_hash
from .schema import GenConfig, Generation, Item, LikelihoodResult


class ModelAdapter(Protocol):
    name: str

    def generate(self, items: list[Item], gen_cfg: GenConfig) -> list[Generation]: ...
    def loglik(self, item: Item, continuations: list[str]) -> LikelihoodResult: ...
    def describe(self) -> dict: ...


def continuation_ids(tokenizer, prompt, continuation):
    # Define a fixed token boundary: never retokenize away the scored prompt suffix.
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    suffix = tokenizer.encode(continuation, add_special_tokens=False)
    if not prefix or not suffix:
        raise ValueError("Empty prompt or continuation tokens")
    return prefix, suffix


class BaseAdapter:
    def __init__(self, cfg, *, name="greedy", prompt_builder=None, chat=True):
        self.name = name
        self.cfg = cfg
        self.prompt_builder = prompt_builder or prompts.task_prompt
        self.chat = chat
        self.model = self.tokenizer = self.torch = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        model_cfg = self.cfg["model"]
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
            model_cfg.get("dtype", "bfloat16")
        ]
        kwargs = {
            "revision": model_cfg["revision"],
            "token": os.getenv("HF_TOKEN"),
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], **kwargs)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_cfg["name"], dtype=dtype, device_map=model_cfg.get("device", "auto"), **kwargs
        ).eval()

    def render(self, item):
        self._load()
        text = self.prompt_builder(item)
        if not isinstance(text, str) or prompts.task_prompt(item) not in text:
            raise ValueError("prompt_builder must preserve the complete shared task prompt")
        if self.chat:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
            )
        elif getattr(self.tokenizer, "add_bos_token", False) and self.tokenizer.bos_token:
            text = self.tokenizer.bos_token + text
        return text

    def _check_length(self, n_input, n_output):
        maximum = self.cfg["model"].get("max_input_tokens", 4096)
        context = getattr(self.model.config, "max_position_embeddings", maximum + n_output)
        if n_input > maximum or n_input + n_output > context:
            raise ValueError("Context limit exceeded; truncation is never silent")

    def generate(self, items, gen_cfg):
        self._load()
        results = []
        for item in items:
            prompt = self.render(item)
            tokens = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            tokens = {k: v.to(self.model.device) for k, v in tokens.items()}
            n_input = tokens["input_ids"].shape[1]
            self._check_length(n_input, gen_cfg.max_new_tokens)
            seed = int(digest([gen_cfg.seed, item.id, gen_cfg.sample_index])[:8], 16)
            self.torch.manual_seed(seed)
            kwargs = {
                "max_new_tokens": gen_cfg.max_new_tokens,
                "do_sample": gen_cfg.do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
            }
            if gen_cfg.do_sample:
                kwargs["temperature"] = gen_cfg.temperature
            with self.torch.inference_mode(), measure(self.model, self.torch) as cost:
                output = self.model.generate(**tokens, **kwargs)
            generated = output[0, n_input:]
            results.append(
                Generation(
                    self.tokenizer.decode(generated, skip_special_tokens=True),
                    prompt,
                    n_input_tokens=n_input,
                    n_output_tokens=len(generated),
                    **cost,
                    extra={"batch_size": 1, "truncated": False, "seed": seed},
                )
            )
        return results

    def loglik(self, item, continuations):
        self._load()
        prompt = self.render(item)
        scores, inputs, outputs = [], 0, 0
        with self.torch.inference_mode(), measure(self.model, self.torch) as cost:
            for continuation in continuations:
                prefix, suffix = continuation_ids(self.tokenizer, prompt, continuation)
                self._check_length(len(prefix), len(suffix))
                ids = self.torch.tensor([prefix + suffix], device=self.model.device)
                logits = self.model(input_ids=ids, attention_mask=self.torch.ones_like(ids)).logits
                start = len(prefix) - 1
                prediction = logits[0, start:-1].float().log_softmax(-1)
                target = ids[0, len(prefix) :].unsqueeze(-1)
                scores.append(float(prediction.gather(-1, target).sum().item()))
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
                "boundary": "fixed-prompt-plus-separately-tokenized-continuation-v1",
                "batch_size": 1,
            },
        )

    def describe(self):
        self._load()
        local = Path(self.cfg["model"]["name"])
        checkpoint_hash = (
            digest(
                {
                    str(p.relative_to(local)): file_hash(p)
                    for p in sorted(local.rglob("*"))
                    if p.is_file()
                }
            )
            if local.is_dir()
            else None
        )
        return {
            "name": self.name,
            "model": self.cfg["model"],
            "model_revision": getattr(self.model.config, "_commit_hash", None),
            "tokenizer_revision": self.tokenizer.init_kwargs.get("_commit_hash"),
            "local_checkpoint_hash": checkpoint_hash,
            "prompt_version": prompts.VERSION,
            "chat": self.chat,
            "training_examples": 0,
            "training_gpu_hours": 0,
            "training_pool_hash": None,
            "subset_fraction": None,
        }

    def close(self):
        self.model = self.tokenizer = None
        if self.torch is not None and self.torch.cuda.is_available():
            import gc

            gc.collect()
            self.torch.cuda.empty_cache()


def load_adapter(path, cfg):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(
        "halluc_eval_method_" + file_hash(path)[:12], path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    adapter = module.build_adapter(cfg)
    for key in ("name", "describe", "generate", "loglik"):
        if not hasattr(adapter, key):
            raise TypeError(f"Adapter is missing {key}")
    adapter.source_hash = file_hash(path)
    return adapter
