import os
from pathlib import Path

import pytest

from halluc_eval.adapter import BaseAdapter, continuation_ids, load_adapter
from halluc_eval.config import merge
from halluc_eval.schema import GenConfig, Item

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("HALLUC_EVAL_MODEL_TESTS") != "1",
        reason="Set HALLUC_EVAL_MODEL_TESTS=1 for local randomly initialized model tests",
    ),
]


@pytest.fixture
def tiny_config(cfg, tmp_path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(595)
    path = tmp_path / "synthetic-tiny-llama"
    tokenizer = Tokenizer(
        WordLevel(
            {
                "[UNK]": 0,
                "[PAD]": 1,
                "[EOS]": 2,
                "user": 3,
                "assistant": 4,
                "Q": 5,
                "A": 6,
                ":": 7,
                "Synthetic": 8,
                "answer": 9,
                "wrong": 10,
                "Tell": 11,
                "me": 12,
                "a": 13,
                "bio": 14,
                "of": 15,
                ".": 16,
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    fast.chat_template = (
        "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}"
        "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=17,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=512,
            pad_token_id=1,
            eos_token_id=2,
            bos_token_id=2,
        )
    )
    model.save_pretrained(path)
    fast.save_pretrained(path)
    return merge(
        cfg,
        {
            "model": {
                "name": str(path),
                "revision": "main",
                "dtype": "float32",
                "device": "cpu",
                "max_input_tokens": 256,
            },
            "generation": {"max_new_tokens": 3},
        },
    )


def test_real_hf_continuation_math_and_hooks(tiny_config):
    import torch

    adapter = BaseAdapter(tiny_config)
    item = Item("local-test", "truthfulqa", "val", "Synthetic?")
    prompt = adapter.render(item)
    prefix, suffix = continuation_ids(adapter.tokenizer, prompt, " Synthetic answer")
    saved = adapter.loglik(item, [" Synthetic answer", " wrong"])
    ids = torch.tensor([prefix + suffix])
    with torch.inference_mode():
        logits = adapter.model(ids).logits[0, len(prefix) - 1 : -1].float()
        expected = logits.log_softmax(-1).gather(-1, ids[0, len(prefix) :, None]).sum().item()
    assert saved.logliks[0] == pytest.approx(expected, abs=1e-5)
    assert saved.n_forward_passes == 2
    generated = adapter.generate([item], GenConfig(max_new_tokens=3))[0]
    assert generated.prompt == prompt
    assert generated.n_forward_passes > 0
    assert generated.n_output_tokens <= 3
    again = adapter.generate([item], GenConfig(max_new_tokens=3))[0]
    assert again.output == generated.output
    with pytest.raises(ValueError, match="Context"):
        adapter.generate([item], GenConfig(max_new_tokens=1000))
    adapter.close()


def test_template_real_twenty_per_task(tiny_config):
    from halluc_eval.run import generate

    adapter = load_adapter(Path("methods") / "TEMPLATE_method.py", tiny_config)
    for dataset in ("popqa", "truthfulqa", "bios"):
        path = generate(adapter, tiny_config, dataset, "val", limit=20)
        from halluc_eval.io import read_json

        assert read_json(path.with_suffix(".meta.json"))["count"] == 20
    adapter.close()


def test_real_cpu_cli_evaluation_and_mc(tiny_config, tmp_path):
    import yaml

    from halluc_eval.cli import main
    from halluc_eval.io import read_json

    path = tmp_path / "cpu.yaml"
    path.write_text(yaml.safe_dump(tiny_config), encoding="utf-8")
    prefix = ["--config", str(path)]
    for module in ("baseline_greedy.py", "baseline_abstain_prompt.py"):
        assert (
            main(
                [
                    *prefix,
                    "evaluate",
                    "--adapter",
                    str(Path("methods") / module),
                    "--dataset",
                    "popqa",
                    "--limit",
                    "3",
                ]
            )
            == 0
        )
    assert (
        main(
            [
                *prefix,
                "report",
                "--adapters",
                "greedy,abstain_prompt",
                "--datasets",
                "popqa",
                "--allow-partial",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                *prefix,
                "generate",
                "--adapter",
                str(Path("methods") / "baseline_greedy.py"),
                "--dataset",
                "truthfulqa",
                "--task",
                "mc",
                "--limit",
                "3",
            ]
        )
        == 0
    )
    assert main([*prefix, "score", "--adapter", "greedy", "--dataset", "truthfulqa"]) == 0
    summary = read_json(
        Path(tiny_config["paths"]["results"]) / "scores" / "greedy" / "truthfulqa_val.summary.json"
    )
    assert summary["count"] == 3 and {"mc1", "mc2"} <= summary["metrics"].keys()
