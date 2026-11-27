"""Copy this module; keep the task prompt and implement your method's hooks."""

from halluc_eval.adapter import BaseAdapter
from halluc_eval.prompts import task_prompt


class ExampleAdapter(BaseAdapter):
    def describe(self):
        info = super().describe()
        # Replace these with actual training provenance, or null when unavailable.
        info.update(
            training_pool_hash=None,
            subset_fraction=None,
            training_examples=None,
            training_gpu_hours=None,
        )
        return info


def build_adapter(cfg):
    return ExampleAdapter(cfg, name="template", prompt_builder=task_prompt)
