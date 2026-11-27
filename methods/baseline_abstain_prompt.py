from halluc_eval.adapter import BaseAdapter
from halluc_eval.prompts import ABSTAIN_INSTRUCTION, task_prompt


def build_adapter(cfg):
    return BaseAdapter(
        cfg,
        name="abstain_prompt",
        prompt_builder=lambda item: task_prompt(item) + "\n" + ABSTAIN_INSTRUCTION,
    )
