"""One round of factual self-feedback for the shared QA benchmark."""

from dataclasses import replace

from halluc_eval.adapter import BaseAdapter
from halluc_eval.prompts import task_prompt


def refinement_prompt(item):
    shared_prompt = task_prompt(item)
    context = item.meta.get("_self_refine_context")
    return shared_prompt if context is None else f"{shared_prompt}\n\n{context}"


class SelfRefineAdapter(BaseAdapter):
    def generate(self, items, gen_cfg):
        drafts = super().generate(items, gen_cfg)
        critique_items = [
            replace(
                item,
                meta={
                    **item.meta,
                    "_self_refine_context": (
                        f"Draft answer: {draft.output}\n"
                        "Your task at this stage is to critique the draft. Identify any "
                        "specific factual error, unsupported detail, or missed premise. "
                        "Suggest a correction only if you are confident. If no change "
                        "is justified, say so. Return only brief feedback."
                    ),
                },
            )
            for item, draft in zip(items, drafts, strict=True)
        ]
        critiques = super().generate(critique_items, gen_cfg)
        revision_items = [
            replace(
                item,
                meta={
                    **item.meta,
                    "_self_refine_context": (
                        f"Draft answer: {draft.output}\n"
                        f"Feedback: {critique.output}\n"
                        "Reconsider the draft using the feedback. Preserve it if no "
                        "change is justified. Avoid introducing unsupported facts. "
                        "Return only the final answer in the required format."
                    ),
                },
            )
            for item, draft, critique in zip(items, drafts, critiques, strict=True)
        ]
        revisions = super().generate(revision_items, gen_cfg)

        results = []
        for draft, critique, revision in zip(drafts, critiques, revisions, strict=True):
            stages = (draft, critique, revision)
            results.append(
                replace(
                    revision,
                    n_input_tokens=sum(stage.n_input_tokens for stage in stages),
                    n_output_tokens=sum(stage.n_output_tokens for stage in stages),
                    n_forward_passes=sum(stage.n_forward_passes for stage in stages),
                    latency_s=sum(stage.latency_s for stage in stages),
                    peak_gpu_memory_bytes=max(
                        (
                            stage.peak_gpu_memory_bytes
                            for stage in stages
                            if stage.peak_gpu_memory_bytes is not None
                        ),
                        default=None,
                    ),
                    extra={
                        **revision.extra,
                        "draft_prompt": draft.prompt,
                        "draft_answer": draft.output,
                        "critique_prompt": critique.prompt,
                        "critique": critique.output,
                    },
                )
            )
        return results

    def describe(self):
        return {**super().describe(), "method_family": "self_refine", "rounds": 1}


def build_adapter(cfg):
    return SelfRefineAdapter(cfg, name="self_refine", prompt_builder=refinement_prompt)
