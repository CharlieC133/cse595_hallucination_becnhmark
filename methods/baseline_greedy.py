from halluc_eval.adapter import BaseAdapter


def build_adapter(cfg):
    return BaseAdapter(cfg, name="greedy")
