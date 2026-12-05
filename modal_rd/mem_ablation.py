"""Peak-memory ablation of the attention-output memory savers on one frozen eval_niah config.

    python -m modal_rd.mem_ablation --variant pre24 <eval_niah args...>

Reproduces earlier code states by patching the current code from outside, so every variant runs the same
source, prompts and kernel:

  pre24   kernel output contiguous [H, n, d] (before PR #24: the reshape for o_proj copies it) and Q kept
          alive until the attention forward returns (before `del q`)
  main    strided kernel output (PR #24), Q kept alive (main before `del q`)
  delq    current code: strided output and Q freed before o_proj

Combine with eval_niah's --inplace-residual to measure that saver too. Generated ids must match across variants
(all are exact).
"""
import argparse
import sys

from modal_rd import attention as rd
from modal_rd import eval_niah


def keep_q_alive(model):
    """Hold each layer's q_proj output until its attention forward returns (pre-`del q` lifetime)."""
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.q_proj.register_forward_hook(lambda m, a, out, attn=attn: setattr(attn, "_held_q", out))
        attn.register_forward_hook(lambda m, a, out: setattr(m, "_held_q", None))


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--variant", required=True, choices=["pre24", "main", "delq"])
    a, rest = p.parse_known_args()
    if a.variant == "pre24":
        flash = rd.bigger_bird_flash
        rd.bigger_bird_flash = lambda *args, **kw: flash(*args, **kw).contiguous()
    if a.variant in ("pre24", "main"):
        build = eval_niah.build
        def build_keep_q(*args, **kw):
            model = build(*args, **kw)
            keep_q_alive(model)
            return model
        eval_niah.build = build_keep_q
    sys.argv = [sys.argv[0], *rest]
    print(f"mem_ablation variant={a.variant}", flush=True)
    eval_niah.main()


if __name__ == "__main__":
    main()
