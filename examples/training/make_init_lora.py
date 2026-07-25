#!/usr/bin/env python3
"""Create a zero-initialized GGUF LoRA adapter for a base GGUF model.

A ~ small random, B = 0  (standard LoRA cold start: initial delta = 0).
Targets attention projections and MoE expert matmuls (the latter exercise
GGML_OP_MUL_MAT_ID's backward). Shapes follow llama.cpp's adapter convention:
  base [in, out]           -> lora_a ne=[in, rank],        lora_b ne=[rank, out]
  base [in, out, n_expert] -> lora_a ne=[in, rank, n_exp], lora_b ne=[rank, out, n_exp]
(numpy array shapes are the reverse of ggml ne order)

Usage: make_init_lora.py <base.gguf> <out_adapter.gguf> [rank] [alpha] [targets]

targets is an optional comma-separated list of tensor-name suffixes, e.g.
"attn_q.weight,attn_output.weight". Restricting it keeps the adapter small: on a
512-expert model the expert matmuls alone run to several GB at rank 8.
"""
import sys, numpy as np, gguf

DEFAULT_TARGETS = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
)

def main():
    base, out = sys.argv[1], sys.argv[2]
    rank  = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else float(rank)
    targets = tuple(s.strip() for s in sys.argv[5].split(",")) if len(sys.argv) > 5 else DEFAULT_TARGETS

    r = gguf.GGUFReader(base)
    def kv_str(k):
        f = r.fields[k]; return f.parts[f.data[0]].tobytes().decode()
    arch = kv_str("general.architecture")

    w = gguf.GGUFWriter(out, arch)
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", alpha)

    rng = np.random.default_rng(0)
    n = 0
    for t in r.tensors:
        if not any(t.name.endswith(s) for s in targets):
            continue
        ne = [int(x) for x in t.shape]   # ggml ne order [in, out(, n_exp)]
        if len(ne) == 2:
            in_, out_ = ne
            a = (rng.standard_normal((rank, in_)) / np.sqrt(in_)).astype(np.float32)
            b = np.zeros((out_, rank), dtype=np.float32)
        elif len(ne) == 3:
            in_, out_, nexp = ne
            a = (rng.standard_normal((nexp, rank, in_)) / np.sqrt(in_)).astype(np.float32)
            b = np.zeros((nexp, out_, rank), dtype=np.float32)
        else:
            continue
        w.add_tensor(t.name + ".lora_a", a)
        w.add_tensor(t.name + ".lora_b", b)
        n += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out}: arch={arch} rank={rank} alpha={alpha} targets={n} tensors={2*n}")

if __name__ == "__main__":
    main()
