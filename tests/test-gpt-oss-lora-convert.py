"""gpt-oss MoE per-expert LoRA -> fused-expert GGUF conversion (convert_lora_to_gguf.py).

Regression tests for hosting a gpt-oss LoRA adapter via --lora: the adapter stores experts
per-expert (mlp.experts.{down_projs,gate_up_projs}.{E}.lora_{A,B}) but gpt-oss GGUF wants them
fused (ffn_{down,gate,up}_exps). Run: python3 tests/test-gpt-oss-lora-convert.py
"""
import torch
from convert_lora_to_gguf import LoraTorchTensor, _fuse_gpt_oss_expert_lora
def _eff(lt): return lt._lora_B @ lt._lora_A

def test_permute_nd_transpose():
    ne, r, out, inp = 4, 8, 16, 12
    lt = LoraTorchTensor(torch.randn(ne, r, inp), torch.randn(ne, out, r))
    assert lt.shape == (ne, out, inp)
    ltt = lt.transpose(-1, -2)
    assert ltt.shape == (ne, inp, out)
    assert torch.allclose(_eff(ltt), _eff(lt).transpose(-1, -2), atol=1e-5)
    print("PASS permute ND transpose")

def test_permute_2d_unchanged():
    lt = LoraTorchTensor(torch.randn(8, 12), torch.randn(16, 8))
    assert torch.allclose(_eff(lt.transpose(-1, -2)), _eff(lt).transpose(-1, -2), atol=1e-5)
    print("PASS permute 2D unchanged")

def test_fuse_experts_shapes_and_split():
    NE, R, H, I = 4, 8, 16, 16
    p = "base_model.model.model.layers.0.mlp.experts"
    d = {}
    for e in range(NE):
        d[f"{p}.down_projs.{e}.lora_A.weight"] = torch.randn(R, I)
        d[f"{p}.down_projs.{e}.lora_B.weight"] = torch.randn(H, R)
        d[f"{p}.gate_up_projs.{e}.lora_A.weight"] = torch.randn(R, H)
        d[f"{p}.gate_up_projs.{e}.lora_B.weight"] = torch.randn(2 * I, R)
    d["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"] = torch.randn(R, H)
    out = _fuse_gpt_oss_expert_lora(d)
    assert out[f"{p}.down_proj.lora_A.weight"].shape == (NE, R, I)
    assert out[f"{p}.down_proj.lora_B.weight"].shape == (NE, H, R)
    assert out[f"{p}.gate_proj.lora_A.weight"].shape == (NE, R, H)
    assert out[f"{p}.gate_proj.lora_B.weight"].shape == (NE, I, R)
    assert out[f"{p}.up_proj.lora_B.weight"].shape == (NE, I, R)
    assert any("q_proj" in k for k in out)  # attention passthrough
    gu = d[f"{p}.gate_up_projs.3.lora_B.weight"]
    assert torch.equal(out[f"{p}.gate_proj.lora_B.weight"][3], gu[0::2, :])
    assert torch.equal(out[f"{p}.up_proj.lora_B.weight"][3], gu[1::2, :])
    print("PASS fuse experts (shapes + gate/up interleave + passthrough)")

def test_fuse_noop_for_non_gpt_oss():
    d = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 16)}
    assert _fuse_gpt_oss_expert_lora(d) is d
    print("PASS fuse no-op for non-gpt-oss")

if __name__ == "__main__":
    test_permute_nd_transpose(); test_permute_2d_unchanged()
    test_fuse_experts_shapes_and_split(); test_fuse_noop_for_non_gpt_oss()
    print("ALL PASS")
