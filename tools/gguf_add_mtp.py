# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/gguf_add_mtp.py — a Qwen3.5 MoE GGUF plus the HF checkpoint's MTP (next-token prediction) layer as blk.N (N = the base's
# block_count), for qml_serve --mtp-tokens 1 (unsloth's GGUF files leave the layer out):
#   python3 tools/gguf_add_mtp.py BASE.gguf MTP_DIR OUT.gguf [EXPERT_TYPE]
# MTP_DIR holds the safetensors with the mtp.* tensors (Qwen/Qwen3.5-35B-A3B: shard 14 of 14 and three tensors of shard 13).
# Norms +1 in F32 (Qwen3.5 RMSNorm (1 + w), as the GGUF conversion stores the stack's), router and shared expert gate F32,
# the experts in EXPERT_TYPE (Q8_0 default; Q4_0 when the GPU is short: they are most of the layer), the rest Q8_0; mtp.fc
# split into its embedding half and hidden half (fc(cat(e, h)) = W_e e + W_h h). block_count + 1, nextn_predict_layers 1.
# Needs numpy, safetensors (torch) and gguf-py.
import sys, json, struct
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q
from safetensors import safe_open

base, mtp_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
r = GGUFReader(base)
arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
nl = int(r.fields[arch + ".block_count"].parts[-1][0])
w = GGUFWriter(out, arch)
# key-values: all of the base's, block_count + 1, nextn_predict_layers 1
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    vt = f.types[0]
    if k == arch + ".block_count":
        w.add_uint32(k, nl + 1)
        continue
    if vt == gguf.GGUFValueType.ARRAY:
        et = f.types[-1]
        if et == gguf.GGUFValueType.STRING:
            vals = [bytes(f.parts[i]).decode("utf-8", errors="surrogateescape") for i in f.data]
        else:
            vals = [f.parts[i].tolist()[0] for i in f.data]
        w.add_key_value(k, vals, vt, sub_type=et)
    elif vt == gguf.GGUFValueType.STRING:
        w.add_key_value(k, bytes(f.parts[-1]).decode("utf-8", errors="surrogateescape"), vt)
    else:
        w.add_key_value(k, f.parts[-1].tolist()[0], vt)
w.add_uint32(arch + ".nextn_predict_layers", 1)
# the base's tensors as they are
for t in r.tensors:
    w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
# the MTP tensors
st = {}
import glob
for fn in sorted(glob.glob(mtp_dir + "/*.safetensors")):
    with safe_open(fn, "pt") as f:
        for k in f.keys():
            if k.startswith("mtp."):
                st[k] = f.get_tensor(k).float().numpy()
L = "blk.%d." % nl
def q8(a):
    return gguf.quants.quantize(np.ascontiguousarray(a, dtype=np.float32), Q.Q8_0)
def add_q8(name, a):
    w.add_tensor(name, q8(a), raw_dtype=Q.Q8_0)
def add_f32(name, a):
    w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32))
p = "mtp.layers.0."
add_f32(L + "attn_norm.weight", st[p + "input_layernorm.weight"] + 1.0)
add_f32(L + "post_attention_norm.weight", st[p + "post_attention_layernorm.weight"] + 1.0)
add_q8(L + "attn_q.weight", st[p + "self_attn.q_proj.weight"])
add_q8(L + "attn_k.weight", st[p + "self_attn.k_proj.weight"])
add_q8(L + "attn_v.weight", st[p + "self_attn.v_proj.weight"])
add_q8(L + "attn_output.weight", st[p + "self_attn.o_proj.weight"])
add_f32(L + "attn_q_norm.weight", st[p + "self_attn.q_norm.weight"] + 1.0)
add_f32(L + "attn_k_norm.weight", st[p + "self_attn.k_norm.weight"] + 1.0)
add_f32(L + "ffn_gate_inp.weight", st[p + "mlp.gate.weight"])
ne = st[p + "mlp.gate.weight"].shape[0]
# the experts in EXPERT_TYPE (the decode expert kernels take Q8_0, Q4_0 and the K / IQ types, not Q5_0)
xt = getattr(Q, sys.argv[4] if len(sys.argv) > 4 else "Q8_0")
for hf, g in (("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")):
    a = np.stack([st[p + "mlp.experts.%d.%s.weight" % (e, hf)] for e in range(ne)])
    w.add_tensor(L + g + ".weight", gguf.quants.quantize(np.ascontiguousarray(a, dtype=np.float32), xt), raw_dtype=xt)
add_f32(L + "ffn_gate_inp_shexp.weight", st[p + "mlp.shared_expert_gate.weight"].reshape(-1))
add_q8(L + "ffn_gate_shexp.weight", st[p + "mlp.shared_expert.gate_proj.weight"])
add_q8(L + "ffn_up_shexp.weight", st[p + "mlp.shared_expert.up_proj.weight"])
add_q8(L + "ffn_down_shexp.weight", st[p + "mlp.shared_expert.down_proj.weight"])
fc = st["mtp.fc.weight"]
E = fc.shape[0]
add_q8(L + "mtp_fc_embd.weight", fc[:, :E])
add_q8(L + "mtp_fc_hidden.weight", fc[:, E:])
add_f32(L + "mtp_norm_embd.weight", st["mtp.pre_fc_norm_embedding.weight"] + 1.0)
add_f32(L + "mtp_norm_hidden.weight", st["mtp.pre_fc_norm_hidden.weight"] + 1.0)
add_f32(L + "mtp_norm.weight", st["mtp.norm.weight"] + 1.0)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file(progress=False)
w.close()
print("wrote", out, "layers", nl, "+ MTP")
