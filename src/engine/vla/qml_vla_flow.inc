// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/vla/qml_vla_flow.inc — a flow matching VLA policy (SmolVLA) on the engine's own kernels.
// Included by qml_vla.cpp inside its anonymous namespace (it uses loader_t, dw_t, vit_layer_t, dalloc, load_json).
//
// One call: per camera the SigLIP-type encoder (512 px, patch 16, 12 blocks, last LayerNorm), the 4 x 4 pixel shuffle and the
// connector (64 rows of 960), the instruction's token rows and the robot state row; the language model (32 layers) over that
// prefix once, keeping each layer's K (after RoPE) and V; then 10 Euler steps of the action expert (32 layers, self attention
// over the prefix and the earlier action rows on even layers, cross attention to the projected prefix K / V on odd ones),
// x <- x - 0.1 v from noise at t = 1. The reference is lerobot 0.4.4 policies/smolvla; its code is not in the engine.

constexpr uint32_t k_fv_img = 512, k_fv_patch = 16, k_fv_grid = 32, k_fv_np = 1024;   // 1024 patches of 16 x 16
constexpr uint32_t k_fv_kp = 3 * k_fv_patch * k_fv_patch, k_fv_shuf = 4;                // patch values; pixel shuffle factor
constexpr uint32_t k_fv_rows = k_fv_np / (k_fv_shuf * k_fv_shuf);                       // 64 image rows after the shuffle
constexpr float    k_fv_rope = 10000.0f;                                                 // lerobot's apply_rope base (not
                                                                                         // the text config's rope_theta)

//------------------------------------------------------------
//Type : flow_lm_t — one language model layer (Llama type)
//------------------------------------------------------------
struct flow_lm_t
{
    dw_t n1, n2, qkv, o, gu, down;          // qkv: [q; k; v] rows, gu: [gate; up] rows (f16); norms fp32
};

//------------------------------------------------------------
//Type : flow_ex_t — one action expert layer
//------------------------------------------------------------
struct flow_ex_t
{
    bool cross = false;                     // odd layers: K / V from the prefix's K / V through k, v
    dw_t n1, n2, q, kv, k, v, o, gu, down;  // kv: [k; v] of the action rows (self layers); k, v: [320][320] (cross layers)
};

//------------------------------------------------------------
//Type : flow_t — the policy: sizes, weights, plans and buffers
//------------------------------------------------------------
struct flow_t
{
    uint32_t E = 960, Ex = 480, H = 15, KV = 5, dh = 64, F = 2560, Fx = 1280, L = 32;
    uint32_t chunk = 50, A = 32, S = 32, adim = 7, sdim = 8, steps = 10, cams = 2, max_tok = 48, Lmax = 0;
    float    min_period = 0.004f, max_period = 4.0f, eps = 1e-5f;
    // vision
    uint32_t VD = 768, VH = 12, VF = 3072, VL = 12;
    dw_t                       patch_w, patch_b, pos, post_w, post_b, conn;
    std::vector<vit_layer_t>   vis;
    // language model, expert, small fp32 layers
    std::vector<flow_lm_t>     lm;
    std::vector<flow_ex_t>     ex;
    dw_t                       ex_norm, act_in, act_in_b, t_in, t_in_b, t_out, t_out_b, act_out, act_out_b;
    std::vector<float>         state_w, state_b;                  // [E][S], [E] (host: one row per call)
    std::vector<float>         s_mean, s_std, a_mean, a_std;      // robot state and action statistics
    qml_st_entry_t                 embed;                             // token embedding rows, read per token from the file
    qml_tokenizer_t *          tok = nullptr;
    // plans
    qml_tensor_gemm_plan_t *       p_patch = nullptr, * p_vqkv = nullptr, * p_vproj = nullptr, * p_vfc1 = nullptr, * p_vfc2 = nullptr, * p_conn = nullptr;
    qml_tensor_gemm_plan_t *       p_qkv = nullptr, * p_o = nullptr, * p_gu = nullptr, * p_down = nullptr;
    qml_tensor_gemm_plan_t *       p_xq = nullptr, * p_xkv = nullptr, * p_xc = nullptr, * p_xo = nullptr, * p_xgu = nullptr, * p_xdown = nullptr;
    qml_tensor_gemm_plan_t *       p_ain = nullptr, * p_tin = nullptr, * p_tout = nullptr, * p_aout = nullptr;
    // buffers (device)
    __half *                   px = nullptr, * vxh = nullptr, * vqkv = nullptr, * vah = nullptr, * vfh = nullptr, * shuf = nullptr;
    float *                    vres = nullptr, * vt = nullptr, * img = nullptr;
    int32_t *                  vseg = nullptr, * seg_p = nullptr, * seg_s = nullptr, * seg_c = nullptr;
    float *                    h = nullptr, * nrm = nullptr, * big = nullptr, * af = nullptr;
    __half *                   xh = nullptr, * att = nullptr, * ao = nullptr;
    std::vector<float *>       k32, v32;                          // per layer [Lmax][KV * dh] (K after RoPE)
    std::vector<__half *>      k16, v16;
    float *                    e = nullptr, * en = nullptr, * qf = nullptr, * kvf = nullptr, * kc = nullptr, * vc = nullptr;
    float *                    x = nullptr, * cat = nullptr, * t1 = nullptr, * ones = nullptr, * vel = nullptr, * gu = nullptr;
    __half *                   eh = nullptr;
};

//------------------------------------------------------------
//Func : flow_plan
//  in: n, k, max_m; f32 — fp32 activations and weights (else f16); out (out)
// out: true when created
//------------------------------------------------------------
bool flow_plan(uint32_t n, uint32_t k, uint32_t max_m, bool f32, qml_tensor_gemm_plan_t ** out)
{
    return (f32 ? qml_tensor_gemm_plan_create_f32(n, k, max_m, 0, out) : qml_tensor_gemm_plan_create_f16(n, k, max_m, 0, out)) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : flow_cat
//tensors stacked by rows as one f16 matrix (q / k / v projections, gate / up)
//  in: ld — loader; names; w (out)
// out: true when every tensor was read and they have the same width
//------------------------------------------------------------
bool flow_cat(loader_t & ld, const std::vector<std::string> & names, dw_t & w)
{
    std::vector<__half> h;
    uint32_t rows = 0, cols = 0;
    for (const std::string & n : names)
    {
        std::vector<float> f;
        std::vector<int64_t> sh;
        if (!ld.values(n, f, sh) || sh.size() != 2 || (cols && QML_CAST(uint32_t, sh[1]) != cols))
            return false;
        cols = QML_CAST(uint32_t, sh[1]), rows += QML_CAST(uint32_t, sh[0]);
        for (float x : f)
            h.push_back(__float2half(x));
    }
    w.rows = rows, w.cols = cols;
    return ld.upload(h.data(), h.size() * 2, &w.p);
}

//------------------------------------------------------------
//Func : flow_f32
//a fp32 matrix (or vector) on the device, rows = first dimension
//  in: ld; name; w (out)
// out: true when read
//------------------------------------------------------------
bool flow_f32(loader_t & ld, const std::string & name, dw_t & w)
{
    std::vector<float> f;
    std::vector<int64_t> sh;
    if (!ld.values(name, f, sh) || sh.empty())
        return false;
    w.rows = sh.size() == 2 ? QML_CAST(uint32_t, sh[0]) : 1u, w.cols = QML_CAST(uint32_t, f.size() / w.rows);
    return ld.upload(f.data(), f.size() * 4, &w.p);
}

//------------------------------------------------------------
//Func : flow_stats
//mean and std of the robot state and the action from the normalizer files lerobot saves next to the policy
//  in: dir; fl (in/out)
// out: true when both pairs were found with the expected sizes
//------------------------------------------------------------
bool flow_stats(const std::string & dir, flow_t & fl)
{
    DIR * dd = opendir(dir.c_str());
    if (!dd)
        return false;
    std::string file;
    while (const dirent * de = readdir(dd))
    {
        const std::string n = de->d_name;
        if (n.find("policy_preprocessor_step_") == 0 && n.find("normalizer_processor.safetensors") != std::string::npos)
            file = n;
    }
    closedir(dd);
    std::map<std::string, qml_st_entry_t> ix;
    if (file.empty())
        return false;
    // the index reader takes a directory with model.safetensors; read this one file's header the same way
    const std::string path = dir + "/" + file;
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    uint64_t hl = 0;
    bool ok = pread(fd, &hl, 8, 0) == 8 && hl > 2 && hl < (1u << 24);
    std::string hdr(ok ? hl : 0, '\0');
    ok = ok && pread(fd, &hdr[0], hl, 8) == QML_CAST(ssize_t, hl);
    qml_json_t hj;
    ok = ok && qml_json_parse(hdr.data(), hdr.size(), &hj, nullptr) && hj.kind == qml_json_t::OBJ;
    auto get = [&](const char * name, std::vector<float> & out) {
        const qml_json_t * e = ok ? hj.get(name) : nullptr;
        const qml_json_t * dt = e ? e->get("dtype") : nullptr, * of = e ? e->get("data_offsets") : nullptr;
        if (!dt || dt->str != "F32" || !of || of->arr.size() != 2)
            return false;
        const uint64_t a = QML_CAST(uint64_t, of->arr[0].num), b = QML_CAST(uint64_t, of->arr[1].num);
        out.resize((b - a) / 4);
        return pread(fd, out.data(), b - a, QML_CAST(off_t, 8 + hl + a)) == QML_CAST(ssize_t, b - a);
    };
    ok = get("observation.state.mean", fl.s_mean) && get("observation.state.std", fl.s_std) && get("action.mean", fl.a_mean) &&
         get("action.std", fl.a_std);
    close(fd);
    return ok && fl.s_mean.size() == fl.sdim && fl.s_std.size() == fl.sdim && fl.a_mean.size() == fl.adim && fl.a_std.size() == fl.adim;
}

//------------------------------------------------------------
//Func : flow_load
//the policy of a lerobot SmolVLA checkpoint directory (config.json type smolvla, model.safetensors, the normalizer files,
//tokenizer.qmlt made by tools/vla_prep.py)
//  in: v; dir; cfg — its config.json; fl (out)
// out: NULL, or what failed
//------------------------------------------------------------
const char * flow_load(qml_vla * v, const std::string & dir, const qml_json_t & cfg, flow_t & fl, std::string & missing)
{
    auto num = [&](const char * k, double def) { const qml_json_t * x = cfg.get(k); return x && x->kind == qml_json_t::NUM ? x->num : def; };
    const qml_json_t * am = cfg.get("attention_mode");
    if (!am || am->str != "cross_attn" || QML_FLOAT_NOT_EQ(num("self_attn_every_n_layers", 0), 2) || num("num_expert_layers", -1) > 0 ||
        num("num_vlm_layers", 0) > 0 || QML_FLOAT_NOT_EQ(num("expert_width_multiplier", 0), 0.5) || QML_FLOAT_NOT_EQ(num("add_image_special_tokens", 0), 0))
        return "SmolVLA layout other than cross attention every other layer, full depth, half-width expert";
    fl.chunk = QML_CAST(uint32_t, num("chunk_size", 50)), fl.steps = QML_CAST(uint32_t, num("num_steps", 10));
    fl.A = QML_CAST(uint32_t, num("max_action_dim", 32)), fl.S = QML_CAST(uint32_t, num("max_state_dim", 32)), fl.max_tok = QML_CAST(uint32_t, num("tokenizer_max_length", 48));
    fl.min_period = QML_CAST(float, num("min_period", 0.004)), fl.max_period = QML_CAST(float, num("max_period", 4.0));
    const qml_json_t * rs = cfg.get("resize_imgs_with_padding");
    if (!rs || rs->arr.size() != 2 || QML_CAST(uint32_t, rs->arr[0].num) != k_fv_img || QML_CAST(uint32_t, rs->arr[1].num) != k_fv_img)
        return "image size other than 512";
    const qml_json_t * inf = cfg.get("input_features"), * outf = cfg.get("output_features");
    fl.cams = 0;
    for (size_t i = 0; inf && i < inf->obj.size(); i++)
    {
        const qml_json_t * t = inf->obj[i].second.get("type"), * sh = inf->obj[i].second.get("shape");
        if (t && t->str == "VISUAL")
            fl.cams++;
        else if (t && t->str == "STATE" && sh && sh->arr.size() == 1)
            fl.sdim = QML_CAST(uint32_t, sh->arr[0].num);
    }
    const qml_json_t * act = outf ? outf->get("action") : nullptr, * ash = act ? act->get("shape") : nullptr;
    if (!fl.cams || fl.cams > 4 || !ash || ash->arr.size() != 1 || fl.sdim > fl.S)
        return "input / output features";
    fl.adim = QML_CAST(uint32_t, ash->arr[0].num);
    if (fl.adim > fl.A || fl.chunk == 0 || fl.chunk > 256 || fl.steps == 0 || fl.steps > 100)
        return "action sizes";
    if (!flow_stats(dir, fl))
        return "normalizer statistics";
    const std::string tq = dir + "/tokenizer.qmlt";
    if (qml_tokenizer_open_file(tq.c_str(), &fl.tok) != QML_OK)
    {
        missing = qml_last_error_detail();
        return "tokenizer.qmlt (tools/vla_prep.py)";
    }
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return "safetensors index";
    loader_t ld;
    ld.ix = &ix, ld.v = v;
    const std::string P = "model.vlm_with_expert.vlm.model.", X = "model.vlm_with_expert.lm_expert.", V = P + "vision_model.";
    auto fail = [&](const char * what) { missing = ld.missing; return what; };
    // vision
    if (!ld.mat(V + "embeddings.patch_embedding.weight", fl.patch_w) || !ld.vec(V + "embeddings.patch_embedding.bias", fl.patch_b) ||
        !ld.vec(V + "embeddings.position_embedding.weight", fl.pos) || !ld.vec(V + "post_layernorm.weight", fl.post_w) ||
        !ld.vec(V + "post_layernorm.bias", fl.post_b) || !ld.mat(P + "connector.modality_projection.proj.weight", fl.conn))
        return fail("vision embeddings");
    if (fl.patch_w.rows != fl.VD || fl.patch_w.cols != k_fv_kp || fl.pos.cols != k_fv_np * fl.VD || fl.conn.cols != fl.VD * k_fv_shuf * k_fv_shuf ||
        fl.conn.rows != fl.E)
        return "vision shape";
    fl.vis.resize(fl.VL);
    for (uint32_t l = 0; l < fl.VL; l++)
    {
        const std::string b = V + "encoder.layers." + std::to_string(l) + ".";
        vit_layer_t & y = fl.vis[l];
        std::vector<float> qb, kb, vb, cb;
        std::vector<int64_t> sh;
        if (!ld.vec(b + "layer_norm1.weight", y.n1w) || !ld.vec(b + "layer_norm1.bias", y.n1b) ||
            !flow_cat(ld, { b + "self_attn.q_proj.weight", b + "self_attn.k_proj.weight", b + "self_attn.v_proj.weight" }, y.qkv) ||
            !ld.values(b + "self_attn.q_proj.bias", qb, sh) || !ld.values(b + "self_attn.k_proj.bias", kb, sh) || !ld.values(b + "self_attn.v_proj.bias", vb, sh) ||
            !ld.mat(b + "self_attn.out_proj.weight", y.proj) || !ld.vec(b + "self_attn.out_proj.bias", y.proj_b) ||
            !ld.vec(b + "layer_norm2.weight", y.n2w) || !ld.vec(b + "layer_norm2.bias", y.n2b) || !ld.mat(b + "mlp.fc1.weight", y.fc1) ||
            !ld.vec(b + "mlp.fc1.bias", y.fc1_b) || !ld.mat(b + "mlp.fc2.weight", y.fc2) || !ld.vec(b + "mlp.fc2.bias", y.fc2_b))
            return fail("vision block");
        cb = qb, cb.insert(cb.end(), kb.begin(), kb.end()), cb.insert(cb.end(), vb.begin(), vb.end());
        if (!ld.upload(cb.data(), cb.size() * 4, &y.qkv_b.p) || y.qkv.rows != 3 * fl.VD || y.fc1.rows != fl.VF)
            return "vision block shape";
    }
    // language model
    fl.lm.resize(fl.L);
    for (uint32_t l = 0; l < fl.L; l++)
    {
        const std::string b = P + "text_model.layers." + std::to_string(l) + ".";
        flow_lm_t & y = fl.lm[l];
        if (!ld.vec(b + "input_layernorm.weight", y.n1) || !ld.vec(b + "post_attention_layernorm.weight", y.n2) ||
            !flow_cat(ld, { b + "self_attn.q_proj.weight", b + "self_attn.k_proj.weight", b + "self_attn.v_proj.weight" }, y.qkv) ||
            !ld.mat(b + "self_attn.o_proj.weight", y.o) || !flow_cat(ld, { b + "mlp.gate_proj.weight", b + "mlp.up_proj.weight" }, y.gu) ||
            !ld.mat(b + "mlp.down_proj.weight", y.down))
            return fail("language model layer");
        if (y.qkv.rows != (fl.H + 2 * fl.KV) * fl.dh || y.qkv.cols != fl.E || y.gu.rows != 2 * fl.F || y.down.cols != fl.F)
            return "language model shape";
    }
    // action expert
    fl.ex.resize(fl.L);
    for (uint32_t l = 0; l < fl.L; l++)
    {
        const std::string b = X + "layers." + std::to_string(l) + ".";
        flow_ex_t & y = fl.ex[l];
        y.cross = l % 2 == 1;
        if (!ld.vec(b + "input_layernorm.weight", y.n1) || !ld.vec(b + "post_attention_layernorm.weight", y.n2) ||
            !ld.mat(b + "self_attn.q_proj.weight", y.q) || !ld.mat(b + "self_attn.o_proj.weight", y.o) ||
            !flow_cat(ld, { b + "mlp.gate_proj.weight", b + "mlp.up_proj.weight" }, y.gu) || !ld.mat(b + "mlp.down_proj.weight", y.down))
            return fail("expert layer");
        if (y.cross ? (!ld.mat(b + "self_attn.k_proj.weight", y.k) || !ld.mat(b + "self_attn.v_proj.weight", y.v))
                    : !flow_cat(ld, { b + "self_attn.k_proj.weight", b + "self_attn.v_proj.weight" }, y.kv))
            return fail("expert K / V");
        const uint32_t kvw = fl.KV * fl.dh;
        if (y.q.rows != fl.H * fl.dh || y.q.cols != fl.Ex || y.gu.rows != 2 * fl.Fx || y.down.cols != fl.Fx ||
            (y.cross ? (y.k.rows != kvw || y.k.cols != kvw) : (y.kv.rows != 2 * kvw || y.kv.cols != fl.Ex)))
            return "expert shape";
    }
    if (!ld.vec(X + "norm.weight", fl.ex_norm) || !flow_f32(ld, "model.action_in_proj.weight", fl.act_in) ||
        !ld.vec("model.action_in_proj.bias", fl.act_in_b) || !ld.mat("model.action_time_mlp_in.weight", fl.t_in) ||
        !ld.vec("model.action_time_mlp_in.bias", fl.t_in_b) || !ld.mat("model.action_time_mlp_out.weight", fl.t_out) ||
        !ld.vec("model.action_time_mlp_out.bias", fl.t_out_b) || !ld.mat("model.action_out_proj.weight", fl.act_out) ||
        !ld.vec("model.action_out_proj.bias", fl.act_out_b))
        return fail("action / time layers");
    std::vector<int64_t> sh;
    if (!ld.values("model.state_proj.weight", fl.state_w, sh) || !ld.values("model.state_proj.bias", fl.state_b, sh) ||
        fl.state_w.size() != QML_CAST(size_t, fl.E) * fl.S || fl.act_in.cols != fl.A || fl.act_out.rows != fl.A || fl.t_in.cols != 2 * fl.Ex)
        return fail("state / action shape");
    auto it = ix.find(P + "text_model.embed_tokens.weight");
    if (it == ix.end() || it->second.shape.size() != 2 || QML_CAST(uint32_t, it->second.shape[1]) != fl.E || (it->second.dtype != "BF16" && it->second.dtype != "F32"))
        return "token embeddings";
    fl.embed = it->second;
    // plans
    const uint32_t T = fl.chunk, Lm = fl.Lmax = k_fv_rows * fl.cams + fl.max_tok + 1, TA = Lm + T, kvw = fl.KV * fl.dh, W3 = 3 * fl.H * fl.dh;
    struct plan_row_t { uint32_t n, k, m; bool f32; qml_tensor_gemm_plan_t ** p; };
    const plan_row_t plans[] = {
        { fl.VD, k_fv_kp, k_fv_np, false, &fl.p_patch }, { 3 * fl.VD, fl.VD, k_fv_np, false, &fl.p_vqkv }, { fl.VD, fl.VD, k_fv_np, false, &fl.p_vproj },
        { fl.VF, fl.VD, k_fv_np, false, &fl.p_vfc1 }, { fl.VD, fl.VF, k_fv_np, false, &fl.p_vfc2 }, { fl.E, fl.conn.cols, k_fv_rows, false, &fl.p_conn },
        { fl.lm[0].qkv.rows, fl.E, Lm, false, &fl.p_qkv }, { fl.E, fl.H * fl.dh, Lm, false, &fl.p_o }, { 2 * fl.F, fl.E, Lm, false, &fl.p_gu },
        { fl.E, fl.F, Lm, false, &fl.p_down }, { fl.H * fl.dh, fl.Ex, T, false, &fl.p_xq }, { 2 * kvw, fl.Ex, T, false, &fl.p_xkv },
        { kvw, kvw, Lm, false, &fl.p_xc }, { fl.Ex, fl.H * fl.dh, T, false, &fl.p_xo }, { 2 * fl.Fx, fl.Ex, T, false, &fl.p_xgu },
        { fl.Ex, fl.Fx, T, false, &fl.p_xdown }, { fl.Ex, fl.A, T, true, &fl.p_ain }, { fl.Ex, 2 * fl.Ex, T, false, &fl.p_tin },
        { fl.Ex, fl.Ex, T, false, &fl.p_tout }, { fl.A, fl.Ex, T, false, &fl.p_aout },
    };
    for (const plan_row_t & r : plans)
        if (!flow_plan(r.n, r.k, r.m, r.f32, r.p))
        {
            missing = "n " + std::to_string(r.n) + " k " + std::to_string(r.k) + " m " + std::to_string(r.m) + (r.f32 ? " fp32" : " f16");
            return "GEMM plans";
        }
    // buffers
    const size_t vt = QML_CAST(size_t, k_fv_np) * std::max(3 * fl.VD, fl.VF);
    bool ok = dalloc(v, QML_CAST(size_t, k_fv_np) * k_fv_kp * 2, &fl.px) && dalloc(v, QML_CAST(size_t, k_fv_np) * fl.VD * 2, &fl.vxh) &&
              dalloc(v, QML_CAST(size_t, k_fv_np) * 3 * fl.VD * 2, &fl.vqkv) && dalloc(v, QML_CAST(size_t, k_fv_np) * 3 * fl.VD * 2, &fl.vah) &&
              dalloc(v, QML_CAST(size_t, k_fv_np) * fl.VF * 2, &fl.vfh) && dalloc(v, QML_CAST(size_t, k_fv_rows) * fl.conn.cols * 2, &fl.shuf) &&
              dalloc(v, QML_CAST(size_t, k_fv_np) * fl.VD * 4, &fl.vres) && dalloc(v, vt * 4, &fl.vt) &&
              dalloc(v, QML_CAST(size_t, k_fv_rows) * fl.E * 4, &fl.img) && dalloc(v, QML_CAST(size_t, 2) * k_fv_np * 4, &fl.vseg) &&
              dalloc(v, QML_CAST(size_t, 2) * Lm * 4, &fl.seg_p) && dalloc(v, QML_CAST(size_t, 2) * TA * 4, &fl.seg_s) &&
              dalloc(v, QML_CAST(size_t, 2) * TA * 4, &fl.seg_c) && dalloc(v, QML_CAST(size_t, Lm) * fl.E * 4, &fl.h) &&
              dalloc(v, QML_CAST(size_t, Lm) * fl.E * 4, &fl.nrm) && dalloc(v, QML_CAST(size_t, Lm) * 2 * fl.F * 4, &fl.big) &&
              dalloc(v, QML_CAST(size_t, Lm) * fl.E * 4, &fl.af) && dalloc(v, QML_CAST(size_t, Lm) * fl.F * 2, &fl.xh) &&
              dalloc(v, QML_CAST(size_t, TA) * W3 * 2, &fl.att) && dalloc(v, QML_CAST(size_t, TA) * W3 * 2, &fl.ao) &&
              dalloc(v, QML_CAST(size_t, T) * fl.Ex * 4, &fl.e) && dalloc(v, QML_CAST(size_t, T) * fl.Ex * 4, &fl.en) &&
              dalloc(v, QML_CAST(size_t, T) * fl.H * fl.dh * 4, &fl.qf) && dalloc(v, QML_CAST(size_t, T) * 2 * kvw * 4, &fl.kvf) &&
              dalloc(v, QML_CAST(size_t, Lm) * kvw * 4, &fl.kc) && dalloc(v, QML_CAST(size_t, Lm) * kvw * 4, &fl.vc) &&
              dalloc(v, QML_CAST(size_t, T) * fl.A * 4, &fl.x) && dalloc(v, QML_CAST(size_t, T) * 2 * fl.Ex * 4, &fl.cat) &&
              dalloc(v, QML_CAST(size_t, T) * fl.Ex * 4, &fl.t1) && dalloc(v, QML_CAST(size_t, T) * fl.Ex * 4, &fl.ones) &&
              dalloc(v, QML_CAST(size_t, T) * fl.A * 4, &fl.vel) && dalloc(v, QML_CAST(size_t, T) * 2 * fl.Fx * 4, &fl.gu) &&
              dalloc(v, QML_CAST(size_t, T) * fl.Fx * 2, &fl.eh);
    fl.k32.assign(fl.L, nullptr), fl.v32.assign(fl.L, nullptr), fl.k16.assign(fl.L, nullptr), fl.v16.assign(fl.L, nullptr);
    for (uint32_t l = 0; l < fl.L && ok; l++)
        ok = dalloc(v, QML_CAST(size_t, Lm) * kvw * 4, &fl.k32[l]) && dalloc(v, QML_CAST(size_t, Lm) * kvw * 4, &fl.v32[l]) &&
             dalloc(v, QML_CAST(size_t, Lm) * kvw * 2, &fl.k16[l]) && dalloc(v, QML_CAST(size_t, Lm) * kvw * 2, &fl.v16[l]);
    if (!ok)
        return "buffers";
    std::vector<int32_t> seg(2 * QML_CAST(size_t, k_fv_np));
    for (uint32_t r = 0; r < k_fv_np; r++)
        seg[r] = 0, seg[k_fv_np + r] = QML_CAST(int32_t, k_fv_np);
    std::vector<float> one(QML_CAST(size_t, T) * fl.Ex, 1.0f);
    if (cudaMemcpy(fl.vseg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(fl.ones, one.data(), one.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return "buffers";
    return nullptr;
}

//------------------------------------------------------------
//Func : flow_free
//  in: fl
// out: none (plans and tokenizer; device buffers are in v->allocs)
//------------------------------------------------------------
void flow_free(flow_t & fl)
{
    for (qml_tensor_gemm_plan_t * p : { fl.p_patch, fl.p_vqkv, fl.p_vproj, fl.p_vfc1, fl.p_vfc2, fl.p_conn, fl.p_qkv, fl.p_o, fl.p_gu, fl.p_down, fl.p_xq,
                                    fl.p_xkv, fl.p_xc, fl.p_xo, fl.p_xgu, fl.p_xdown, fl.p_ain, fl.p_tin, fl.p_tout, fl.p_aout })
        qml_tensor_gemm_plan_destroy(p);
    qml_tokenizer_destroy(fl.tok);
    fl.tok = nullptr;
}

//------------------------------------------------------------
//Func : flow_pixels
//an image as the encoder's patch rows, as lerobot's SmolVLA prepares it: values / 255, resized with padding to 512 x 512 by
//bilinear interpolation (PyTorch align_corners false: source (o + 0.5) * in / out - 0.5, clamped at 0; padding 0 on the left
//and top), x * 2 - 1, rounded to bf16 as the pixels are cast for the bf16 encoder, then f16; row = patch, column = channel,
//y, x within the patch
//  in: rgb, w, h; out (out) — [1024][768] f16
// out: none
//------------------------------------------------------------
void flow_pixels(const uint8_t * rgb, int w, int h, std::vector<__half> & out)
{
    const double ratio = std::max(QML_CAST(double, w) / k_fv_img, QML_CAST(double, h) / k_fv_img);
    const int rw = QML_CAST(int, w / ratio), rh = QML_CAST(int, h / ratio), pw = QML_CAST(int, k_fv_img) - rw, ph = QML_CAST(int, k_fv_img) - rh;
    const float sx = QML_CAST(float, w) / QML_CAST(float, rw), sy = QML_CAST(float, h) / QML_CAST(float, rh);
    std::vector<float> img(QML_CAST(size_t, k_fv_img) * k_fv_img * 3, 0.0f);
    for (int oy = 0; oy < rh; oy++)
    {
        const float fy = std::max((QML_CAST(float, oy) + 0.5f) * sy - 0.5f, 0.0f);
        const int y0 = QML_CAST(int, fy), y1 = y0 + (y0 < h - 1 ? 1 : 0);
        const float ly = fy - QML_CAST(float, y0);
        for (int ox = 0; ox < rw; ox++)
        {
            const float fx = std::max((QML_CAST(float, ox) + 0.5f) * sx - 0.5f, 0.0f);
            const int x0 = QML_CAST(int, fx), x1 = x0 + (x0 < w - 1 ? 1 : 0);
            const float lx = fx - QML_CAST(float, x0);
            for (int c = 0; c < 3; c++)
            {
                auto p = [&](int yy, int xx) { return QML_CAST(float, rgb[(QML_CAST(size_t, yy) * QML_CAST(size_t, w) + QML_CAST(size_t, xx)) * 3 + QML_CAST(size_t, c)]) / 255.0f; };
                const float v = (1.0f - ly) * ((1.0f - lx) * p(y0, x0) + lx * p(y0, x1)) + ly * ((1.0f - lx) * p(y1, x0) + lx * p(y1, x1));
                img[(QML_CAST(size_t, oy + ph) * k_fv_img + QML_CAST(size_t, ox) + QML_CAST(size_t, pw)) * 3 + QML_CAST(size_t, c)] = v;
            }
        }
    }
    out.assign(QML_CAST(size_t, k_fv_np) * k_fv_kp, __float2half(0.0f));
    for (uint32_t py = 0; py < k_fv_grid; py++)
        for (uint32_t px = 0; px < k_fv_grid; px++)
            for (uint32_t c = 0; c < 3; c++)
                for (uint32_t ky = 0; ky < k_fv_patch; ky++)
                    for (uint32_t kx = 0; kx < k_fv_patch; kx++)
                    {
                        const uint32_t y = py * k_fv_patch + ky, x = px * k_fv_patch + kx;
                        const float f = img[(QML_CAST(size_t, y) * k_fv_img + x) * 3 + c] * 2.0f - 1.0f;
                        out[QML_CAST(size_t, py * k_fv_grid + px) * k_fv_kp + c * k_fv_patch * k_fv_patch + ky * k_fv_patch + kx] = __float2half(qml_bf16_round(f));
                    }
}

//------------------------------------------------------------
//Func : flow_vision
//one image to its 64 connector rows (fl.img, fp32 [64][960], before the sqrt(960) scale of the prefix)
//  in: v; fl; px — host patch rows
// out: true when every kernel was queued
//------------------------------------------------------------
bool flow_vision(qml_vla * v, flow_t & fl, const std::vector<__half> & px)
{
    cudaStream_t st = v->st;
    const uint32_t T = k_fv_np, D = fl.VD, F = fl.VF;
    const float eps = 1e-6f;
    float * t = fl.vt;
    bool ok = cudaMemcpyAsync(fl.px, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              qml_tensor_gemm_run(fl.p_patch, fl.px, k_fv_kp, fl.patch_w.p, t, D, T, st) == QML_TENSOR_OK &&
              cudaMemcpyAsync(fl.vres, fl.pos.p, QML_CAST(size_t, T) * D * 4, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
              qml_tensor_res_layernorm(t, D, QML_PTR_CAST(const float *, fl.patch_b.p), nullptr, fl.vres, T, D, QML_PTR_CAST(const float *, fl.vis[0].n1w.p),
                                   QML_PTR_CAST(const float *, fl.vis[0].n1b.p), eps, fl.vxh, st) == QML_TENSOR_OK;
    qml_attention_encoder_t at{};
    at.q = fl.vqkv, at.k = fl.vqkv + D, at.v = fl.vqkv + 2 * D, at.ld = 3 * D, at.T = T, at.H = fl.VH, at.dh = D / fl.VH;
    at.seg0 = fl.vseg, at.seg1 = fl.vseg + T, at.scale = 1.0f / sqrtf(QML_CAST(float, at.dh)), at.out = fl.vah;
    for (uint32_t l = 0; l < fl.VL && ok; l++)
    {
        const vit_layer_t & y = fl.vis[l];
        const bool last = l + 1 == fl.VL;
        const float * nw = last ? QML_PTR_CAST(const float *, fl.post_w.p) : QML_PTR_CAST(const float *, fl.vis[l + 1].n1w.p);
        const float * nb = last ? QML_PTR_CAST(const float *, fl.post_b.p) : QML_PTR_CAST(const float *, fl.vis[l + 1].n1b.p);
        ok = qml_tensor_gemm_run(fl.p_vqkv, fl.vxh, D, y.qkv.p, t, 3 * D, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(t, T, 3 * D, QML_PTR_CAST(const float *, y.qkv_b.p), 0, fl.vqkv, st) == QML_TENSOR_OK && qml_attention_encoder(&at, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_vproj, fl.vah, 3 * D, y.proj.p, t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(t, D, QML_PTR_CAST(const float *, y.proj_b.p), nullptr, fl.vres, T, D, QML_PTR_CAST(const float *, y.n2w.p), QML_PTR_CAST(const float *, y.n2b.p), eps,
                                  fl.vxh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_vfc1, fl.vxh, D, y.fc1.p, t, F, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(t, T, F, QML_PTR_CAST(const float *, y.fc1_b.p), 1, fl.vfh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_vfc2, fl.vfh, F, y.fc2.p, t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(t, D, QML_PTR_CAST(const float *, y.fc2_b.p), nullptr, fl.vres, T, D, nw, nb, eps, fl.vxh, st) == QML_TENSOR_OK;
    }
    // pixel shuffle: output row (h / 4) * 8 + w / 4, column ((h % 4) * 4 + w % 4) * D; for one source row h the 8 groups of
    // 4 neighbouring patches are contiguous
    const uint32_t G = k_fv_grid / k_fv_shuf;
    for (uint32_t hh = 0; hh < k_fv_grid && ok; hh++)
        ok = cudaMemcpy2DAsync(fl.shuf + QML_CAST(size_t, hh / k_fv_shuf) * G * fl.conn.cols + QML_CAST(size_t, hh % k_fv_shuf) * k_fv_shuf * D,
                               QML_CAST(size_t, fl.conn.cols) * 2, fl.vxh + QML_CAST(size_t, hh) * k_fv_grid * D, QML_CAST(size_t, k_fv_shuf) * D * 2,
                               QML_CAST(size_t, k_fv_shuf) * D * 2, G, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
    return ok && qml_tensor_gemm_run(fl.p_conn, fl.shuf, fl.conn.cols, fl.conn.p, fl.img, fl.E, k_fv_rows, st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : flow_tokens
//the instruction's tokens as lerobot gives them to SmolVLA: the text with a newline at its end, no special tokens, at most
//tokenizer_max_length
//  in: fl; instruction; out (out)
// out: true when tokenized
//------------------------------------------------------------
bool flow_tokens(const flow_t & fl, const char * instruction, std::vector<int32_t> & out)
{
    std::string t = instruction ? instruction : "";
    if (t.empty() || t.back() != '\n')
        t += "\n";
    out.assign(t.size() + 8, 0);
    const int32_t n = qml_tokenize(fl.tok, t.data(), t.size(), QML_SRC_USER, 0, out.data(), QML_CAST(int32_t, out.size()));
    if (n <= 0)
        return false;
    out.resize(std::min<size_t>(QML_CAST(size_t, n), fl.max_tok));
    return true;
}

//------------------------------------------------------------
//Func : flow_embed
//token embedding rows times sqrt(E), read from the checkpoint file
//  in: fl; tokens; out (out) — [n][E] fp32
// out: true when read
//------------------------------------------------------------
bool flow_embed(const flow_t & fl, const std::vector<int32_t> & tokens, float * out)
{
    const int fd = open(fl.embed.file.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    const bool bf = fl.embed.dtype == "BF16";
    const size_t es = bf ? 2 : 4, row = QML_CAST(size_t, fl.E) * es, vocab = QML_CAST(size_t, fl.embed.shape[0]);
    const float sc = sqrtf(QML_CAST(float, fl.E));
    std::vector<uint8_t> raw(row);
    bool ok = true;
    for (size_t i = 0; i < tokens.size() && ok; i++)
    {
        ok = tokens[i] >= 0 && QML_CAST(size_t, tokens[i]) < vocab && pread(fd, raw.data(), row, QML_CAST(off_t, fl.embed.off + QML_CAST(uint64_t, tokens[i]) * row)) == QML_CAST(ssize_t, row);
        for (uint32_t c = 0; c < fl.E && ok; c++)
        {
            float f;
            if (bf)
            {
                uint16_t b;
                memcpy(&b, raw.data() + c * 2, 2);
                f = bf16_f32(b);
            }
            else
                memcpy(&f, raw.data() + c * 4, 4);
            out[i * fl.E + c] = f * sc;
        }
    }
    close(fd);
    return ok;
}

//------------------------------------------------------------
//Func : flow_prefix
//the language model over the prefix rows in fl.h (L rows): each layer's K after RoPE and V kept (k32 / v32 / k16 / v16);
//image and instruction rows see each other, the state row (last) sees every row
//  in: v; fl; L
// out: true when every kernel was queued
//------------------------------------------------------------
bool flow_prefix(qml_vla * v, flow_t & fl, uint32_t L)
{
    cudaStream_t st = v->st;
    const uint32_t E = fl.E, W = fl.H * fl.dh, kvw = fl.KV * fl.dh, W3 = 3 * W, Q = fl.lm[0].qkv.rows, G = fl.H / fl.KV;
    std::vector<int32_t> seg(2 * QML_CAST(size_t, L));
    for (uint32_t r = 0; r < L; r++)
        seg[r] = 0, seg[L + r] = QML_CAST(int32_t, r + 1 == L ? L : L - 1);
    bool ok = cudaMemcpyAsync(fl.seg_p, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    cudaStreamSynchronize(st);                               // seg is a host local
    qml_attention_encoder_t at{};
    at.q = fl.att, at.k = fl.att + W, at.v = fl.att + 2 * W, at.ld = W3, at.T = L, at.H = fl.H, at.dh = fl.dh;
    at.seg0 = fl.seg_p, at.seg1 = fl.seg_p + L, at.scale = 1.0f / sqrtf(QML_CAST(float, fl.dh)), at.out = fl.ao;
    for (uint32_t l = 0; l < fl.L && ok; l++)
    {
        const flow_lm_t & y = fl.lm[l];
        const float * kk = fl.big + W, * vv = fl.big + W + kvw;
        ok = qml_tensor_rmsnorm(fl.h, E, L, E, QML_PTR_CAST(const float *, y.n1.p), fl.eps, fl.nrm, E, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_rows_half(fl.nrm, E, L, E, fl.xh, E, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_qkv, fl.xh, E, y.qkv.p, fl.big, Q, L, st) == QML_TENSOR_OK &&
             qml_tensor_heads_rope(fl.big, Q, L, fl.H, 1, fl.dh, 0, k_fv_rope, fl.att, nullptr, W3, st) == QML_TENSOR_OK &&
             qml_tensor_heads_rope(kk, Q, L, fl.KV, G, fl.dh, 0, k_fv_rope, fl.att + W, nullptr, W3, st) == QML_TENSOR_OK &&
             qml_tensor_heads_rope(vv, Q, L, fl.KV, G, fl.dh, 0, 0.0f, fl.att + 2 * W, nullptr, W3, st) == QML_TENSOR_OK &&
             qml_tensor_heads_rope(kk, Q, L, fl.KV, 1, fl.dh, 0, k_fv_rope, fl.k16[l], fl.k32[l], kvw, st) == QML_TENSOR_OK &&
             qml_tensor_heads_rope(vv, Q, L, fl.KV, 1, fl.dh, 0, 0.0f, fl.v16[l], fl.v32[l], kvw, st) == QML_TENSOR_OK && qml_attention_encoder(&at, st) == QML_TENSOR_OK;
        if (!ok || l + 1 == fl.L)
            break;                                           // the last layer's output is not used: only its K / V
        ok = qml_tensor_gemm_run(fl.p_o, fl.ao, W3, y.o.p, fl.af, E, L, st) == QML_TENSOR_OK &&
             qml_tensor_add_rmsnorm(fl.h, E, fl.af, E, L, E, QML_PTR_CAST(const float *, y.n2.p), fl.eps, fl.nrm, E, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_rows_half(fl.nrm, E, L, E, fl.xh, E, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_gu, fl.xh, E, y.gu.p, fl.big, 2 * fl.F, L, st) == QML_TENSOR_OK &&
             qml_tensor_swiglu_rows(fl.big, fl.big + fl.F, L, fl.F, 2 * fl.F, nullptr, 0, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_rows_half(fl.big, 2 * fl.F, L, fl.F, fl.xh, fl.F, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_down, fl.xh, fl.F, y.down.p, fl.af, E, L, st) == QML_TENSOR_OK &&
             qml_tensor_add_rmsnorm(fl.h, E, fl.af, E, L, E, nullptr, fl.eps, nullptr, E, QML_TENSOR_T_F32, st) == QML_TENSOR_OK;
    }
    return ok;
}

//------------------------------------------------------------
//Func : flow_velocity
//one Euler step's velocity: the action expert over the action rows fl.x (chunk x A) at time t, given the prefix's K / V
//  in: v; fl; L — prefix rows; t; temb — host [chunk][Ex] time rows of t; vel (out) — host [chunk][A]
// out: true when computed
//------------------------------------------------------------
bool flow_velocity(qml_vla * v, flow_t & fl, uint32_t L, const std::vector<float> & temb, float * vel)
{
    cudaStream_t st = v->st;
    const uint32_t T = fl.chunk, Ex = fl.Ex, W = fl.H * fl.dh, kvw = fl.KV * fl.dh, W3 = 3 * W, G = fl.H / fl.KV, TA = L + T;
    // action rows with the time: in_proj(x) | time embedding -> mlp_in, SiLU, mlp_out
    bool ok = qml_tensor_gemm_run(fl.p_ain, fl.x, fl.A, fl.act_in.p, fl.cat, 2 * Ex, T, st) == QML_TENSOR_OK &&
              qml_tensor_bias_rows(fl.cat, QML_PTR_CAST(const float *, fl.act_in_b.p), T, Ex, 2 * Ex, st) == QML_TENSOR_OK &&
              cudaMemcpy2DAsync(fl.cat + Ex, QML_CAST(size_t, 2) * Ex * 4, temb.data(), QML_CAST(size_t, Ex) * 4, QML_CAST(size_t, Ex) * 4, T, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              qml_tensor_rows_half(fl.cat, 2 * Ex, T, 2 * Ex, fl.eh, 2 * Ex, st) == QML_TENSOR_OK &&
              qml_tensor_gemm_run(fl.p_tin, fl.eh, 2 * Ex, fl.t_in.p, fl.t1, Ex, T, st) == QML_TENSOR_OK &&
              qml_tensor_bias_rows(fl.t1, QML_PTR_CAST(const float *, fl.t_in_b.p), T, Ex, Ex, st) == QML_TENSOR_OK &&
              qml_tensor_swiglu_rows(fl.t1, fl.ones, T, Ex, Ex, nullptr, 0, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
              qml_tensor_rows_half(fl.t1, Ex, T, Ex, fl.eh, Ex, st) == QML_TENSOR_OK &&
              qml_tensor_gemm_run(fl.p_tout, fl.eh, Ex, fl.t_out.p, fl.e, Ex, T, st) == QML_TENSOR_OK &&
              qml_tensor_bias_rows(fl.e, QML_PTR_CAST(const float *, fl.t_out_b.p), T, Ex, Ex, st) == QML_TENSOR_OK;
    qml_attention_encoder_t at{};
    at.q = fl.att, at.k = fl.att + W, at.v = fl.att + 2 * W, at.ld = W3, at.T = TA, at.H = fl.H, at.dh = fl.dh;
    at.scale = 1.0f / sqrtf(QML_CAST(float, fl.dh)), at.out = fl.ao;
    __half * sq = fl.att + QML_CAST(size_t, L) * W3;                  // the action rows of the attention buffer
    for (uint32_t l = 0; l < fl.L && ok; l++)
    {
        const flow_ex_t & y = fl.ex[l];
        ok = qml_tensor_rmsnorm(fl.e, Ex, T, Ex, QML_PTR_CAST(const float *, y.n1.p), fl.eps, fl.en, Ex, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_rows_half(fl.en, Ex, T, Ex, fl.eh, Ex, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_xq, fl.eh, Ex, y.q.p, fl.qf, W, T, st) == QML_TENSOR_OK;
        if (ok && !y.cross)
        {
            // self attention: the prefix's K (after RoPE) and V, then the action rows' own at positions L ..
            ok = qml_tensor_gemm_run(fl.p_xkv, fl.eh, Ex, y.kv.p, fl.kvf, 2 * kvw, T, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.k32[l], kvw, L, fl.KV, G, fl.dh, 0, 0.0f, fl.att + W, nullptr, W3, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.v32[l], kvw, L, fl.KV, G, fl.dh, 0, 0.0f, fl.att + 2 * W, nullptr, W3, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.qf, W, T, fl.H, 1, fl.dh, QML_CAST(int32_t, L), k_fv_rope, sq, nullptr, W3, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.kvf, 2 * kvw, T, fl.KV, G, fl.dh, QML_CAST(int32_t, L), k_fv_rope, sq + W, nullptr, W3, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.kvf + kvw, 2 * kvw, T, fl.KV, G, fl.dh, 0, 0.0f, sq + 2 * W, nullptr, W3, st) == QML_TENSOR_OK;
            at.seg0 = fl.seg_s, at.seg1 = fl.seg_s + TA;
        }
        else if (ok)
        {
            // cross attention: K / V are the prefix's K (after RoPE) and V through this layer's k, v; Q at positions 0 ..
            ok = qml_tensor_gemm_run(fl.p_xc, fl.k16[l], kvw, y.k.p, fl.kc, kvw, L, st) == QML_TENSOR_OK &&
                 qml_tensor_gemm_run(fl.p_xc, fl.v16[l], kvw, y.v.p, fl.vc, kvw, L, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.kc, kvw, L, fl.KV, G, fl.dh, 0, 0.0f, fl.att + W, nullptr, W3, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.vc, kvw, L, fl.KV, G, fl.dh, 0, 0.0f, fl.att + 2 * W, nullptr, W3, st) == QML_TENSOR_OK &&
                 qml_tensor_heads_rope(fl.qf, W, T, fl.H, 1, fl.dh, 0, k_fv_rope, sq, nullptr, W3, st) == QML_TENSOR_OK;
            at.seg0 = fl.seg_c, at.seg1 = fl.seg_c + TA;
        }
        ok = ok && qml_attention_encoder(&at, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_xo, fl.ao + QML_CAST(size_t, L) * W3, W3, y.o.p, fl.en, Ex, T, st) == QML_TENSOR_OK &&
             qml_tensor_add_rmsnorm(fl.e, Ex, fl.en, Ex, T, Ex, QML_PTR_CAST(const float *, y.n2.p), fl.eps, fl.t1, Ex, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_rows_half(fl.t1, Ex, T, Ex, fl.eh, Ex, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_xgu, fl.eh, Ex, y.gu.p, fl.gu, 2 * fl.Fx, T, st) == QML_TENSOR_OK &&
             qml_tensor_swiglu_rows(fl.gu, fl.gu + fl.Fx, T, fl.Fx, 2 * fl.Fx, nullptr, 0, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_rows_half(fl.gu, 2 * fl.Fx, T, fl.Fx, fl.eh, fl.Fx, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(fl.p_xdown, fl.eh, fl.Fx, y.down.p, fl.en, Ex, T, st) == QML_TENSOR_OK &&
             qml_tensor_add_rmsnorm(fl.e, Ex, fl.en, Ex, T, Ex, nullptr, fl.eps, nullptr, Ex, QML_TENSOR_T_F32, st) == QML_TENSOR_OK;
    }
    ok = ok && qml_tensor_rmsnorm(fl.e, Ex, T, Ex, QML_PTR_CAST(const float *, fl.ex_norm.p), fl.eps, fl.en, Ex, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
         qml_tensor_rows_half(fl.en, Ex, T, Ex, fl.eh, Ex, st) == QML_TENSOR_OK &&
         qml_tensor_gemm_run(fl.p_aout, fl.eh, Ex, fl.act_out.p, fl.vel, fl.A, T, st) == QML_TENSOR_OK &&
         qml_tensor_bias_rows(fl.vel, QML_PTR_CAST(const float *, fl.act_out_b.p), T, fl.A, fl.A, st) == QML_TENSOR_OK &&
         cudaMemcpyAsync(vel, fl.vel, QML_CAST(size_t, T) * fl.A * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess;
    return ok && cudaStreamSynchronize(st) == cudaSuccess;
}

//------------------------------------------------------------
//Func : flow_time_rows
//the sine-cosine embedding of time t (lerobot create_sinusoidal_pos_embedding: periods min * (max / min)^f, f = 0 .. 1 over
//Ex / 2 values, in double, then fp32), the same row for every action row
//  in: fl; t; out (out) — [chunk][Ex]
// out: none
//------------------------------------------------------------
void flow_time_rows(const flow_t & fl, double t, std::vector<float> & out)
{
    const uint32_t half = fl.Ex / 2;
    std::vector<float> row(fl.Ex);
    for (uint32_t i = 0; i < half; i++)
    {
        const double f = half > 1 ? QML_CAST(double, i) / QML_CAST(double, half - 1) : 0.0;
        const double period = QML_CAST(double, fl.min_period) * std::pow(QML_CAST(double, fl.max_period) / QML_CAST(double, fl.min_period), f);
        const double a = 1.0 / period * 2.0 * M_PI * t;
        row[i] = QML_CAST(float, std::sin(a)), row[half + i] = QML_CAST(float, std::cos(a));
    }
    out.resize(QML_CAST(size_t, fl.chunk) * fl.Ex);
    for (uint32_t r = 0; r < fl.chunk; r++)
        memcpy(&out[QML_CAST(size_t, r) * fl.Ex], row.data(), QML_CAST(size_t, fl.Ex) * 4);
}
