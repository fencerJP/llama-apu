#include "models.h"

#include <unordered_map>

// Per-graph cache: tensor lookups are O(1) after one pass, casts are reused.
struct puli_cache {
    std::unordered_map<std::string, ggml_tensor *> by_name;
    std::unordered_map<ggml_tensor *, ggml_tensor *> f32;
};

static ggml_tensor * puli_aux(const puli_cache & cache, const std::string & name) {
    auto it = cache.by_name.find(name);
    return it == cache.by_name.end() ? nullptr : it->second;
}

static ggml_tensor * puli_to_f32(llm_graph_context & g, puli_cache & cache, ggml_tensor * t) {
    if (t->type == GGML_TYPE_F32) {
        return t;
    }
    auto it = cache.f32.find(t);
    if (it != cache.f32.end()) {
        return it->second;
    }
    ggml_tensor * r = ggml_cast(g.ctx0, t, GGML_TYPE_F32);
    cache.f32.emplace(t, r);
    return r;
}

// Apply H512 to every 512-element chunk of the last dim. Requires ne0 % 512 == 0.
static ggml_tensor * puli_hadamard(llm_graph_context & g, puli_cache & cache, ggml_tensor * x) {
    ggml_tensor * h = puli_aux(cache, "puli.hadamard");
    GGML_ASSERT(h != nullptr);

    const int64_t k = x->ne[0];
    GGML_ASSERT(k % 512 == 0);
    const int64_t n = ggml_nelements(x) / k;

    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(g.ctx0, x);
    }
    x = ggml_reshape_2d(g.ctx0, x, 512, k / 512 * n);
    x = ggml_mul_mat(g.ctx0, h, x);
    ggml_mul_mat_set_hint(x, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_2d(g.ctx0, x, k, n);
}

// z = H512 @ (d * x) for the input of a Puli matrix.
static ggml_tensor * puli_act(llm_graph_context & g, puli_cache & cache, ggml_tensor * x, const char * wname) {
    ggml_tensor * d = puli_aux(cache, std::string(wname) + ".d");
    GGML_ASSERT(d != nullptr);

    x = ggml_mul(g.ctx0, x, puli_to_f32(g, cache, d));
    return puli_hadamard(g, cache, x);
}

// Puli matrix-vector: transform input, matmul, then per-row reference scale.
static ggml_tensor * puli_mm(llm_graph_context & g, puli_cache & cache, ggml_tensor * w, ggml_tensor * x) {
    x = puli_act(g, cache, x, w->name);
    ggml_tensor * y = g.build_lora_mm(w, x);
    ggml_tensor * ref = puli_aux(cache, std::string(w->name) + ".ref");
    if (ref != nullptr) {
        y = ggml_mul(g.ctx0, y, puli_to_f32(g, cache, ref));
    }
    return y;
}

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    // Puli: per-input-channel sign and the shared Hadamard matrix for the activation transform.
    create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight.d"), {n_embd}, 0);
    create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight.d"), {n_embd}, 0);
    create_tensor(tn(LLM_TENSOR_PULI_HADAMARD), {512, 512}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);

        // Puli aux tensors: sign per input channel, reference per output row.
        create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight.d",   i), {n_embd},                   0);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight.ref", i), {n_embd_head_k * n_head},    0);
        create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight.d",   i), {n_embd},                   0);
        create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight.d",   i), {n_embd},                   0);
        create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight.d",   i), {n_embd_head_v * n_head},    0);
        create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight.ref", i), {n_embd},                   0);
        create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight.d",   i), {n_embd},                   0);
        create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight.ref", i), {n_embd_head_k * n_head},    0);
        create_tensor(tn(LLM_TENSOR_FFN_GATE,  "weight.d",   i), {n_embd},                   0);
        create_tensor(tn(LLM_TENSOR_FFN_GATE,  "weight.ref", i), {n_ff},                     0);
        create_tensor(tn(LLM_TENSOR_FFN_UP,    "weight.d",   i), {n_embd},                   0);
        create_tensor(tn(LLM_TENSOR_FFN_UP,    "weight.ref", i), {n_ff},                     0);
        create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "weight.d",   i), {n_ff},                     0);
        create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "weight.ref", i), {n_embd},                   0);
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    puli_cache puli;
    for (const auto & [puli_name, puli_tensor] : model.tensors_by_name) {
        puli.by_name.emplace(puli_name, puli_tensor);
    }

    inpL = build_inp_embd(model.tok_embd);
    // Puli embedding rows are stored as (E H) * d: apply H first, then the sign.
    inpL = puli_hadamard(*this, puli, inpL);
    {
        ggml_tensor * d = puli_aux(puli, std::string(model.tok_embd->name) + ".d");
        GGML_ASSERT(d != nullptr);
        inpL = ggml_mul(ctx0, inpL, puli_to_f32(*this, puli, d));
    }
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            ggml_tensor * Qcur = puli_mm(*this, puli, model.layers[il].wq, cur);
            ggml_tensor * Kcur = puli_mm(*this, puli, model.layers[il].wk, cur);
            ggml_tensor * Vcur = puli_mm(*this, puli, model.layers[il].wv, cur);
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = puli_mm(*this, puli, model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = puli_mm(*this, puli, model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        {
            ggml_tensor * gate = puli_mm(*this, puli, model.layers[il].ffn_gate, cur);
            ggml_tensor * up   = puli_mm(*this, puli, model.layers[il].ffn_up,   cur);
            cur = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
            cur = puli_mm(*this, puli, model.layers[il].ffn_down, cur);
        }
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = puli_mm(*this, puli, model.output, cur);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
