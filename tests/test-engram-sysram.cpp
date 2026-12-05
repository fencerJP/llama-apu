#include "llama.h"
#include "llama-arch.h"
#include "llama-cpp.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

static bool is_cpu_sysram_buffer(ggml_backend_buffer_t buf, ggml_backend_dev_t gpu_dev, bool require_non_mapped = false) {
    if (!buf) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return false;
    }
    if (gpu_dev) {
        if (buft == ggml_backend_dev_buffer_type(gpu_dev)) {
            return false;
        }
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
        if (host_buft && buft == host_buft) {
            return false;
        }
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev) {
        return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    }
    // Plain CPU and CPU_Mapped both have dev == nullptr and are host System RAM buffers.
    const char * name = ggml_backend_buft_name(buft);
    if (require_non_mapped && name && std::strcmp(name, "CPU_Mapped") == 0) {
        return false;
    }
    return ggml_backend_buft_is_host(buft) && name && std::strncmp(name, "CPU", 3) == 0;
}

static bool is_gpu_vram_buffer(ggml_backend_buffer_t buf, ggml_backend_dev_t gpu_dev) {
    if (!buf || !gpu_dev) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev == gpu_dev && buft == ggml_backend_dev_buffer_type(gpu_dev);
}

static void zero_tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<uint8_t> zeros(ggml_nbytes(tensor), 0);
    // Give norm weights 1.0f so forward pass produces finite values.
    if (tensor->type == GGML_TYPE_F32 &&
            (strstr(tensor->name, "norm") != nullptr || strstr(tensor->name, "scale") != nullptr)) {
        const int64_t n = ggml_nelements(tensor);
        std::vector<float> ones(n, 0.01f);
        ggml_backend_tensor_set(tensor, ones.data(), 0, ggml_nbytes(tensor));
        return;
    }
    ggml_backend_tensor_set(tensor, zeros.data(), 0, zeros.size());
}

static void add_u32_arr(gguf_context * ctx, const char * key, const std::vector<uint32_t> & vals) {
    gguf_set_arr_data(ctx, key, GGUF_TYPE_UINT32, vals.data(), vals.size());
}

static void add_u64_arr(gguf_context * ctx, const char * key, const std::vector<uint64_t> & vals) {
    gguf_set_arr_data(ctx, key, GGUF_TYPE_UINT64, vals.data(), vals.size());
}

static void add_i32_arr(gguf_context * ctx, const char * key, const std::vector<int32_t> & vals) {
    gguf_set_arr_data(ctx, key, GGUF_TYPE_INT32, vals.data(), vals.size());
}

static bool create_synthetic_deepseek41_gguf(const std::string & path) {
    constexpr uint32_t n_vocab = 256;
    constexpr uint32_t n_embd  = 512;
    constexpr uint32_t n_head  = 8;
    constexpr uint32_t n_ff    = 128;
    constexpr uint32_t n_layer = 6;

    const LLM_KV kv(LLM_ARCH_DEEPSEEK41);
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), kv(LLM_KV_GENERAL_ARCHITECTURE).c_str(), "deepseek41");
    gguf_set_val_str(meta.get(), kv(LLM_KV_TOKENIZER_MODEL).c_str(), "none");

    gguf_set_val_u32(meta.get(), kv(LLM_KV_VOCAB_SIZE).c_str(),                   n_vocab);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_CONTEXT_LENGTH).c_str(),               256);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_EMBEDDING_LENGTH).c_str(),             n_embd);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_BLOCK_COUNT).c_str(),                  n_layer);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_FEED_FORWARD_LENGTH).c_str(),          n_ff);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_HEAD_COUNT).c_str(),         n_head);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(),      1);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_KEY_LENGTH).c_str(),         64);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_VALUE_LENGTH).c_str(),       64);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ROPE_DIMENSION_COUNT).c_str(),         32);
    gguf_set_val_f32(meta.get(), kv(LLM_KV_ROPE_FREQ_BASE).c_str(),               10000.0f);
    gguf_set_val_f32(meta.get(), kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(),  1e-5f);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_Q_LORA_RANK).c_str(),        64);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_SLIDING_WINDOW).c_str(),     64);

    gguf_set_val_u32(meta.get(), kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(),   n_ff);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_EXPERT_COUNT).c_str(),                 2);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_EXPERT_USED_COUNT).c_str(),            2);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_EXPERT_SHARED_COUNT).c_str(),          1);
    gguf_set_val_f32(meta.get(), kv(LLM_KV_EXPERT_WEIGHTS_SCALE).c_str(),         1.0f);
    gguf_set_val_bool(meta.get(), kv(LLM_KV_EXPERT_WEIGHTS_NORM).c_str(),         true);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_EXPERT_GATING_FUNC).c_str(),           4);
    gguf_set_val_f32(meta.get(), kv(LLM_KV_SWIGLU_CLAMP_EXP).c_str(),             10.0f);

    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT).c_str(), 2);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH).c_str(), 32);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(),      32);

    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT).c_str(),     8);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK).c_str(),       32);
    add_u32_arr(meta.get(), kv(LLM_KV_ATTENTION_COMPRESS_RATIOS).c_str(),             { 0, 0, 2, 2, 1, 1 });
    gguf_set_val_f32(meta.get(), kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE).c_str(), 160000.0f);
    add_u32_arr(meta.get(), kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS).c_str(),            { 2, 4 });
    add_u32_arr(meta.get(), kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS).c_str(),       { 2, 4, 5 });
    gguf_set_val_i32(meta.get(), kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER).c_str(), 4);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS).c_str(), 4096);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE).c_str(),   4);

    gguf_set_val_u32(meta.get(), kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(),               4);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS).c_str(), 2);
    gguf_set_val_f32(meta.get(), kv(LLM_KV_HYPER_CONNECTION_EPSILON).c_str(),             1e-6f);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_HASH_LAYER_COUNT).c_str(),                     0);

    add_u32_arr(meta.get(), kv(LLM_KV_PLE_LAYERS).c_str(),          { 1, 3 });
    gguf_set_val_u32(meta.get(), kv(LLM_KV_PLE_NGRAM_SIZE).c_str(),      3);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_PLE_HEADS_PER_NGRAM).c_str(), 2);
    gguf_set_val_u32(meta.get(), kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER).c_str(), 64);
    add_u64_arr(meta.get(), kv(LLM_KV_PLE_LAYER_MULTIPLIERS).c_str(),
            { 76632096046245ull, 4839876093313ull, 35959672319349ull,
              67716810739261ull, 51510806800915ull, 30921347202721ull });
    add_u64_arr(meta.get(), kv(LLM_KV_PLE_HEAD_OFFSETS).c_str(),     { 0, 101, 204, 311, 420, 533, 660, 791 });
    add_u64_arr(meta.get(), kv(LLM_KV_PLE_HEAD_VOCAB_SIZES).c_str(), { 101, 103, 107, 109, 113, 127, 131, 137 });
    gguf_set_val_u32(meta.get(), kv(LLM_KV_ENGRAM_PAD_TOKEN_ID).c_str(), 2);

    std::vector<int32_t> token_map(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        token_map[i] = (int32_t) (i % 61);
    }
    add_i32_arr(meta.get(), kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(), token_map);

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices = devs;

    llama_model_ptr model(llama_model_init_from_user(meta.get(), zero_tensor_data, nullptr, mparams));
    if (!model) {
        std::fprintf(stderr, "failed to create synthetic deepseek41 model\n");
        return false;
    }
    llama_model_save_to_file(model.get(), path.c_str());
    return true;
}

static bool verify_engram_placement(
        const std::string & path,
        llama_load_mode load_mode,
        ggml_backend_dev_t gpu_dev,
        bool override_kv_to_gpu,
        bool run_decode) {
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 99;
    params.load_mode    = load_mode;

    llama_model_tensor_buft_override overrides[2] = {};
    if (override_kv_to_gpu && gpu_dev) {
        overrides[0] = { "^blk\\.1\\.engram_kv\\.weight$", ggml_backend_dev_buffer_type(gpu_dev) };
        overrides[1] = { nullptr, nullptr };
        params.tensor_buft_overrides = overrides;
    }

    llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
    if (!model) {
        std::fprintf(stderr, "FAIL: llama_model_load_from_file failed\n");
        return false;
    }

    if (!model->per_layer_tok_embd || !model->layers[1].engram_kv || !model->layers[1].engram_gate ||
            !model->layers[3].engram_kv || !model->layers[3].engram_gate) {
        std::fprintf(stderr, "FAIL: missing expected Engram tensors\n");
        return false;
    }

    const bool req_cpu_dev = (load_mode == LLAMA_LOAD_MODE_NONE);

    if (!is_cpu_sysram_buffer(model->per_layer_tok_embd->buffer, gpu_dev, req_cpu_dev)) {
        std::fprintf(stderr, "FAIL: per_layer_token_embd is not in CPU System RAM (buft=%s)\n",
                ggml_backend_buft_name(ggml_backend_buffer_get_type(model->per_layer_tok_embd->buffer)));
        return false;
    }
    if (!is_cpu_sysram_buffer(model->layers[1].engram_gate->buffer, gpu_dev, req_cpu_dev) ||
            !is_cpu_sysram_buffer(model->layers[3].engram_kv->buffer, gpu_dev, req_cpu_dev) ||
            !is_cpu_sysram_buffer(model->layers[3].engram_gate->buffer, gpu_dev, req_cpu_dev)) {
        std::fprintf(stderr, "FAIL: non-overridden repeating Engram tensors are not in CPU System RAM\n");
        return false;
    }

    if (override_kv_to_gpu && gpu_dev) {
        if (!is_gpu_vram_buffer(model->layers[1].engram_kv->buffer, gpu_dev)) {
            std::fprintf(stderr, "FAIL: explicit -ot override for blk.1.engram_kv.weight did not land in GPU VRAM\n");
            return false;
        }
    } else {
        if (!is_cpu_sysram_buffer(model->layers[1].engram_kv->buffer, gpu_dev, req_cpu_dev)) {
            std::fprintf(stderr, "FAIL: blk.1.engram_kv.weight is not in CPU System RAM (buft=%s)\n",
                    ggml_backend_buft_name(ggml_backend_buffer_get_type(model->layers[1].engram_kv->buffer)));
            return false;
        }
    }

    if (gpu_dev) {
        if (!is_gpu_vram_buffer(model->layers[0].attn_norm->buffer, gpu_dev)) {
            std::fprintf(stderr, "FAIL: regular layer tensor blk.0.attn_norm.weight did not offload to GPU VRAM\n");
            return false;
        }
    }

    if (run_decode) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx   = 64;
        cparams.n_batch = 16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            std::fprintf(stderr, "FAIL: llama_init_from_model failed\n");
            return false;
        }
        llama_token toks[4] = { 1, 5, 12, 23 };
        llama_batch batch = llama_batch_get_one(toks, 4);
        if (llama_decode(ctx.get(), batch) != 0) {
            std::fprintf(stderr, "FAIL: llama_decode with System RAM Engrams returned non-zero\n");
            return false;
        }
        const float * logits = llama_get_logits_ith(ctx.get(), 3);
        if (!logits || !std::isfinite(logits[0])) {
            std::fprintf(stderr, "FAIL: non-finite logits from Engram forward pass\n");
            return false;
        }
    }

    return true;
}

} // namespace

int main() {
    llama_backend_init();

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / ("test-engram-sysram-" + std::to_string((uint64_t) std::rand()) + ".gguf");

    if (!create_synthetic_deepseek41_gguf(tmp_path.string())) {
        llama_backend_free();
        return EXIT_FAILURE;
    }

    bool ok = true;
    ok = ok && verify_engram_placement(tmp_path.string(), LLAMA_LOAD_MODE_AUTO, gpu_dev, false, true);
    ok = ok && verify_engram_placement(tmp_path.string(), LLAMA_LOAD_MODE_NONE, gpu_dev, false, false);
    if (gpu_dev) {
        ok = ok && verify_engram_placement(tmp_path.string(), LLAMA_LOAD_MODE_NONE, gpu_dev, true, false);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    llama_backend_free();

    if (!ok) {
        return EXIT_FAILURE;
    }
    std::printf("test-engram-sysram: all assertions passed (gpu_dev=%s)\n",
            gpu_dev ? ggml_backend_dev_name(gpu_dev) : "none");
    return EXIT_SUCCESS;
}
