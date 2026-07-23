// llama-lora-finetune: train ONLY a LoRA adapter on a frozen base model, entirely
// within llama.cpp/ggml. Requires an initial adapter (see make_init_lora.py) passed
// with --lora; the base weights stay frozen and gradients flow only into the
// ".lora_a"/".lora_b" tensors (incl. MoE experts via GGML_OP_MUL_MAT_ID's backward).
//
// Training data: JSONL of {"prompt":..., "completion":...} at $KRAKAN_TRAIN_JSONL
// (falls back to --prompt). Emits a GGUF LoRA adapter and prints its path as the
// LAST stdout line (KRAKAN_LORA_TRAIN_CMD contract).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool lora_only_param_filter(const struct ggml_tensor * tensor, void * /*ud*/) {
    const std::string name = tensor->name;
    auto ends_with = [&](const char * s) {
        const size_t n = strlen(s);
        return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
    };
    return ends_with(".lora_a") || ends_with(".lora_b");
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.escape = false;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_FINETUNE)) {
        return 1;
    }

    if (params.lora_adapters.empty()) {
        LOG_ERR("%s: this tool trains a LoRA adapter; pass an initial adapter with --lora <init.gguf>\n", __func__);
        return 1;
    }

    if (params.use_mmap) {
        params.use_mmap = false; // need writable-ish tensors / OUT_PROD wants no read-only ptrs
    }
    // OUT_PROD lacks an f16 path -> force f32 KV
    params.cache_type_k = GGML_TYPE_F32;
    params.cache_type_v = GGML_TYPE_F32;
    // Flash attention (FLASH_ATTN_EXT) has no backward pass; training must use the
    // explicit softmax(QK^T)V attention path.
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    // output adapter path
    std::string out_file = params.out_file.empty() ? std::string("lora-trained.gguf") : params.out_file;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model) { LOG_ERR("%s: unable to load model\n", __func__); return 1; }

    if (llama_init->lora().empty() || !llama_init->lora()[0].get()) {
        LOG_ERR("%s: initial LoRA adapter failed to load\n", __func__);
        return 1;
    }
    llama_adapter_lora * adapter = llama_init->lora()[0].get();

    // ---- build training token stream from {prompt, completion} pairs ----
    std::vector<llama_token> tokens;
    const char * jsonl_env = std::getenv("KRAKAN_TRAIN_JSONL");
    std::string jsonl_path = jsonl_env ? jsonl_env : "";
    if (!jsonl_path.empty()) {
        std::ifstream in(jsonl_path);
        if (!in) { LOG_ERR("%s: cannot open KRAKAN_TRAIN_JSONL=%s\n", __func__, jsonl_path.c_str()); return 1; }
        std::string line;
        int n_pairs = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::string text;
            try {
                auto j = nlohmann::json::parse(line);
                text = j.value("prompt", std::string("")) + j.value("completion", std::string(""));
            } catch (const std::exception & e) {
                LOG_ERR("%s: bad JSONL line: %s\n", __func__, e.what());
                continue;
            }
            if (text.empty()) continue;
            auto t = common_tokenize(ctx, text, true);
            tokens.insert(tokens.end(), t.begin(), t.end());
            n_pairs++;
        }
        LOG_INF("%s: loaded %d training pairs, %zu tokens from %s\n", __func__, n_pairs, tokens.size(), jsonl_path.c_str());
    } else {
        tokens = common_tokenize(ctx, params.prompt, true);
        LOG_INF("%s: loaded %zu tokens from --prompt\n", __func__, tokens.size());
    }
    if ((int64_t) tokens.size() < (int64_t) llama_n_ctx(ctx)) {
        LOG_ERR("%s: need at least n_ctx=%d tokens; got %zu. Repeat/enlarge the dataset or lower -c.\n",
                __func__, (int) llama_n_ctx(ctx), tokens.size());
        return 1;
    }

    ggml_opt_dataset_t dataset = common_opt_dataset_init(ctx, tokens, llama_n_ctx(ctx) / 2);

    struct lr_opt & lr = params.lr;
    struct llama_opt_params lopt_params{
        /*n_ctx_train     =*/ 0,
        /*param_filter    =*/ lora_only_param_filter,   // <-- freeze base, train only adapter tensors
        /*param_filter_ud =*/ nullptr,
        /*get_opt_pars    =*/ common_opt_lr_pars,
        /*get_opt_pars_ud =*/ &params.lr,
        /*optimizer_type  =*/ params.optimizer,
    };
    llama_opt_init(ctx, model, lopt_params);

    const int64_t idata_split = ggml_opt_dataset_ndata(dataset) * (1.0f - params.val_split);

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval  = ggml_opt_result_init();

    for (lr.epoch = 0; lr.epoch < lr.epochs; ++lr.epoch) {
        llama_opt_epoch(ctx, dataset, result_train, result_eval, idata_split,
                        ggml_opt_epoch_callback_progress_bar, ggml_opt_epoch_callback_progress_bar);
        fprintf(stderr, "\n");
        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_eval);
    }
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);

    // ---- save trained adapter ----
    if (!llama_adapter_lora_save(adapter, out_file.c_str())) {
        LOG_ERR("%s: failed to save adapter to %s\n", __func__, out_file.c_str());
        return 1;
    }
    LOG_INF("%s: saved trained LoRA adapter to %s\n", __func__, out_file.c_str());

    llama_backend_free();

    // KRAKAN contract: adapter path is the LAST stdout line
    printf("%s\n", out_file.c_str());
    return 0;
}
