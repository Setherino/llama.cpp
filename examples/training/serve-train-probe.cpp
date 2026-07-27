// serve-train-probe.cpp — M7.1 feasibility gate (THROWAWAY diagnostic).
//
// Question: can ONE process hold ONE copy of a model's weights and run BOTH an
// inference/serving decode AND a LoRA training pass off that same copy, WITHOUT
// loading the weights twice?
//
// This tool, in one process:
//   1. loads a model ONCE via common_init_from_params (-m + --lora init.gguf)
//   2. runs a normal inference decode on a short prompt (prints a few tokens)
//   3. calls llama_opt_init(ctx, model, lora_only_filter) and runs ONE
//      llama_opt_epoch on a tiny hardcoded dataset
//   4. at each stage prints host RSS and AMD GTT-used, and prints the L2 norm of
//      the adapter's lora_b tensors (0 before training, >0 after -> proves a step
//      actually ran).
//
// It does NOT save the adapter and does NOT touch any production code / services.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

// internal header: gives us llama_adapter_lora::ab_map so we can measure lora_b L2.
#include "llama-adapter.h"
#include "ggml.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static long read_gtt_used_mb() {
    long best = -1;
    for (int c = 0; c < 8; ++c) {
        char path[256];
        snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/mem_info_gtt_used", c);
        FILE * f = fopen(path, "r");
        if (!f) continue;
        long v = 0;
        if (fscanf(f, "%ld", &v) == 1 && v > best) best = v;
        fclose(f);
    }
    return best < 0 ? -1 : best / (1024 * 1024);
}

static long read_rss_mb() {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { sscanf(line + 6, "%ld", &kb); break; }
    }
    fclose(f);
    return kb < 0 ? -1 : kb / 1024;
}

static void report(const char * stage) {
    fprintf(stderr, "[MEM] %-30s RSS=%8ld MB   GTT_used=%8ld MB\n",
            stage, read_rss_mb(), read_gtt_used_mb());
    fflush(stderr);
}

static double lora_b_l2(llama_adapter_lora * ad) {
    double s = 0.0;
    for (auto & it : ad->ab_map) {
        ggml_tensor * b = it.second.b;
        if (!b) continue;
        const size_t n = ggml_nelements(b);
        std::vector<float> buf(n);
        ggml_backend_tensor_get(b, buf.data(), 0, n * sizeof(float));
        for (size_t i = 0; i < n; i++) s += (double) buf[i] * (double) buf[i];
    }
    return std::sqrt(s);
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
        LOG_ERR("%s: pass an initial adapter with --lora <init.gguf>\n", __func__);
        return 1;
    }

    // Match lora-finetune.cpp's training-safe settings.
    // For LoRA-only training the BASE weights are frozen (not opt params), so a
    // read-only mmap of the base is safe and — critically for the 80B on a box that
    // is also serving — keeps base pages file-backed/reclaimable instead of a 46 GB
    // non-reclaimable malloc that could OOM-kill the live server. Env-gated so the
    // small model can be measured either way. A duplicated weight copy would still
    // show as a large anon-RSS jump, so the copy-count proof is unaffected.
    const char * mmap_env = std::getenv("KRAKAN_PROBE_MMAP");
    params.use_mmap        = (mmap_env && mmap_env[0] == '1'); // default false
    params.cache_type_k    = GGML_TYPE_F32;        // OUT_PROD has no f16 path
    params.cache_type_v    = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; // FA has no backward

    llama_backend_init();
    llama_numa_init(params.numa);

    report("00 before model load");

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) { LOG_ERR("%s: model/ctx load failed\n", __func__); return 1; }
    if (llama_init->lora().empty() || !llama_init->lora()[0].get()) {
        LOG_ERR("%s: init LoRA failed to load\n", __func__); return 1;
    }
    llama_adapter_lora * adapter = llama_init->lora()[0].get();

    report("01 after model+ctx+lora load");
    fprintf(stderr, "[NORM] lora_b L2 (pre-train) = %.6f  (expect 0)\n", lora_b_l2(adapter));

    // ---------- STAGE 2: inference decode on the SAME context ----------
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::string prompt = params.prompt.empty() ? std::string("The capital of France is") : params.prompt;
    std::vector<llama_token> inp = common_tokenize(ctx, prompt, true);
    fprintf(stderr, "[INFER] prompt=\"%s\"  (%zu tokens)\n", prompt.c_str(), inp.size());

    // decode the prompt, then greedily sample a few continuation tokens.
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_get_one(inp.data(), inp.size());
    if (llama_decode(ctx, batch) != 0) { LOG_ERR("%s: prompt decode failed\n", __func__); return 1; }

    const int n_predict = 8;
    int n_past = inp.size();
    std::string out;
    llama_token tok = 0;
    for (int i = 0; i < n_predict; i++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        int best = 0;
        for (int v = 1; v < n_vocab; v++) if (logits[v] > logits[best]) best = v;
        tok = best;
        if (llama_vocab_is_eog(vocab, tok)) break;
        out += common_token_to_piece(ctx, tok);
        llama_batch b1 = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, b1) != 0) { LOG_ERR("%s: gen decode failed\n", __func__); return 1; }
        n_past++;
    }
    fprintf(stderr, "[INFER] generated: \"%s\"\n", out.c_str());
    report("02 after inference decode");

    // ---------- STAGE 3: LoRA training on the SAME model ----------
    // Build a token stream >= n_ctx from a couple of hardcoded pairs, repeated.
    const std::vector<std::string> pairs = {
        "Q: What is 2+2?\nA: 4.\n",
        "Q: Capital of France?\nA: Paris.\n",
        "Q: Color of the sky?\nA: Blue.\n",
    };
    std::vector<llama_token> tokens;
    const int need = (int) llama_n_ctx(ctx);
    while ((int) tokens.size() < need * 2 + 8) {
        for (auto & p : pairs) {
            auto t = common_tokenize(ctx, p, true);
            tokens.insert(tokens.end(), t.begin(), t.end());
        }
    }
    fprintf(stderr, "[TRAIN] token stream = %zu tokens (n_ctx=%d)\n", tokens.size(), need);

    ggml_opt_dataset_t dataset = common_opt_dataset_init(ctx, tokens, llama_n_ctx(ctx) / 2);

    struct llama_opt_params lopt{
        /*n_ctx_train     =*/ 0,
        /*param_filter    =*/ lora_only_param_filter,
        /*param_filter_ud =*/ nullptr,
        /*get_opt_pars    =*/ common_opt_lr_pars,
        /*get_opt_pars_ud =*/ &params.lr,
        /*optimizer_type  =*/ params.optimizer,
    };
    llama_opt_init(ctx, model, lopt);
    report("03 after llama_opt_init");

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval  = ggml_opt_result_init();
    // one epoch. split so at least one train step runs.
    const int64_t ndata = ggml_opt_dataset_ndata(dataset);
    const int64_t idata_split = ndata > 1 ? ndata - 1 : ndata; // keep >=1 for train
    llama_opt_epoch(ctx, dataset, result_train, result_eval, idata_split,
                    ggml_opt_epoch_callback_progress_bar, ggml_opt_epoch_callback_progress_bar);
    fprintf(stderr, "\n");
    report("04 after one llama_opt_epoch");

    double train_loss = 0, train_unc = 0;
    ggml_opt_result_loss(result_train, &train_loss, &train_unc);
    fprintf(stderr, "[TRAIN] train loss = %.6f +/- %.6f\n", train_loss, train_unc);
    fprintf(stderr, "[NORM] lora_b L2 (post-train) = %.6f  (expect > 0)\n", lora_b_l2(adapter));

    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);

    report("05 end (before free)");
    llama_backend_free();
    return 0;
}
