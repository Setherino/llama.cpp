// server-train.cpp — see server-train.h for the design/threading contract.

#include "server-train.h"

#include "log.h"

// internal header: gives us llama_adapter_lora::ab_map so we can measure lora_b L2
// (same approach as examples/training/serve-train-probe.cpp).
#include "llama-adapter.h"
#include "ggml.h"

#include <cmath>
#include <cstring>
#include <fstream>

#define TRN_INF(fmt, ...) LOG_INF("train %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define TRN_WRN(fmt, ...) LOG_WRN("train %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define TRN_ERR(fmt, ...) LOG_ERR("train %12.*s: " fmt, 12, __func__, __VA_ARGS__)

static bool lora_only_param_filter(const struct ggml_tensor * tensor, void * /*ud*/) {
    const std::string name = tensor->name;
    auto ends_with = [&](const char * s) {
        const size_t n = strlen(s);
        return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
    };
    return ends_with(".lora_a") || ends_with(".lora_b");
}

server_trainer::server_trainer(llama_model * model, const common_params & base_params, const llama_vocab * vocab)
    : model(model), base_params(base_params), vocab(vocab) {
}

server_trainer::~server_trainer() {
    teardown_run();
}

//
// HTTP-thread entry points (thread-safe)
//

bool server_trainer::request_start(const std::string & jsonl_path,
                                   const std::string & lora_init_path,
                                   int epochs, float lr_value, int n_ctx, int gap_ms, std::string & err) {
    std::lock_guard<std::mutex> lock(mtx);
    if (state == TRAIN_RUNNING || pending_start) {
        err = "a training run is already active";
        return false;
    }
    if (jsonl_path.empty()) {
        err = "jsonl_path is required";
        return false;
    }
    if (lora_init_path.empty()) {
        err = "lora_init_path (initial adapter) is required";
        return false;
    }
    pending_start = true;
    pending_stop  = false;
    // M7.4: reflect the pending run in the published state IMMEDIATELY (under this
    // same lock), so a GET /train/status issued right after POST /train/start never
    // returns a STALE terminal state from a prior run (or the initial "idle"). This
    // is what lets a client reliably poll start->running->done without racing setup.
    state         = TRAIN_RUNNING;
    st_step       = 0;
    st_loss       = 0.0;
    st_lora_b_l2  = 0.0;
    req_jsonl     = jsonl_path;
    req_lora_init = lora_init_path;
    req_epochs    = epochs   > 0 ? epochs   : 2;
    req_lr        = lr_value > 0 ? lr_value : 1e-4f;
    req_n_ctx     = n_ctx    > 0 ? n_ctx    : 512;
    req_step_gap  = gap_ms  >= 0 ? gap_ms   : 300;
    message       = "start requested";
    return true;
}

void server_trainer::request_stop() {
    std::lock_guard<std::mutex> lock(mtx);
    if (state == TRAIN_RUNNING || pending_start) {
        pending_stop = true;
        message = "stop requested";
    }
}

bool server_trainer::request_save(const std::string & path, std::string & err) {
    std::lock_guard<std::mutex> lock(mtx);
    if (!adapter && !pending_start) {
        err = "no adapter to save (start a training run first)";
        return false;
    }
    if (path.empty()) {
        err = "path is required";
        return false;
    }
    pending_save  = true;
    req_save_path = path;
    return true;
}

bool server_trainer::wants_tick() const {
    std::lock_guard<std::mutex> lock(mtx);
    return active.load(std::memory_order_relaxed) || pending_start || pending_stop || pending_save;
}

nlohmann::json server_trainer::status_json() const {
    std::lock_guard<std::mutex> lock(mtx);
    const char * s =
        state == TRAIN_RUNNING ? "running" :
        state == TRAIN_DONE    ? "done"    :
        state == TRAIN_ERROR   ? "error"   : "idle";
    return nlohmann::json{
        {"state",      s},
        {"epoch",      st_epoch},
        {"epochs",     st_epochs},
        {"step",       st_step},
        {"window",     step_in_epoch},
        {"n_windows",  n_windows},
        {"loss",       st_loss},
        {"lora_b_l2",  st_lora_b_l2},
        {"lr",         st_lr},
        {"serve_id",   serve_id.load(std::memory_order_relaxed)},
        {"jsonl",      st_jsonl},
        {"lora_init",  st_lora_init},
        {"last_save",  last_save_path},
        {"message",    message},
    };
}

//
// main-loop-thread work
//

void server_trainer::set_state(train_state s, const std::string & msg) {
    std::lock_guard<std::mutex> lock(mtx);
    state = s;
    message = msg;
}

void server_trainer::maybe_step(bool serving_busy) {
    // 1) consume pending control requests (brief lock, no compute under lock)
    bool do_start = false, do_stop = false, do_save_now = false;
    std::string start_jsonl, start_lora; int start_epochs = 2; float start_lr = 1e-4f; int start_ctx = 512; int start_gap = 300;
    std::string save_path;
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (pending_start) {
            do_start = true; pending_start = false;
            start_jsonl = req_jsonl; start_lora = req_lora_init;
            start_epochs = req_epochs; start_lr = req_lr; start_ctx = req_n_ctx; start_gap = req_step_gap;
        }
        if (pending_stop) { do_stop = true; pending_stop = false; }
        if (pending_save) { do_save_now = true; pending_save = false; save_path = req_save_path; }
    }

    if (do_start) {
        step_gap_ms = start_gap;
        std::string err;
        if (!setup_run(start_jsonl, start_lora, start_epochs, start_lr, start_ctx, err)) {
            TRN_ERR("setup failed: %s\n", err.c_str());
            set_state(TRAIN_ERROR, "setup failed: " + err);
            teardown_run();
        } else {
            active.store(true, std::memory_order_relaxed);
            set_state(TRAIN_RUNNING, "training");
            TRN_INF("training started: jsonl=%s epochs=%d lr=%.2e n_ctx=%d windows=%lld\n",
                    start_jsonl.c_str(), start_epochs, (double) start_lr, start_ctx, (long long) n_windows);
        }
    }

    if (do_stop && active.load(std::memory_order_relaxed)) {
        active.store(false, std::memory_order_relaxed);
        set_state(TRAIN_DONE, "stopped by request");
        TRN_INF("%s", "training stopped by request\n");
    }

    // 2) if running, maybe run ONE training window. When a serving request is in
    // flight, yield the backend: run a step only after serving has had step_gap_ms
    // of wall-clock to itself since the last step. When serving is idle, train at
    // full speed. This bounds the serving-latency hit to ~one training step.
    if (active.load(std::memory_order_relaxed)) {
        bool run_step = true;
        if (serving_busy && step_gap_ms > 0) {
            const int64_t now = ggml_time_ms();
            run_step = (now - last_step_end_ms) >= step_gap_ms;
        }
        if (run_step) {
            do_step();
            last_step_end_ms = ggml_time_ms();
        }
    }

    // 3) save if requested (after any step so it captures the latest weights)
    if (do_save_now) {
        do_save(save_path);
    }
}

bool server_trainer::setup_run(const std::string & jsonl_path, const std::string & lora_init_path,
                               int epochs, float lr_value, int n_ctx, std::string & err) {
    // build a training-safe context on the SAME model (one weight copy).
    n_ctx_train = n_ctx;
    llama_context_params cparams = common_context_params_to_llama(base_params);
    cparams.n_ctx           = n_ctx_train;
    cparams.n_batch         = n_ctx_train;
    cparams.n_ubatch        = n_ctx_train;   // one window == one optimizer step
    cparams.n_seq_max       = 1;
    cparams.n_outputs_max   = n_ctx_train;   // training needs logits for EVERY token
                                             // (server default is tiny -> would assert)
    cparams.type_k          = GGML_TYPE_F32; // OUT_PROD has no f16 path
    cparams.type_v          = GGML_TYPE_F32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; // FA has no backward
    cparams.embeddings      = false;
    cparams.offload_kqv     = true;

    ctx_train = llama_init_from_model(model, cparams);
    if (!ctx_train) { err = "failed to create training context"; return false; }

    // load the initial adapter and apply it to the TRAINING context at scale 1.
    // the serving context never applies it, so serving stays at base (scale 0).
    adapter = llama_adapter_lora_init(model, lora_init_path.c_str());
    if (!adapter) { err = "failed to load init adapter " + lora_init_path; return false; }
    {
        llama_adapter_lora * ads[1] = { adapter };
        float scales[1] = { 1.0f };
        llama_set_adapters_lora(ctx_train, ads, 1, scales);
    }

    // learning-rate schedule
    lr = lr_opt{};
    lr.lr0    = lr_value;
    lr.epochs = (unsigned) epochs;
    lr.init();

    // opt_init: freeze base, expose only the adapter's lora_a/lora_b as trainables.
    struct llama_opt_params lopt{};
    lopt.n_ctx_train     = 0;
    lopt.param_filter    = lora_only_param_filter;
    lopt.param_filter_ud = nullptr;
    lopt.get_opt_pars    = common_opt_lr_pars;
    lopt.get_opt_pars_ud = &lr;
    lopt.optimizer_type  = base_params.optimizer;
    llama_opt_init(ctx_train, model, lopt);

    // dataset from the jsonl
    if (!load_tokens_from_jsonl(jsonl_path, err)) { return false; }
    dataset   = common_opt_dataset_init(ctx_train, tokens, n_ctx_train / 2);
    n_windows = ggml_opt_dataset_ndata(dataset);
    if (n_windows < 1) { err = "dataset produced no training windows"; return false; }
    result = ggml_opt_result_init();

    step_in_epoch = 0;
    lr.epoch = 0;

    {
        std::lock_guard<std::mutex> lock(mtx);
        st_epoch = 0; st_epochs = (unsigned) epochs; st_step = 0;
        st_loss = 0.0; st_lr = lr.get_lr(); st_jsonl = jsonl_path; st_lora_init = lora_init_path;
        st_lora_b_l2 = compute_lora_b_l2(); // 0 before training
    }
    return true;
}

void server_trainer::do_step() {
    lr.epoch = st_epoch; // used by common_opt_lr_pars via get_opt_pars_ud
    const int64_t idata = step_in_epoch;

    ggml_opt_result_reset(result); // per-step loss
    llama_opt_epoch_single(ctx_train, dataset, result, idata);

    double loss = 0.0, unc = 0.0;
    ggml_opt_result_loss(result, &loss, &unc);

    step_in_epoch++;
    long   step_now  = 0;
    unsigned ep_now  = st_epoch;
    bool   finished  = false;
    if (step_in_epoch >= n_windows) {
        step_in_epoch = 0;
        ep_now++;
        if (ep_now >= (unsigned) lr.epochs) { finished = true; }
    }

    const double l2 = compute_lora_b_l2();

    {
        std::lock_guard<std::mutex> lock(mtx);
        st_step++;
        step_now  = st_step;
        st_loss   = loss;
        st_lora_b_l2 = l2;
        st_epoch  = ep_now;
        st_lr     = lr.get_lr();
        if (finished) {
            state  = TRAIN_DONE;
            message = "completed";
        }
    }

    if (finished) {
        active.store(false, std::memory_order_relaxed);
        TRN_INF("training complete after %ld steps, final loss=%.6f lora_b_l2=%.6f\n",
                step_now, loss, l2);
    } else if (step_now % 8 == 0) {
        TRN_INF("step %ld epoch %u/%u loss=%.6f lora_b_l2=%.6f\n",
                step_now, ep_now, (unsigned) lr.epochs, loss, l2);
    }
}

void server_trainer::do_save(const std::string & path) {
    if (!adapter) {
        set_state(state, "save failed: no adapter");
        return;
    }
    const bool ok = llama_adapter_lora_save(adapter, path.c_str());
    std::lock_guard<std::mutex> lock(mtx);
    if (ok) {
        last_save_path = path;
        message = "saved adapter to " + path;
        TRN_INF("saved adapter to %s\n", path.c_str());
    } else {
        message = "save failed: " + path;
        TRN_ERR("failed to save adapter to %s\n", path.c_str());
    }
}

double server_trainer::compute_lora_b_l2() const {
    if (!adapter) return 0.0;
    double s = 0.0;
    for (auto & it : adapter->ab_map) {
        ggml_tensor * b = it.second.b;
        if (!b) continue;
        const size_t n = ggml_nelements(b);
        std::vector<float> buf(n);
        ggml_backend_tensor_get(b, buf.data(), 0, n * sizeof(float));
        for (size_t i = 0; i < n; i++) s += (double) buf[i] * (double) buf[i];
    }
    return std::sqrt(s);
}

bool server_trainer::load_tokens_from_jsonl(const std::string & path, std::string & err) {
    tokens.clear();
    std::ifstream in(path);
    if (!in) { err = "cannot open jsonl " + path; return false; }
    std::string line;
    int n_pairs = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::string text;
        try {
            auto j = nlohmann::json::parse(line);
            text = j.value("prompt", std::string("")) + j.value("completion", std::string(""));
        } catch (const std::exception & e) {
            TRN_WRN("bad JSONL line skipped: %s\n", e.what());
            continue;
        }
        if (text.empty()) continue;
        auto t = common_tokenize(ctx_train, text, true);
        tokens.insert(tokens.end(), t.begin(), t.end());
        n_pairs++;
    }
    if (tokens.empty()) { err = "no usable tokens in " + path; return false; }

    // dataset windows need >= n_ctx tokens; repeat the corpus until we have a
    // comfortable multiple so at least a couple of windows exist.
    const size_t want = (size_t) n_ctx_train * 2 + 8;
    if (tokens.size() < want) {
        std::vector<llama_token> base = tokens;
        while (tokens.size() < want) {
            tokens.insert(tokens.end(), base.begin(), base.end());
        }
    }
    TRN_INF("loaded %d pairs, %zu tokens (n_ctx=%d) from %s\n",
            n_pairs, tokens.size(), n_ctx_train, path.c_str());
    return true;
}

void server_trainer::teardown_run() {
    if (dataset) { ggml_opt_dataset_free(dataset); dataset = nullptr; }
    if (result)  { ggml_opt_result_free(result);   result  = nullptr; }
    if (adapter) { llama_adapter_lora_free(adapter); adapter = nullptr; }
    if (ctx_train) { llama_free(ctx_train); ctx_train = nullptr; }
    tokens.clear();
    n_windows = 0;
    step_in_epoch = 0;
    active.store(false, std::memory_order_relaxed);
}
