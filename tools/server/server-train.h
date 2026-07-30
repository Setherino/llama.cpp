#pragma once

// server-train.h — M7.2 interleaved LoRA trainer for the serve+train server.
//
// One process, one llama_model, TWO llama_contexts:
//   * the serving context (owned by server_context_impl) runs client inference;
//   * a training context (owned here) runs LoRA fine-tuning off the SAME frozen
//     weights (KV f32, flash-attn disabled, cparams.optimizing on via opt_init).
// The model weights are shared (one copy) because both contexts point at the same
// llama_model. The ggml backend/GPU queue is NOT safe for concurrent compute from
// two threads, so training runs on the SAME thread as serving: the server main
// loop calls maybe_step() once per iteration, which serves the pending decode
// first and then runs ONE fine-grained training window. Serving traffic never
// applies the adapter (equivalent to scale 0), so in-flight clients are unaffected
// while lora_b is being trained.
//
// Thread-safety contract:
//   * request_start / request_stop / request_save / status_json are called from
//     HTTP handler threads and only touch a mutex-protected control/status block.
//   * maybe_step / is_active run ONLY on the server main loop thread and own all
//     llama/ggml calls (context creation, opt_init, opt step, adapter save, L2).

#include "common.h"
#include "llama.h"
#include "ggml-opt.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

struct server_trainer {
    server_trainer(llama_model * model, const common_params & base_params, const llama_vocab * vocab);
    ~server_trainer();

    // ---- called from HTTP threads (thread-safe) ----

    // begin (or queue) an interleaved training run. returns false + err if a run
    // is already active or pending, or if arguments are invalid.
    bool request_start(const std::string & jsonl_path,
                       const std::string & lora_init_path,
                       int   epochs,
                       float lr,
                       int   n_ctx_train,
                       int   step_gap_ms,
                       float wd,
                       int   max_steps,
                       std::string & err);

    // request the current run to stop after the in-flight step. no-op if idle.
    void request_stop();

    // request the trained adapter be saved to `path` on the next main-loop tick.
    bool request_save(const std::string & path, std::string & err);

    // snapshot of training status (safe to call any time).
    nlohmann::json status_json() const;

    // ---- called ONLY from the server main loop thread ----

    // service pending control requests and, if running, run ONE training window.
    // serving_busy = true means a serving slot is mid-request; when busy the
    // trainer yields, running a step only after giving serving a wall-clock gap
    // (step_gap_ms). When idle it trains at full speed. This keeps serving flowing
    // (bounded added latency) instead of the backend being monopolised by training.
    void maybe_step(bool serving_busy);

    // true while the main loop should keep spinning to make training progress.
    bool is_active() const { return active.load(std::memory_order_relaxed); }

    // true when the main loop should keep ticking: either training is active, or a
    // control request (start/stop/save) is pending and needs servicing. This lets
    // maybe_step() run even when the server is otherwise idle (no serving traffic).
    bool wants_tick() const;

    // ---- M7.4: expose the in-process trained adapter to the SERVE path ----
    // The trainer owns a llama_adapter_lora* (the SAME tensors it updates). The
    // serve context mirrors this pointer into its lora list so the existing
    // per-request-lora + /lora-adapters plumbing can serve it (per-request scale
    // 1.0 = eval; default-scale flip = promote) with NO reload and NO 2nd copy.
    // Call ONLY from the server main-loop thread (adapter is set/cleared there).
    llama_adapter_lora * serve_adapter() const { return adapter; }
    // the serve context stamps back the id it registered this adapter under so
    // /train/status can report it (clients then eval/promote by that id).
    void set_serve_id(int id) { serve_id.store(id, std::memory_order_relaxed); }

private:
    enum train_state { TRAIN_IDLE, TRAIN_RUNNING, TRAIN_DONE, TRAIN_ERROR, TRAIN_DIVERGED };

    // ---- borrowed (owned by server_context_impl) ----
    llama_model *         model = nullptr;
    const common_params & base_params;
    const llama_vocab *   vocab = nullptr;

    // ---- owned training resources (main-loop thread only) ----
    llama_context *       ctx_train = nullptr;
    llama_adapter_lora *  adapter   = nullptr;
    ggml_opt_dataset_t    dataset   = nullptr;
    ggml_opt_result_t     result    = nullptr;
    std::vector<llama_token> tokens;
    lr_opt                lr;               // learning-rate schedule (get_opt_pars_ud)

    int   n_ctx_train  = 512;
    int   step_gap_ms  = 300;       // min wall-clock serving window between steps when busy
    int64_t last_step_end_ms = 0;   // ggml_time_ms() when the last training step finished
    int64_t n_windows  = 0;
    int64_t step_in_epoch = 0;

    // BUG1/BUG4: hard cap on total optimizer steps for the whole run (0 = bounded
    // only by epochs*n_windows). Lets a huge corpus (tens of thousands of windows)
    // finish in a tractable number of steps instead of running for days.
    int64_t max_steps = 0;
    // BUG3: shuffled visit order over [0, n_windows) so each epoch is proper SGD
    // (not a single sequential sweep) and a max_steps subsample stays representative.
    std::vector<int64_t> window_order;
    // BUG3: divergence guard. Abort -> state=diverged if loss is non-finite or the
    // adapter's lora_b L2 blows past this magnitude (a healthy LoRA settles in the
    // single/low-double digits; linear runaway to hundreds/thousands means broken).
    double divergence_l2 = 100.0;

    // active is read by is_active() on the main loop only, but also flipped there.
    std::atomic<bool> active{false};

    // M7.4: index this adapter is registered under in the serve lora list
    // (stamped by the serve context via set_serve_id; -1 = not servable yet).
    std::atomic<int> serve_id{-1};

    // ---- control + status block (guarded by mtx) ----
    mutable std::mutex mtx;
    train_state state = TRAIN_IDLE;
    std::string message;
    // pending control requests set by HTTP threads, consumed by maybe_step()
    bool        pending_start = false;
    bool        pending_stop  = false;
    bool        pending_save  = false;
    std::string req_jsonl;
    std::string req_lora_init;
    int         req_epochs = 2;
    float       req_lr     = 3e-5f;
    int         req_n_ctx  = 512;
    int         req_step_gap = 300;
    float       req_wd     = 0.01f;
    int         req_max_steps = 0;
    std::string req_save_path;
    std::string last_save_path;
    // published status numbers
    unsigned    st_epoch  = 0;
    unsigned    st_epochs = 0;
    long        st_step   = 0;
    double      st_loss   = 0.0;
    double      st_lora_b_l2 = 0.0;
    float       st_lr     = 0.0f;
    std::string st_jsonl;
    std::string st_lora_init;

    // ---- helpers (main-loop thread only) ----
    bool   setup_run(const std::string & jsonl_path, const std::string & lora_init_path,
                     int epochs, float lr_value, int n_ctx, float wd_value, int max_steps_value,
                     std::string & err);
    void   teardown_run();
    void   do_step();
    void   do_save(const std::string & path);
    double compute_lora_b_l2() const;
    bool   load_tokens_from_jsonl(const std::string & path, std::string & err);
    void   set_state(train_state s, const std::string & msg);
};
