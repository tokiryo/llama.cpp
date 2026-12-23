// SPDX-License-Identifier: MIT
// Copyright (c) 2026 bousai-ark contributors
#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#ifdef ARK_POWER_CORE
#include "bousai/power/ark_power_c.h"
#endif

struct ark_power_bridge {
    ark_power_bridge() = default;
    ~ark_power_bridge();

    ark_power_bridge(const ark_power_bridge &) = delete;
    ark_power_bridge & operator=(const ark_power_bridge &) = delete;

    // Initialize from ARK_POWER_PROFILE / ARK_POWER_CONFIG / ARK_IDLE_UNLOAD_S env vars.
    bool init(double cli_idle_unload_s = -1.0);
    void shutdown();

    bool is_enabled() const noexcept {
#ifdef ARK_POWER_CORE
        return handle_ != nullptr;
#else
        return false;
#endif
    }

    // Dynamic idle unload timeout in milliseconds (-1 when disabled).
    int64_t idle_sleep_ms() const;

    // True when MemoryPressure::Critical demands rejecting new completion requests (HTTP 503).
    bool should_reject_new_requests() const;

    // Prefill hook: returns clamped chunk size and populates decision for pacing after decode.
    int32_t begin_prefill_chunk(int32_t requested_n_batch,
                                int32_t remaining_prompt_tok,
                                int32_t total_prompt_tok,
                                bool & need_sync_out);
    void pace_prefill_chunk(double gpu_s, int32_t processed_prompt_tok);

    // Decode hook: called around single-step token generation.
    void begin_decode_step(int32_t max_ctx_len);
    void pace_decode_step(double gpu_s, int32_t generated_tok);

    // Notify on request completion / turn boundary.
    void on_turn_boundary();

    // Thread QoS for compute thread.
    void apply_thread_qos();

    // JSON helpers for /v1/health, /v1/power/status, /v1/power/profile, /v1/power/control
    struct runtime_state {
        bool        loaded               = false;
        bool        busy                 = false;
        bool        dspark_loaded        = false;
        double      idle_s               = 0.0;
        uint32_t    prefix_cache_tokens  = 0;
        uint32_t    checkpoint_count     = 0;
        uint64_t    checkpoint_bytes     = 0;
        std::string model_id;
        uint32_t    ctx_cap              = 0;
    };

    std::string build_health_json(const runtime_state & st) const;
    std::string build_power_status_json(const runtime_state & st) const;
    bool apply_profile(const std::string & profile, std::string & err_out);
    bool apply_control_json(const std::string & body, std::string & err_out);

    // Telemetry snapshot helpers for /v1/engine/load and /v1/engine/unload responses.
    void query_memory_mib(double & gpu_allocated_mib, double & phys_footprint_mib) const;

    double uptime_s() const;

private:
#ifdef ARK_POWER_CORE
    ark_power_handle_t *   handle_ = nullptr;
    ark_prefill_decision_t last_prefill_dec_{};
    ark_decode_decision_t  last_decode_dec_{};
#endif
    int64_t             start_time_ms_ = 0;
    std::atomic<double> last_prefill_tps_{0.0};
    std::atomic<double> last_decode_tps_{0.0};
    volatile int        cancel_flag_ = 0;
};
