// SPDX-License-Identifier: MIT
// Copyright (c) 2026 bousai-ark contributors
#include "ark-power.h"

#include "ggml.h"
#include "log.h"
#include "json.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

using json = common_json;

ark_power_bridge::~ark_power_bridge() {
    shutdown();
}

bool ark_power_bridge::init(double cli_idle_unload_s) {
    start_time_ms_ = ggml_time_ms();
    cancel_flag_ = 0;
#ifdef ARK_POWER_CORE
    if (handle_) {
        return true;
    }
    ark_power_config_t cfg = ark_power_default_config();
    if (const char * p = std::getenv("ARK_POWER_CONFIG"); p && *p) {
        cfg.config_path = p;
    }
    if (const char * p = std::getenv("ARK_POWER_PROFILE"); p && *p) {
        cfg.initial_profile = p;
    }
    double idle_ov = cli_idle_unload_s;
    if (idle_ov < 0.0) {
        if (const char * p = std::getenv("ARK_IDLE_UNLOAD_S"); p && *p) {
            char * end = nullptr;
            const double v = std::strtod(p, &end);
            if (end && end != p && std::isfinite(v) && v >= 0.0) {
                idle_ov = v;
            }
        }
    }
    cfg.idle_unload_override_s = idle_ov;

    char err[512] = {0};
    handle_ = ark_power_create(&cfg, err, sizeof(err));
    if (!handle_) {
        LOG_WRN("ark-power: initialization failed (%s); power pacing disabled\n", err);
        return false;
    }

    ark_power_status_t st{};
    if (ark_power_refresh(handle_, &st) == 0) {
        LOG_INF("ark-power: initialized profile=%s (effective=%s) rec_ws=%.1f MiB\n",
                st.requested_profile,
                st.effective_profile,
                static_cast<double>(st.recommended_working_set_bytes) / (1024.0 * 1024.0));
    }
    return true;
#else
    (void)cli_idle_unload_s;
    return false;
#endif
}

void ark_power_bridge::shutdown() {
    cancel_flag_ = 1;
#ifdef ARK_POWER_CORE
    if (handle_) {
        ark_power_destroy(handle_);
        handle_ = nullptr;
    }
#endif
}

int64_t ark_power_bridge::idle_sleep_ms() const {
#ifdef ARK_POWER_CORE
    if (!handle_) return -1;
    ark_power_status_t st{};
    if (ark_power_refresh(handle_, &st) != 0) return -1;
    if (st.idle_unload_s > 0.0 && std::isfinite(st.idle_unload_s)) {
        return static_cast<int64_t>(st.idle_unload_s * 1000.0);
    }
    return -1;
#else
    return -1;
#endif
}

bool ark_power_bridge::should_reject_new_requests() const {
#ifdef ARK_POWER_CORE
    if (!handle_) return false;
    ark_power_status_t st{};
    if (ark_power_refresh(handle_, &st) != 0) return false;
    return st.reject_new_requests != 0;
#else
    return false;
#endif
}

int32_t ark_power_bridge::begin_prefill_chunk(int32_t requested_n_batch,
                                              int32_t remaining_prompt_tok,
                                              int32_t total_prompt_tok,
                                              bool & need_sync_out) {
    need_sync_out = false;
#ifdef ARK_POWER_CORE
    if (!handle_) return requested_n_batch;
    ark_power_apply_thread_qos(handle_);
    ark_power_begin_prefill_chunk(handle_, remaining_prompt_tok, total_prompt_tok, &last_prefill_dec_);
    if (last_prefill_dec_.pause_inference) {
        (void)ark_power_wait_while_paused(handle_, 1, 0.5, &cancel_flag_);
        ark_power_begin_prefill_chunk(handle_, remaining_prompt_tok, total_prompt_tok, &last_prefill_dec_);
    }
    need_sync_out = (!last_prefill_dec_.bypass_sleep) &&
                    (last_prefill_dec_.pp_duty < 0.999 || last_prefill_dec_.pause_s > 0.0);
    if (need_sync_out && last_prefill_dec_.ubatch > 0 && last_prefill_dec_.ubatch < requested_n_batch) {
        return std::max<int32_t>(1, last_prefill_dec_.ubatch);
    }
    return requested_n_batch;
#else
    (void)remaining_prompt_tok;
    (void)total_prompt_tok;
    return requested_n_batch;
#endif
}

void ark_power_bridge::pace_prefill_chunk(double gpu_s, int32_t processed_prompt_tok) {
#ifdef ARK_POWER_CORE
    if (!handle_ || processed_prompt_tok <= 0) return;
    const int64_t t0 = ggml_time_us();
    ark_power_pace_prefill_chunk(handle_, gpu_s, &last_prefill_dec_, &cancel_flag_);
    const double sleep_s = static_cast<double>(ggml_time_us() - t0) * 1e-6;
    const double wall_s = std::max(1e-6, gpu_s + sleep_s);
    last_prefill_tps_.store(static_cast<double>(processed_prompt_tok) / wall_s, std::memory_order_relaxed);
#else
    (void)gpu_s;
    (void)processed_prompt_tok;
#endif
}

void ark_power_bridge::begin_decode_step(int32_t max_ctx_len) {
#ifdef ARK_POWER_CORE
    if (!handle_) return;
    ark_power_apply_thread_qos(handle_);
    ark_power_begin_decode_step(handle_, max_ctx_len, 0.0f, &last_decode_dec_);
    if (last_decode_dec_.pause_inference) {
        (void)ark_power_wait_while_paused(handle_, 0, 0.5, &cancel_flag_);
        ark_power_begin_decode_step(handle_, max_ctx_len, 0.0f, &last_decode_dec_);
    }
#else
    (void)max_ctx_len;
#endif
}

void ark_power_bridge::pace_decode_step(double gpu_s, int32_t generated_tok) {
#ifdef ARK_POWER_CORE
    if (!handle_ || generated_tok <= 0) return;
    const int64_t t0 = ggml_time_us();
    ark_power_pace_decode_step(handle_, gpu_s, generated_tok, &last_decode_dec_, &cancel_flag_);
    const double sleep_s = static_cast<double>(ggml_time_us() - t0) * 1e-6;
    const double wall_s = std::max(1e-6, gpu_s + sleep_s);
    const double inst_tps = static_cast<double>(generated_tok) / wall_s;
    const double prev = last_decode_tps_.load(std::memory_order_relaxed);
    const double smoothed = (prev > 0.0) ? (0.35 * inst_tps + 0.65 * prev) : inst_tps;
    last_decode_tps_.store(smoothed, std::memory_order_relaxed);
#else
    (void)gpu_s;
    (void)generated_tok;
#endif
}

void ark_power_bridge::on_turn_boundary() {
#ifdef ARK_POWER_CORE
    if (!handle_) return;
    ark_power_on_turn_boundary(handle_);
    ark_power_pacer_reset(handle_);
#endif
}

void ark_power_bridge::apply_thread_qos() {
#ifdef ARK_POWER_CORE
    if (!handle_) return;
    ark_power_apply_thread_qos(handle_);
#endif
}

double ark_power_bridge::uptime_s() const {
    if (start_time_ms_ <= 0) return 0.0;
    return std::max(0.0, static_cast<double>(ggml_time_ms() - start_time_ms_) / 1000.0);
}

std::string ark_power_bridge::build_health_json(const runtime_state & st) const {
    json j = {
        {"status", "ok"},
        {"backend", "llama"},
        {"loaded", st.loaded},
        {"busy", st.busy},
        {"model", st.model_id},
        {"dspark_loaded", st.dspark_loaded},
        {"default_reasoning_effort", "medium"},
        {"uptime_s", uptime_s()},
    };
#ifdef ARK_POWER_CORE
    if (handle_) {
        ark_power_status_t pst{};
        if (ark_power_refresh(handle_, &pst) == 0) {
            j["profile"]         = std::string(pst.effective_profile);
            j["thermal_level"]   = std::string(ark_power_thermal_level_name(pst.thermal_level));
            j["memory_pressure"] = std::string(ark_power_memory_pressure_name(pst.memory_pressure));
            return j.dump();
        }
    }
#endif
    j["profile"]         = "unknown";
    j["thermal_level"]   = "nominal";
    j["memory_pressure"] = "normal";
    return j.dump();
}

std::string ark_power_bridge::build_power_status_json(const runtime_state & st) const {
#ifdef ARK_POWER_CORE
    if (handle_) {
        ark_power_runtime_metrics_t m{};
        m.loaded              = st.loaded ? 1 : 0;
        m.dspark_loaded       = st.dspark_loaded ? 1 : 0;
        m.busy                = st.busy ? 1 : 0;
        m.idle_s              = st.idle_s;
        m.gpu_allocated_bytes = 0; // let power-core query live Metal device allocated size
        m.prefix_cache_tokens = st.prefix_cache_tokens;
        m.checkpoint_count    = st.checkpoint_count;
        m.checkpoint_bytes    = st.checkpoint_bytes;
        m.last_prefill_tps    = last_prefill_tps_.load(std::memory_order_relaxed);
        m.last_decode_tps     = last_decode_tps_.load(std::memory_order_relaxed);

        char * raw = ark_power_status_json(handle_, &m);
        if (raw) {
            std::string out(raw);
            ark_power_free_string(raw);
            return out;
        }
    }
#endif
    return json{{"error", {{"message", "power-core unavailable"}, {"type", "server_error"}}}}.dump();
}

bool ark_power_bridge::apply_profile(const std::string & profile, std::string & err_out) {
#ifdef ARK_POWER_CORE
    if (!handle_) {
        err_out = "power-core unavailable";
        return false;
    }
    if (ark_power_set_profile(handle_, profile.c_str()) != 0) {
        err_out = "unknown power profile: " + profile;
        return false;
    }
    return true;
#else
    (void)profile;
    err_out = "power-core unavailable";
    return false;
#endif
}

bool ark_power_bridge::apply_control_json(const std::string & body, std::string & err_out) {
#ifdef ARK_POWER_CORE
    if (!handle_) {
        err_out = "power-core unavailable";
        return false;
    }
    char err[512] = {0};
    if (ark_power_apply_control_json(handle_, body.c_str(), err, sizeof(err)) != 0) {
        err_out = err;
        return false;
    }
    return true;
#else
    (void)body;
    err_out = "power-core unavailable";
    return false;
#endif
}

void ark_power_bridge::query_memory_mib(double & gpu_allocated_mib, double & phys_footprint_mib) const {
    gpu_allocated_mib = 0.0;
    phys_footprint_mib = 0.0;
#ifdef ARK_POWER_CORE
    if (!handle_) return;
    ark_power_status_t st{};
    if (ark_power_refresh(handle_, &st) == 0) {
        gpu_allocated_mib  = static_cast<double>(st.telemetry.gpu_allocated_bytes) / (1024.0 * 1024.0);
        phys_footprint_mib = static_cast<double>(st.telemetry.phys_footprint_bytes) / (1024.0 * 1024.0);
    }
#endif
}
