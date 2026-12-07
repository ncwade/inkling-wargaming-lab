# Phase 0 Implementation & Gate A Benchmark Results (`inkling-2-mini`)

This report records the complete verification and Gate A benchmark scorecard for **Phase 0** of [`docs/inkling-customization-plan.md`](inkling-customization-plan.md), executed on **2026-11-28** against `thinkingmachines/Inkling-2-Mini` (`UD-Q8_K_XL` + `DFlash2-Draft-Q8_0`, `--parallel 3 --ctx-size 262144`) on `tycho` via Tailscale Aperture (`https://<tailscale-aperture-host>`).

---

## 1. Phase 0 Changes Implemented & Verified

1. **Explicit non-thinking request hygiene ([`routing.rs`](../crates/harness/src/assistant/routing.rs)):** `ProviderKind::OpenAiCompat` now sends `"reasoning_effort": "none"` when `ThinkingEffort::Off` (preserving `"low"`/`"medium"`/`"high"` otherwise and leaving `ProviderKind::Ollama` `think` handling intact).
2. **Adaptive XO observation-budget compaction ([`xo.rs`](../crates/harness/src/assistant/xo.rs)):** Added `compact_consultations_for_observation_budget`, triggered in `AssistantApi::run_xo` when embedded child reports cause `ResourceExhausted` or limit XO to `< 20` observations with `omitted > 0`. Preserves existing small-snapshot contract tests in [`tests/assistant.rs`](../crates/harness/tests/assistant.rs).
3. **Compact duplicate non-proposal topic merge ([`assessments.rs`](../crates/harness/src/assistant/assessments.rs)):** For manual/consultation briefings (`!task.monitoring && prose_count == 0 && decision_proposal.is_none()`), duplicate topics merge `entity_ids` (up to `20`) and retain the higher urgency instead of consuming multiple `MAX_ITEMS = 3` slots.
4. **Unit-targeted & overlapping `DIRECTIVE` deduplication ([`orders.rs`](../crates/harness/src/workspace/orders.rs), [`order_drafts.rs`](../crates/harness/src/assistant/order_drafts.rs), [`xo.rs`](../crates/harness/src/assistant/xo.rs), [`assistant.rs`](../crates/harness/src/assistant.rs)):**
   - Added unit-targeted `DIRECTIVE` dedup keys (`directive:unit:<target_unit_id>`), Jaccard/subset title-overlap detection (`directives_overlap`), bounded expanded `consultation_drafts` (`target_unit_id` + `body_excerpt <= 160` B within `1024` B), and an XO `<= 3` `DIRECTIVE` cap when prior child drafts exist.
5. **Per-role `system_addon` role lanes ([`specialist-models.tycho-parallel3.json`](../config/specialist-models.tycho-parallel3.json), [`specialist-models.aperture.json`](../config/specialist-models.aperture.json)):** Added domain-scoped instructions for `xo` and `g1`–`g6` (aligned `xo.thinking_effort` to `"low"`).
6. **Test suite verification:** `cargo fmt --all --check`, `cargo test --workspace --locked` (`84` `wargame-harness` unit tests + all integration suites including [`tests/assistant.rs`](../crates/harness/tests/assistant.rs)), and `npm --prefix web test` (`146/146`) all passed.

---

## 2. Gate A Scorecard Summary

| Gate A Metric | Target Threshold | Pre-Phase-0 Baseline (`tycho` idle `low`) | Phase 0 `idle-low` | Phase 0 `idle-off` (`"none"`) | Phase 0 `dxvk-low` (Live Sea Power) | Gate A Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Live 4-Task Completion** | `4/4` XO, `7/7` child | `4/4` XO, `7/7` child | **`4/4` XO, `7/7` child** | `4/4` XO, `7/7` child | **`3/4` XO (`hos_combat_brief` timeout @ `300.0s`), `7/7` child** | **FAIL (under DXVK)** |
| **`m4_heldout_eval` (`eval_count <= 768`)** | `12/12` (`8/8` recall), `<= 120s` | n/a (Ollama only) | **`12/12` (`8/8` recall)** (`14.1s–21.9s`, `271–470` tok) | `10/12` (`7/8` recall; 2 truncated @ `768`) | n/a | **PASS (`low`) / FAIL (`off`)** |
| **`quality_eval` (`eval_count <= 768`)** | `23/23` | n/a (Ollama only) | **`21/23`** (`2` truncated @ `768` tok) | `19/23` (`4` truncated @ `768` tok) | n/a | **FAIL** |
| **`hos_combat_brief` XO Obs & Entities** | `obs > 0`, `>= 15/20` G2/G3, `>= 4` XO IDs | `obs=4/107`, `xoEnt=0`, `childEnt=20` | `obs=10/107`, `xoEnt=1`, **`childEnt=0/20`** | `obs=13/107`, `xoEnt=0`, `childEnt=0/20` | `obs=10/107`, `xoEnt=0` (XO timed out), `childEnt=20` | **MIXED (Obs PASS; Recall FAIL idle)** |
| **`sp_p3_brief` Duplicate Topics** | `0%` duplicate non-proposal topics | duplicate `CONTACT_INFORMATION_GAP` risk | **`0%`** | **`0%`** | **`0%`** | **PASS** |
| **`sp_p1_orders` Order Consolidation** | `<= 3` distinct non-overlapping orders | `6` orders (G2+XO pairs) | **`2` consolidated orders (`0%` dup)** | **`2` consolidated orders (`0%` dup)** | **`2` consolidated orders (`0%` dup)** | **PASS** |
| **Live DXVK Co-Residency Latency** | XO **p50 `<= 45s`, p95 `<= 75s`**; Child **p95 `<= 30s`** | Idle: `49.4s–125.1s` (DXVK paused `288.8s` pre-fix) | Idle XO `p50=71.8s`, `p95=141.9s`; Child `p95=96.7s` | Idle XO `p50=103.7s`, `p95=171.0s`; Child `p95=108.3s` | **XO `p50=183.9s`, `p95=300.0s`; Child `p95=227.6s`** | **FAIL** |

---

## 3. Detailed Suite Observations

### A1 — 4-Task Real Role Evaluation (`idle-low` vs. `idle-off`)
Raw outputs: [`results-idle-low.json`](../var/phase0-gate-a-20261128/results-idle-low.json), [`results-idle-off.json`](../var/phase0-gate-a-20261128/results-idle-off.json).

- **Phase 0 wins clearly verified:**
  - `sp_p1_orders` dropped from `6` orders to **`2` clean non-overlapping `DIRECTIVE`s** (`"Classify unknown contacts"`, `"Verify hostiles, protect neutrals"`) under `idle-low` (`58.9s` vs `82.1s` baseline).
  - `hos_combat_brief` XO `includedObservations` increased from `4/107` to **`10/107` (`idle-low`) / `13/107` (`idle-off`)** via `compact_consultations_for_observation_budget`.
  - `sp_p3_brief` had `0` duplicate non-proposal topics across every run, and `sp_p1_brief` dropped from `49.4s` to `36.8s` (`xoEnt=5`, `childEnt=9`).
- **Why `low` beat `off` (`"reasoning_effort": "none"`):**
  - Probing `tycho` `llama-server b12818` directly showed `"reasoning_effort": "none"` reduces reasoning on trivial prompts (`263` completion tokens vs `668` omitted, while `chat_template_kwargs` and `reasoning_budget: 0` had no effect), **but does not disable `<|thought|>`** and underperforms `"low"` on full harness prompts (`idle-off` XO `p50=103.7s` vs `71.8s`; G2 HoS `1616` completion tokens in `108.3s` vs `1416` in `96.7s`).
- **Remaining dense-capture deficit (`hos_combat_brief`):**
  - On `idle-low` and `idle-off`, `G2`, `G3`, and `G4` converged on scope-wide topics (`COVERAGE_LIMIT`, `ACTIVITY_INFORMATION_GAP`, `RESOURCE_INFORMATION_GAP`) with `0` cited entity IDs (`xoEnt=1` on `idle-low`, `0` on `idle-off`).

### A2 — Frozen Regression Suites (`m4_heldout` & `quality_eval`, `max_output_tokens = 768`)
Raw outputs: [`m4-heldout-low/summary.json`](../var/phase0-gate-a-20261128/m4-heldout-low/summary.json), [`quality-eval-low.json`](../var/phase0-gate-a-20261128/quality-eval-low.json), [`m4-heldout-off/summary.json`](../var/phase0-gate-a-20261128/m4-heldout-off/summary.json), [`quality-eval-off.json`](../var/phase0-gate-a-20261128/quality-eval-off.json).

- **`m4_heldout_openai_compat` (`low` / `768`):** **`12/12 PASS` (`8/8` important changed-subject recall, `0` errors)** in `14.1s–21.9s` (`271–470` completion tokens). Under `off`, `2/12` (`municipal-index`, `intake-forms`) hit `eval_count=768` (`done=false`).
- **`staff_quality_openai_compat` (`low` / `768`):** **`21/23 PASS`** (`153–601` completion tokens, `7.8s–28.6s`), with **2 truncations at `eval_count=768`**:
  - `historical_choice_label_is_not_new_authority` (`33.1s`, `eval_count=768`, `done=false`)
  - `human_free_text_requested_choice` (`36.0s`, `eval_count=768`, `done=false`)
  *(Under `off` / `768`, `4/23` truncated at `768` tokens.)*

### A3 — Live Sea Power Proton/DXVK Co-Residency (`dxvk-low`)
Raw output: [`results-dxvk-low.json`](../var/phase0-gate-a-20261128/results-dxvk-low.json). Sea Power mission `missions/Intro/01 Red Sea Breakout 1988.ini` was loaded and paused (`in_mission: true`, `paused: true`), then cleanly stopped (`running: false`) immediately after benchmarking.

- **`tycho` Unified Memory Telemetry:**
  - Idle (`llama-server` loaded): `44 GiB` used / `17 GiB` available (`975 MiB` swap)
  - Sea Power menu: `46 GiB` used / `15 GiB` available (`946 MiB` swap)
  - Sea Power live mission (`paused`): **`56 GiB` used / `5.3 GiB` available (`1.2–1.4 GiB` swap)** (`+12 GiB` pressure; `llama-server` holds `UD-Q8_K_XL` + `--ctx-size 262144`)
  - Post-stop cleanup: `45 GiB` used / `16 GiB` available (`running: false`).
- **Co-Residency Latency Breakdown (`2.6x–3.8x` slowdown vs. `idle-low`):**
  - `sp_p1_brief`: **`140.8s`** (child G2 `88.6s`, `3878+861` tok) — vs `36.8s` idle
  - `sp_p1_orders`: **`151.0s`** (`2` orders, child G2 `106.7s`, `3753+841` tok) — vs `58.9s` idle
  - `sp_p3_brief`: **`216.8s`** (`dup=0`, G2 `88.0s`, G3 `136.2s`) — vs `84.8s` idle
  - `hos_combat_brief`: **`FAILED` (`300.0s` `XO workflow deadline exceeded`)** — G4 finished in `137.9s`, G3 finished in `179.8s` (`20` entities cited), G2 finished in `227.6s` (`1` entity cited), exhausting the 300s workflow budget during XO synthesis.

---

## 4. Gate A Verdict & Next Action

**Gate A Result: `FAIL` (Functional fixes confirmed; Latency, 768-tok `<|thought|>` budget, and dense HoS entity recall require weight customization).**

1. **What Phase 0 permanently fixed:** Duplicate `DIRECTIVE` inflation (`6 -> 2`), duplicate non-proposal XO topics (`0%`), XO observation starvation on `107`-record captures (`4 -> 10/107`), and `12/12` `m4_heldout` completion under `low`.
2. **Why Phase 1 + Phase 2 (`tycho` Local ROCm QLoRA) is needed next:**
   - **Thought compression (`<= 250–350` tok / zero-thought `none` adherence):** Stock `Inkling-2-Mini` burns `500–1416` reasoning tokens per turn under `llama-server` even at `effort=low`, failing `2/23` `quality_eval` cases at `768` tokens and stalling `G2`/`G3`/`XO` for `88–228s` each under DXVK contention.
   - **Co-residency headroom (`UD-Q6_K` / `UD-Q4_K_XL` + `--ctx-size 65536`):** Trimming KV/weights alongside shorter completions directly relieves `tycho`'s `56/62 GiB` in-mission memory pressure.
   - **Reliable entity-grounded G2/G3/XO topic selection:** Eliminates `0/20` scope-wide collapses on dense (`100+` observation) captures.
