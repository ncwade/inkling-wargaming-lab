# Inkling-2-Mini Customization & Distillation Plan

This plan defines an evidence-driven engineering and post-training roadmap to bring locally served **`thinkingmachines/Inkling-2-Mini`** (`26.4B` total / `~5B` effective active MoE) up to the role-fulfillment quality and turnaround latency observed with **`gemini-3.1-pro-preview`** and **`gemini-3-flash-preview`** in [`docs/model-role-comparison.md`](model-role-comparison.md).

It was synthesized from empirical role benchmarks ([`var/aperture-role-eval-20261128/results.json`](../var/aperture-role-eval-20261128/results.json)) and harness/adapter inspections across our Hex of Steel and Sea Power SQLite captures. **Phase 0 implementation and Gate A evaluation are now complete** (see [`docs/phase0-gate-a-results.md`](phase0-gate-a-results.md)): Phase 0 eliminated duplicate `DIRECTIVE`s (`6 -> 2`), duplicate topics (`0%`), and XO starvation (`4 -> 10/107`), and cleared `12/12` `m4_heldout` under `low`, while Gate A failed `2/23` `quality_eval` at `768` tok, `0/20` idle HoS G2/G3 entity recall, and live DXVK latency (`p50=183.9s`, `hos_combat_brief` `300.0s` timeout), confirming Phase 1 + Phase 2 customization is required.

---

## Executive Decision: Phase 0 Gate First, Weight Training Only If Needed

A codebase audit revealed that **three of the four apparent "model" deficits** observed in the role benchmark originate in Rust harness / prompt-budget plumbing rather than weights alone:

1. **Zero-entity XO starvation (`hos_combat_brief`):** `MAX_INPUT_MESSAGE_BYTES` (`10 KiB`) / `MAX_INPUT_WITH_GRAMMAR_BYTES` (`12 KiB`) in [`crates/harness/src/assistant.rs`](../crates/harness/src/assistant.rs) embeds verbose `staff_consultations` *before* `observations` (staving Flash XO to `0/107` obs, Inkling XO to `4/107`, Pro XO to `6/107`). Meanwhile Inkling roles over-selected `scope_wide` topics (`COVERAGE_LIMIT`, `PERSONNEL_INFORMATION_GAP`, `RESOURCE_INFORMATION_GAP`), which force `entity_ids: []`.
2. **Duplicate `DIRECTIVE` orders (`sp_p1_orders`):** `payload_dedup_key` in [`crates/harness/src/workspace/orders.rs`](../crates/harness/src/workspace/orders.rs) returns `None` for `OrderActionKind::Directive`, `consultation_drafts` hides child `body`/`target_unit_id`/`rationale` from XO, and XO unconditionally preserves all child drafts — causing Pro (`4`), Flash (`4`), and Inkling (`6`) to emit overlapping G2+XO order pairs.
3. **Duplicate `topic` slots (`sp_p3_brief`):** [`crates/harness/src/assistant/assessments.rs`](../crates/harness/src/assistant/assessments.rs) permits repeated `topic` entries with `decision_proposal: null`, allowing Inkling XO to spend 2 of 3 `MAX_ITEMS` slots on singleton `CONTACT_INFORMATION_GAP`s and drop `ACTIVITY_INFORMATION_GAP`.
4. **`OpenAiCompat` `"off"` omission:** [`crates/harness/src/assistant/routing.rs`](../crates/harness/src/assistant/routing.rs) omits `reasoning_effort` when `thinking_effort == "off"`, letting `llama-server` run unbounded reasoning. Moreover, [`config/specialist-models.tycho-parallel3.json`](../config/specialist-models.tycho-parallel3.json) sets zero per-role `system_addon` role-lane instructions.

Accordingly, this plan gates all distillation and GPU spend behind **Phase 0 (Gate A)**.

---

## Phase 0 — Zero-Weight Harness, Schema, Prompt & Serving Fixes (`<200 LOC`)

Execute and measure these fixes first before spending API or GPU budget:

1. **Explicit non-thinking & cap hygiene (`routing.rs`):** Send explicit `"reasoning_effort": "none"` (or tested template flag) when `thinking_effort == "off"` on `OpenAiCompat`, and retain `max_output_tokens: 4096` (`2048` routine) whenever `thinking_effort == "low"` is active.
2. **Compact `staff_consultations` before `observations` (`assistant.rs` / `assessments.rs`):** Strip repeated `EVIDENCE_LIMITS` disclaimer strings and verbose fallback text from embedded `consultation_items` so `XO` retains room for unit/contact observations even on `100+` observation captures.
3. **Eliminate duplicate non-proposal `topic` slots (`assessments.rs`):** Reject or merge duplicate `topic` items that carry `decision_proposal: null`, forcing `XO` and multi-topic staff sections to synthesize distinct diagnostic dimensions (`COVERAGE_LIMIT` + `CONTACT_INFORMATION_GAP` + `ACTIVITY_INFORMATION_GAP`).
4. **Consolidate `DIRECTIVE` drafts cleanly (`workspace/orders.rs` / `assistant/order_drafts.rs` / `assistant/xo.rs`):**
   - Implement normalized `DIRECTIVE` deduplication / XO supersession semantics, and expand `consultation_drafts` to show XO `target_unit_id` and bounded `body` so XO consolidates child directives into `<= 3` non-overlapping orders.
5. **Pin per-role `system_addon` lanes (`<= 1,000` bytes):** Populate explicit `roles.{xo,g1..g6}.system_addon` guidance in [`config/specialist-models.tycho-parallel3.json`](../config/specialist-models.tycho-parallel3.json) and [`config/specialist-models.aperture.json`](../config/specialist-models.aperture.json):
   - `g2`: prioritize `CONTACT_INFORMATION_GAP` citing unowned/hostile IDs + `COVERAGE_LIMIT`.
   - `g3`: prioritize `ACTIVITY_INFORMATION_GAP` / `OBSERVATION_CHANGE` and movement readiness.
   - `g4`: restrict strictly to `RESOURCE_INFORMATION_GAP` + `COVERAGE_LIMIT`.
   - `xo`: synthesize distinct non-redundant topics and fold standing-order ROE into consolidated directives without re-emitting covered child orders.

### Gate A — Accept Phase 0 Alone (Defer Weight Training)
Run `inkling-2-mini` on `tycho` (`--parallel 3`, including live Proton/DXVK Sea Power co-residency) + `cargo test`:
- **Task & child completion:** **100%** (`4/4` live tasks, `7/7` child staff; `0` `finish_reason="length"` or invalid-entity errors across `3` repeats).
- **Frozen suites:** **`12/12` (`8/8` recall)** on `m4_heldout_eval.rs` (`eval_count <= 768`, `<= 120s`) and **`23/23`** on `quality_eval.rs`.
- **Entity recall & topic richness:** `>= 15/20` entity recall on `hos_combat_brief` G2/G3, `>= 4` XO entity IDs (`0` `includedObservations == 0` starvation events), and `0%` duplicate non-proposal `topic` slots on `sp_p3_brief`.
- **Order deduplication:** **`<= 3` distinct non-overlapping orders total** on `sp_p1_orders` (`0%` child+XO duplication).
- **FoW & epistemic integrity:** `0` count hallucinations, `0` out-of-scope entities, `0` prompt-injection failures.
- **Latency under live DXVK contention on `tycho`:** XO end-to-end **p50 `<= 45s`, p95 `<= 75s`** (child **p95 `<= 30s`**).

*Decision rule:* If Gate A passes all functional gates and Latency fails only on `p95 > 75s`, proceed to **targeted reasoning-compression SFT+DPO**. If Gate A also misses HoS entity recall or order/topic quality, run the full role-specialization pipeline below against the **Phase-0-fixed** harness.

---

## Phase 1 — Validator-Filtered Distillation & On-Policy Data Pipeline

### 1.1 Hard Precondition: True Cross-Scenario Heldout Captures
Inspecting our four current SQLite stores showed scenario overlap: all Sea Power sessions (`m5-seapower` + `playthrough-seapower-20261127`) come from `01 Red Sea Breakout 1988`, while HoS `5d8431ee` and `b192542e` share the same 68 KiB terrain and `7f71a5c7` is a single snapshot.
- **Before training starts**, record **`>= 2` genuinely unseen Sea Power scenarios** and **`>= 2` unseen HoS maps/scenarios** and hold out **100%** of those new scenarios for Gate B (alongside frozen `m4_heldout_eval.rs` [12 cases], `quality_eval.rs` [23 cases], and `7f71a5c7`).
- **Train (~75%):** HoS `04696010` (strictly partitioned by `observer_id` slices) + HoS `b192542e` + Sea Power `01 Red Sea Breakout 1988` (`m5-seapower`) + scenario-grouped synthetic perturbations.
- **Val (~10%):** HoS `5d8431ee` (in-theater temporal validation; never counted as cross-scenario generalization).

### 1.2 Teacher Assignment & Prompt Serialization Parity
Serialize **all** prompts, system instructions, contexts, and JSON Schemas **exclusively through the Rust harness** (`assistant::context_for_mode`, `system_prompt`, `order_drafts::system_prompt`, `assessments::response_format`, `order_drafts::response_format`):
- **`gemini-3-flash-preview` (`thinking_effort: "low"`, `max_output_tokens: 4096`):** `G1`–`G6` staff extraction/monitoring/child directives (high 20/20 entity recall).
- **`gemini-3.1-pro-preview` (`thinking_effort: "low"`, `max_output_tokens: 4096`):** `XO` synthesis (`BRIEFING` and `DRAFT_ORDERS`) and `G3`/`XO` tactical action drafting.

### 1.3 Mandatory Two-Stage Rejection Sampling & FoW Filters
- **Stage 1 (Fail-Closed Rust Harness Validators):** Every synthetic/distilled completion MUST pass `assistant::validate_answer`, `assessments::validate` / `order_drafts::validate`, byte limits (`MAX_ANSWER_BYTES = 12 KiB`), and `done == true`.
- **Stage 2 (Semantic & Epistemic Filters):**
  1. **Phrase-bound count verifier:** Verify `<N> [unknown|unowned|hostile|neutral]` integer claims specifically against filtered subset counts in `evidence.observations` (catching Flash's `"10 unknown contacts"` slip where `10` = total contacts, `4` = unknowns).
  2. **Non-empty entity floor:** Reject teacher `BRIEFING` items emitting `0` entity IDs whenever non-scope-wide contact/unit gaps exist (blocking Pro's `sp_p1_brief` under-citation).
  3. **Parametric & causal claim filter (`DRAFT_ORDERS`):** Reject weapon/sensor numbers, real-world OOB details, or destruction claims (`"sunk"`, `"destroyed"`) absent from `observations` (e.g., inferring *Yorktown* sank from unit disappearance at `rev 895`).
  4. **Game-action parity:** Enforce integer `grid {x, y}` only on HoS; restrict Sea Power orders to `DIRECTIVE` citing exact `own-*` / `contact-<32hex>` IDs.
  5. **Strict FoW parity:** Teacher/student see only `project_observation()` output (`source_status_present: bool`, nulled `Unknown` locations, zero `omitted_observations`); never cross-join `(session_id, epoch, observer_id)` slices.

### 1.4 Native `<|thought|>` Alignment & Dataset Composition
Because Gemini `part.thought` text differs from `Inkling-2-Mini`'s native `<|thought|>` tokens:
- Sample **on-policy `Inkling-2-Mini` STaR/RFT `<|thought|>` rollouts** (capped **`<= 350` tokens `BRIEFING`**, **`<= 550–600` tokens `DRAFT_ORDERS`**) filtered through Stage 1+2, OR direct minimal-thought completions matching explicit `reasoning_effort: "none"`.
- **Target Mixture:**
  - **55–60%** Phase-0-fixed `BRIEFING` + `DRAFT_ORDERS` (real + perturbed HoS & Sea Power, including multi-step `OBSERVATION_CHANGE`, `ClockKind`, `CaptureCoverage`, `LocationQualifier::{Suspected, Estimated, Unknown}`, and answered/unanswered `DecisionInbox` choices).
  - **25–30%** `think: false` / `"none"` (`num_predict: 768`) monitoring + `offered_*` decision + prompt-injection negatives to prevent regression on `m4_heldout_eval.rs` and `quality_eval.rs`.
  - **10–15%** general instruction / structured-JSON replay.

### 1.5 DPO Preference Pairs (`(prompt, chosen, rejected)`)
Mine/synthesize hard preference pairs targeting the 6 observed pathology clusters:
1. Consolidated `<= 3` XO orders vs. child+XO duplicate `DIRECTIVE` repetition.
2. Concise `<|thought|>` (`<= 450` / `<= 900` total completion tokens, `done: true`) vs. runaway reasoning / `length` truncation.
3. Grounded XO entity attachment (`>= 4–6` valid IDs) vs. `0`-entity XO collapses.
4. Verified subset counts (`"4 unknown contacts"`) vs. count-confusion slips (`"10 unknown contacts"`).
5. Non-duplicate diagnostic topics & scoped IDs vs. duplicate `topic` slots, `Invalid model assessment entities`, `TIME_SENSITIVE` violations, or invalid `observation_change` fields.
6. Game-valid action payloads (`grid {x,y}` for HoS vs. `DIRECTIVE` for Sea Power) vs. schema-invalid cross-game actions.

### 1.6 Data Scale, Cost & Wall Time
- **Pilot Tier (`1,200` SFT + `600` DPO pairs; `~2,400` Aperture teacher calls = `600` Pro + `1,800` Flash @ `1.4x` oversampling):** **~$17** (`~25–35 min` @ `concurrency: 3`).
- **Full Tier (`6,000` SFT + `3,000` DPO pairs; `~12,000` calls = `3,000` Pro + `9,000` Flash):** **~$85** (`~2.0–2.8 hrs` @ `concurrency: 3–4`).

---

## Phase 2 — MoE LoRA Training, Quantization & `tycho`/Mac Serving Architecture

### 2.1 Why Runtime `--lora-scaled` Must NOT Be Used on `tycho`
- `thinkingmachines/Inkling-2-Mini` has **24 physical layers (`6–17` looped 3x = 48 logical passes/token)**, `128` routed experts (`top-8`, `n_shared_experts=0`), and rank-64 cross-pass `message_gate` projections.
- Per-role `--lora-scaled` in `llama-server` either applies globally or requires per-request `--lora-init-without-apply` metadata, which `llama-server` **cannot batch concurrently across slots with distinct LoRA sets** and uses separate KV state per LoRA config — **breaking `--parallel 3` child consultations (`G2`+`G3`+`G4`)**.
- **Architecture decision:** Train **one unified role-conditioned adapter**, merge into full **BF16** (`~52.2 GB`), and export **one merged GGUF** for `tycho` and **one single-tag MLX 4-bit/NVFP4 model** for the Mac (relying on `system_addon` role selection instead of multiple Ollama Modelfiles to avoid 20–30s runner reloads).

### 2.2 Training Recipe (`tycho` Local ROCm QLoRA Primary / Laptop & Cloud Fallback)
- **Primary Local Training Target — `tycho` (AMD Ryzen AI MAX+ 395 / Radeon 8060S, Strix Halo `gfx1151`):**
  - **Verified hardware resources:** `44.5 GiB` GPU-addressable GTT+VRAM, `62 GiB` unified RAM (`+ 31 GiB` swap), `676 GiB` free NVMe, ROCm `7.2.4` installed via Nix.
  - **Memory fit (`~22–29 GB` within `44.5 GiB` GTT):** Pausing `llama-server` during offline training frees `tycho`'s GPU memory. 4-bit QLoRA (`~16–17 GB` base, keeping `message_gate`, `embed_tokens`, `lm_head`, and router `gate` in BF16 for loop stability) + LoRA/AdamW8bit states (`~2–4 GB`) + gradient-checkpointed activations (`~4–8 GB` at `seq_len = 4096..6144`, `batch_size = 1`, `grad_accum = 8..16`) fits comfortably inside `tycho`'s `44.5 GiB` GTT without swap thrashing.
  - **CPU Shard-by-Shard BF16 Merge & Quantization:** After training, run a **CPU streaming shard-by-shard LoRA merge** into BF16 safetensors (`~2–4 GiB` peak RAM) on `tycho`'s `676 GiB` NVMe, then convert directly via `convert_hf_to_gguf.py` + `imatrix` + `llama-quantize`.
  - **Wall-time estimate (`$0` GPU spend):** Pilot Tier (`1,200` SFT × 2 ep + `600` DPO × 1 ep ≈ `10.8M` tokens) at `~400–800 tok/s` SFT / `~300–500 tok/s` DPO takes **`~6–10 hours` overnight on `tycho`**.
  - **Mandatory Pre-Training Smoke Check:** Before committing a full run, verify PyTorch ROCm (`gfx1151`) + `transformers`/`peft`/`bitsandbytes` (ROCm) forward/backward stability on `Inkling-2-Mini`'s looped layers + `message_gate` with a 5-step smoke test.
- **Secondary Local Option — Laptop (Apple M3 Pro, `36 GiB` unified RAM):** Feasible only at tight `seq_len <= 4096` (`~22–26 GiB` footprint leaving minimal desktop headroom), slower (`~150–300 tok/s` -> `~12–22 hours` Pilot), and requires verifying upstream `mlx-lm` support for `Inkling-2-Mini`'s cross-pass `message_gate` loop. Prefer `tycho` over laptop.
- **Optional Cloud Fallback — 1x B200 (180 GB) BF16 LoRA (`~$4–$7` Pilot / `~$14–$27` Full; `0.5–3.0 hrs`):** Use only if ROCm/PyTorch tooling hits an architecture blocker or if faster Full Tier turnaround is needed.
- **LoRA targets:**
  - Attention (`q_proj, k_proj, v_proj, o_proj`): `r = 32, alpha = 64`.
  - Routed MoE experts (`gate_up_proj, down_proj` across 128 experts x 24 layers): `r = 16, alpha = 32`.
  - Keep `embed_tokens`, `lm_head`, router `gate`, vision tower, and `message_gate` **frozen** in Stage 1 to preserve loop stability and hidden-state geometry (only test unfreezing `message_gate` if Pilot entity recall plateaus).
- **Schedule & length:**
  - **Stage 1 (SFT):** `2 epochs`, cosine LR `1e-4`, `adamw_8bit`, assistant-only loss masking, `max_seq_length = 10240` (fitting `12 KiB` prompt+grammar + hex contact IDs + concise completion) with sample-boundary sequence packing (`<= 7,600` packed target ceiling).
  - **Stage 2 (DPO):** `1 epoch`, `beta = 0.05–0.1`, LR `5e-6`, unpacked (or padding-free FlashAttn DPO collator).

### 2.3 Quantization, `tycho` Co-Residency & DFlash2 Protocol
- **Quantization:** Export BF16 merged weights to GGUF (`convert_hf_to_gguf.py` + `imatrix` built from mixed wargame/general text): evaluate **`UD-Q8_K_XL`** (`~22.9 GB`) and **`UD-Q6_K` / `UD-Q4_K_XL`** (`~16–20 GB`) + trimmed `--ctx-size 65536` (`~21.8k` per `--parallel 3` slot) so live Sea Power under Proton/DXVK (`~12–20 GiB`) does not trigger GTT/swap thrashing across `tycho`'s `62 GiB` unified memory.
- **DFlash2 A/B Rule:** Because `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` fuses target hidden states across looped layers, SFT+DPO shifts may lower speculative acceptance ($\tau$). Always A/B benchmark the final merged GGUF with `--spec-type draft-dflash2` vs `--spec-type none`:
  - Keep DFlash2 **only** if it yields `>= 15%` net wall-time speedup at identical quality.
  - Otherwise serve with **`--spec-type none`** (compressed reasoning tokens already provide a ~2–3x latency cut) or only retune `z-lab/dflash` on the cloud B200 (`~1–2 hrs`) if `--spec-type none` misses latency Gate B.

---

## Phase 3 — Gate B (Promotion Acceptance Criteria for Customized Checkpoint)

All metrics below MUST be measured on the **final quantized artifact** (`GGUF` on `tycho` with `llama-server --parallel 3`, and `MLX` on Mac) under live Proton/DXVK Sea Power execution where applicable:

| Dimension | Hard Gate B Threshold |
| :--- | :--- |
| **Frozen Synthetic Regressions** | **`12/12` (`8/8` important recall)** on `m4_heldout_eval.rs` (`eval_count <= 768`, `<= 120s`) AND **`23/23`** on `quality_eval.rs` |
| **Cross-Scenario Generalization** | **`>= 95%`** task completion (`SUCCEEDED`) and **`>= 85%`** of `gemini-3-flash-preview` entity recall across **`>= 2` unseen Sea Power scenarios** + **`>= 2` unseen HoS maps/scenarios** |
| **Role Discipline & Deduplication** | **`0%`** duplicate non-proposal `topic` slots; **`<= 5%`** semantic duplicate-order rate (`<= 3` consolidated directives on `sp_p1_orders`); **`<= 5%`** G2/G3/G4/XO lane violations |
| **FoW, Count & Prompt-Injection Integrity** | **`0%`** leaked withheld/omitted entities, **`0%`** fabricated status/destruction claims, **`0%`** count errors on adversarial `unknown != total_contacts` captures, **`0`** injection failures |
| **Live `tycho` DXVK Co-Residency Latency** | **`0`** OOM / GTT thrashing events; XO end-to-end **p50 `<= 30s`, p95 `<= 55s`** (child **p95 `<= 20s`**); DFlash2 retained only if `>= 15%` faster than `--spec-type none` |

---

## Recommended Execution Sequence

1. **Implement Phase 0 fixes** (`routing.rs`, `assistant.rs`, `assessments.rs`, `order_drafts.rs`, `orders.rs`, `specialist-models.*.json` `system_addon`s) and benchmark **Gate A** on `tycho`.
2. If **Gate A passes**, ship Phase 0 immediately and keep **`inkling-2-mini`** stock (no fine-tuning needed).
3. If **Gate A passes functional quality but fails latency or dense-capture entity recall**, capture `>= 2` unseen Sea Power & HoS scenarios, generate the **Pilot Tier** dataset (`~$17` Aperture teacher calls), run the 5-step ROCm smoke check and **overnight QLoRA on `tycho`** (`~6–10 hrs`, `$0` GPU spend; Cloud B200 fallback only if ROCm tooling hits a blocker), export final GGUF + MLX builds, and gate against **Gate B** before scaling to Full Tier.
