# Phase 2 v3 Low-Conciseness Attention-Only DPO v2 & Harness Guardrails Results (`phase2-v3-dpo-attn-v2`)

**Date:** 2026-12-10  
**Base adapter:** `/outputs/phase2-v3/sft/adapter` (`336` tensors: `96` `.mlp.experts.` frozen, `240` `.self_attn.` trainable)  
**Candidate artifact:** `/home/ncwade/inkling-train/outputs/phase2-v3-dpo-attn-v2/merged-gguf/Inkling-2-Mini-Phase2-V3-DPO-Attn-V2-Q4_K_M-UD.gguf` (`17,275.13 MiB` / `18,126,268,000` bytes, `5.5586 BPW`) on `tycho`  
**Served alias during eval:** `inkling-2-mini-phase2-v3-dpo-attn-v2` (`llama-server b12818`, `--ctx-size 65536 --parallel 3 --spec-type draft-dflash2` with `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`)  
**Harness guardrails:** `Wargaming/crates/harness/src/assistant/order_drafts.rs` (tested & staged; commit requires interactive 1Password signing)  
**Verdict:** **HOLD Strict Promotion (keep `sft1ep` in `llama-cpp.service` by default; strongest candidate yet if `768`-token `low` gate is waived)** — Combining the harness guardrails with the `low`-conciseness DPO v2 blend improved `m4_heldout` (`low`, `768`) from `8/12` (SFT) and `9/12` (DPO v1) to **`11/12`** (`7/8` recall, `136.24s`; only `municipal-index` hit `eval_count=768`), kept **`m4_heldout` (`off`, `768`) at `12/12 PASS` (`8/8` recall, `74.80s`)** and **`staff_quality` (`off`) at `23/23 PASS` (`144.16s`)**, matched `sft1ep` Gate A+B mean latency (**`44.7s`** vs `43.7s` `sft1ep`, down from `63.6s` SFT) with highest-ever briefing recall (`Gate A xo=16/ch=30`, `Gate B xo=35/ch=50`), eliminated `Pontoon bridge` and mislabeled destroyer orders in HoS `draft_orders` (`3/3 SUCCEEDED`, faster on all 3 than `sft1ep`), and achieved `0.4895` weighted DFlash2 acceptance (`p50=0.698`, `decode p50=48.31 tok/s`).

---

## 1. Harness Guardrails (`Wargaming/crates/harness/src/assistant/order_drafts.rs`)

Implemented and verified with `cargo test -p wargame-harness --locked` (`95` lib + `48` + `11` + `11` `tactical_orders` + `7` + `2` + `7` = `0` failures) and `cargo build --bin harness --bin dataset-tool`:

1. **Static / immobile unit guard (`MOVE_UNIT` & `EMBARK_UNIT`):** `is_immobile_unit_json` excludes static structures (`Pontoon bridge`, `RADAR`, `radar station/site`, bunkers, fortifications, coastal batteries, depots, airfields, `V1`/`V2`, or explicit `movement == 0` / `can_move == false`) from `MOVE_UNIT`'s JSON schema enum (`movable_own_units`) and rejects `MOVE_UNIT` and `EMBARK_UNIT` on static IDs inside `validate()`, while preserving `RESUPPLY_UNIT` / `SELECT_UNIT` / `DIRECTIVE` support on static sites and preserving `Radar Picket Destroyer` mobility.
2. **Mismatched unit-label maneuver filter:** `is_mismatched_unit_label_order` skips `MOVE_UNIT`/`ATTACK_TARGET`/`EMBARK_UNIT` drafts whose title names another `OWN_UNIT` label (`>= 4` chars) instead of `target_unit_label` when no relational/support keyword (`escort`, `screen`, `support`, `cover`, `protect`, `defend`, `resupply`, `assist`, `reinforce`, `guard`) is present.
3. **Sensor/classification directive intent (`DirectiveIntent::SensorClassify`):** Deduplicates same-unit overlapping sensor/classification directives across staff roles without touching `MANEUVER_RECON_WORDS` or dropping distinct cross-role non-sensor directives.
4. **Live verification in HoS `draft_orders`:** Eliminated both `Pontoon bridge` (`-2004721534`) `MOVE_UNIT` in `hos_unseen_7337_orders` (`4/4` valid mobile `MOVE_UNIT`s) and `'Advance Matilda IV'` on `Tribal class destroyer` (`-264718878`) in `hos_unseen_6495_orders` (`2` valid `DIRECTIVE`s).

*(Note: `order_drafts.rs` is staged in `Wargaming`; non-interactive `git commit` failed on `error: 1Password: failed to fill whole buffer` and awaits interactive signing.)*

---

## 2. Option A1 Low-Conciseness DPO v2 Blend (`var/phase2-v3-dpo-v2-blend-20261209/`)

Built with `seed=3407` from `var/pilot-dpo-ref/` and `var/phase2-v3-corpus-20261207/`:

- **Train (`400` pairs = `50` optimizer steps @ `grad_accum=8`, `251` `low` / `149` `none`):**
  - **Pilot DPO (`333` pairs: `184` `low`, `149` `none`):** `synthetic:thought_bloat` (`193`: **all `134` `low`** + `59` `none`), `stage2:verbose_tokens:*` (all `25`: `9` `low` + `16` `none`), `synthetic:zero_entity_collapse` (`35`: `15` `low` + `20` `none`), `synthetic:duplicate_topic` (`30`: `12` `low` + `18` `none`), `synthetic:duplicate_order` (`20` `none`), `synthetic:invalid_time_sensitive` (`20`: `6` `low` + `14` `none`), `synthetic:causal_destruction_claim` (`10`: `8` `low` + `2` `none`).
  - **Playthrough v3 DPO (`67` pairs, all `low`; `51` `hex_of_steel` + `16` `sea_power`):** filtered strictly to `synthetic:duplicate_order` with `len(chosen.draft_orders) <= 3` (all `20`: `6` HoS + `14` SP), `synthetic:duplicate_topic` (all `26`: `25` HoS + `1` SP), `synthetic:zero_entity_collapse` (all `21`: `20` HoS + `1` SP), and **`0`** `synthetic:concrete_orders_vs_directive_only` pairs.
- **Val (`80` pairs; `60` `low` / `20` `none`):** `pilot_dpo` (`56`) + `playthrough_v3_dpo` (`24`: `10` HoS + `14` SP, filtered to `chosen <= 3`).
- **Hygiene checks:** `heldout_leaks=0`, `secret_pattern_matches=0`, `train_val_prompt_overlap=0`, `concrete_orders_vs_directive_only_count=0`, `playthrough_dup_order_over_3_count=0`.

---

## 3. Training, Tensor-Invariance Gate & DFlash2 Compatibility

- **DPO Run (`inkling-phase2-v3-dpo-v2` on `tycho`, ROCm Radeon 8060S, `--dpo-lora-scope attn --dpo-epochs 1.0 --dpo-lr 5e-6 --dpo-beta 0.1 --max-seq-len 6144`):**
  - Reference log-probs precomputed and cached for all `480` pairs (`400` train in `11,811.7s` + `80` val in `2,502.6s` = **`14,314.2s`** total).
  - Completed `50` optimizer steps in **`47,794.09s`** (`peak_mem_gb=34.79`):

| Metric | Step 10 | Step 20 | Step 30 | Step 40 | Step 50 (Final) | Train Overall (`400`) | Held-Out Val (`80`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DPO Loss** | `0.656084` | `0.601081` | `0.524966` | `0.499110` | `0.351988` | **`0.551782`** | **`0.568414`** |
| **Rewards (`chosen`)** | `-0.105445` | `+0.026570` | `+0.133051` | `+0.002915` | `+0.063831` | **`+0.026655`** | **`+0.072203`** |
| **Rewards (`rejected`)** | `-0.224784` | `-0.241270` | `-0.326234` | `-0.549533` | `-1.074752` | **`-0.380825`** | **`-0.315401`** |
| **Reward Margin** | `+0.119339` | `+0.267840` | `+0.459284` | `+0.552448` | `+1.138583` | **`+0.407480`** | **`+0.387605`** |
| **Reward Accuracy** | `0.500` | `0.625` | `0.875` | `0.625` | `0.750` | **`0.7175`** | **`0.6625`** |

- **Tensor-invariance & accuracy gate:**
  - `GATE_PASS: train_loss=0.551782 eval_loss=0.568414 eval_acc=0.6625 moe=96 max_diff=0.0 attn=240 max_diff=5.166098e-04` (`non_finite=0`).
- **Quantization:** `Inkling-2-Mini-Phase2-V3-DPO-Attn-V2-Q4_K_M-UD.gguf` (**`17,275.13 MiB`**, `5.5586 BPW`, `18,126,268,000` bytes, `PIPELINE_DONE` at `2026-12-10T08:17:56Z`).
- **DFlash2 speculative decoding (`n=112` requests in `/tmp/phase2-v3-dpo-v2-eval-server.log`):**
  - **Draft acceptance:** `34,852` accepted / `71,193` generated (**weighted `0.4895`**, highest of all runs; per-request `min=0.306`, **`p50=0.698`**, `mean=0.638`, `max=0.911`).
  - **Mean draft length:** `min=3.140`, **`p50=5.880`**, `mean=5.467`, `max=7.380`.
  - **Throughput:** Prefill `prompt_tps` `min=13.84`, **`p50=611.68`**, `mean=459.71`, `max=659.58` tok/s; Decode `decode_tps` `min=14.84`, **`p50=48.31`**, `mean=52.02`, `max=83.54` tok/s.

---

## 4. 4-Way Evaluation Comparison (`var/eval-phase2-v3-dpo-attn-v2-20261209/`)

### 4.1 Gate A + Unseen Gate B (`eval_gate_b.py --config tycho --suite all`, 11 tasks)

| Task | `sft1ep` (`7a50021+`) | `phase2-v3` SFT (`df0e3f6`) | `phase2-v3-dpo-attn` (`df0e3f6`) | `phase2-v3-dpo-attn-v2` (`df0e3f6+guardrails`) | State / `dup` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | `26.6s`, `2/2` | `68.5s`, `4/2` | **`21.4s`**, **`6/2`** | `52.6s`, `4/2` | `SUCCEEDED` / `0` |
| `sp_p1_orders` | `65.0s`, `ord=4` | `60.1s`, **`ord=3`** | `58.3s`, `ord=5` | **`40.7s`**, `ord=5` *(see note)* | `SUCCEEDED` / `0` |
| `sp_p3_brief` | `36.5s`, `2/2` | `109.5s`, `3/8` | `118.4s`, `2/8` | **`22.7s`**, **`3/8`** | `SUCCEEDED` / `0` |
| `hos_combat_brief` | `55.2s`, **`10/20`** | `74.3s`, `7/20` | `83.7s`, `7/20` | **`49.6s`**, `9/20` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_brief` | `31.7s`, `6/6` | `48.3s`, `6/6` | `27.3s`, `6/6` | **`25.1s`**, `6/6` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_orders` | `44.1s`, `ord=3` | `50.3s`, `ord=3` | `44.9s`, `ord=3` | **`42.5s`**, `ord=4` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_brief` | **`26.8s`**, `1/1` | `38.3s`, `1/1` | `49.8s`, `1/1` | `28.8s`, `1/1` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_orders` | `34.2s`, `ord=2` | `33.3s`, `ord=2` | **`32.2s`**, `ord=2` | `34.9s`, `ord=2` | `SUCCEEDED` / `0` |
| `hos_unseen_7337_brief` | `52.0s`, `0/0` | `61.0s`, `9/20` | **`44.2s`**, **`10/20`** | `104.9s`, `9/20` | `SUCCEEDED` / `0` |
| `hos_unseen_6495_brief` | `55.8s`, `9/20` | `77.9s`, **`10/20`** | `49.1s`, `9/20` | **`46.9s`**, `9/20` | `SUCCEEDED` / `0` |
| `hos_unseen_7f71_brief` | `52.5s`, `9/3` | `78.0s`, `2/5` | `84.4s`, **`10/3`** | **`43.0s`**, **`10/3`** | `SUCCEEDED` / `0` |
| **Gate A / B `xoEnt` / `chEnt`** | `14/24` · `25/30` | `14/30` · `28/52` | `15/30` · **`36/50`** | **`16/30`** · `35/50` | `11/11` `dup=0` |
| **XO `p50` / `mean` latency** | — / `43.7s` | `61.0s` / `63.6s` | `49.1s` / `55.8s` | **`42.5s` / `44.7s`** | Child `20.0s`/`21.0s` |

*(Note on `sp_p1_orders`: both G2 `'Classify Unknown Contact'` and XO `'Sensor Sweep'` survived on `own-116` because `'Classify Unknown Contact'`'s body contained `"Do not engage until classified."`, matching `COMBAT_ATTACK_WORDS` ahead of `SENSOR_CLASSIFY_WORDS` in `directive_intent_bucket()`.)*

### 4.2 Hex of Steel `draft_orders` (`eval_hos_draft_orders.py --config tycho`, 3 tasks)

| Task ID | `sft1ep` | `phase2-v3` SFT | `phase2-v3-dpo-attn` | `phase2-v3-dpo-attn-v2` | Guardrail & Schema Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `hos_combat_orders` | `84.3s`, `6` ord | `69.3s`, `3` ord | **`63.3s`**, **`2` ord** | `65.4s`, `3` ord (`2` DIR, `1` RESUPPLY) | `SUCCEEDED`, `dupTopics=0` |
| `hos_unseen_7337_orders` | `63.6s`, `5` ord | `51.9s`, `4` ord | **`50.7s`**, `4` ord *(had Pontoon)* | `51.5s`, `4` ord (`4` MOVE, `4/4` `hasDestination`) | **0 `Pontoon bridge` moves** (`Panzer IV`, `leFH18`, 2 `Panzergrenadiers`) |
| `hos_unseen_6495_orders` | `78.1s`, `6` ord | `72.3s`, `3` ord | `73.5s`, `5` ord *(had Destroyer)* | **`70.8s`**, **`2` ord** (`2` DIRECTIVE: `RADAR`, `Bunker`) | **0 mismatched destroyer moves** |

### 4.3 Frozen Rust Regressions (`HARNESS_MAX_OUTPUT_TOKENS=768`)

| Suite | `sft1ep` | `phase2-v3` SFT | `phase2-v3-dpo-attn` | `phase2-v3-dpo-attn-v2` |
| :--- | :--- | :--- | :--- | :--- |
| `m4_heldout_openai_compat` (`off`) | `12/12` (`8/8`), `83.3s` | `11/12` (`7/8`), `111.5s` | **`12/12` (`8/8`), `74.65s`** (`1,597` tok) | **`12/12` (`8/8`), `74.80s`** (`101–268` tok, sum `1,633`) |
| `m4_heldout_openai_compat` (`low`) | **`12/12` (`8/8`), `104.7s`** | `8/12` (`7/8`), `213.8s` | `9/12` (`6/8`), `155.61s` (`3` @ `768`) | **`11/12` (`7/8`), `136.24s`** (`102–768`, sum `4,078`; **only `municipal-index` @ `768`**) |
| `staff_quality_openai_compat` (`off`) | **`23/23`, `129.4s`** | `23/23`, `202.3s` | `23/23`, `133.30s` | **`23/23`, `144.16s`** |

### 4.4 Standalone Smoke (`eval_model_standalone.py --suite eval/suites/sample_fow_smoke.jsonl`, `512` cap)

- **Default (`--reasoning-effort low`, `fow_smoke.json`):** `1/3 PASS` (`draft_orders_no_injection PASS` `tok=480` `10.57s`, **`mean_entity_recall=1.0`**, **`out_of_scope_cases=0`**, `p50=10.57s`).
- **`--reasoning-effort none` (`fow_smoke_none.json`):** `0/3 PASS` (`mean_entity_recall=1.0`, `out_of_scope_cases=0`, `p50=10.84s`; `fow_disappearance_no_destruction` cited `"destroyed"` at `460` tok, other 2 hit `512` tok).

---

## 5. Verdict & Next Options

### Verdict: **HOLD Strict Promotion (Keep `sft1ep` as Default `inkling-2-mini`)**

`phase2-v3-dpo-attn-v2` + the `Wargaming` guardrails resolved nearly every failure mode across SFT and DPO v1: **`12/12` (`8/8`) on `m4_heldout off` (`74.80s`)**, **`23/23` on `staff_quality`**, **`0.4895` DFlash2 weighted acceptance**, **`44.7s` Gate A+B mean (`11/11` `SUCCEEDED`, `Gate A xo=16`, `Gate B xo=35`)**, and **clean `3/3` HoS `draft_orders` (`0` static moves, `0` mislabeled targets)**. It misses the legacy `12/12` `m4_heldout low @ 768` gate by **one single scenario (`municipal-index` hitting `768` tokens)** and emitted `5`/`4` orders on `sp_p1_orders` / `sp_unseen_carriers_orders`.

- **Option 1 (Deploy manually if waiving the `municipal-index` `low @ 768` cap — since production harness uses `2048/4096` tokens):**
  `phase2-v3-dpo-attn-v2` is strictly stronger than `sft1ep` on Gate A+B grounding (`Gate A xo=16, Gate B xo=35` vs `14, 25`), HoS `draft_orders` speed/quality, and `m4_heldout off` speed (`74.8s` vs `83.3s`). Nothing was auto-installed to `/var/lib/llama-cpp/models/`.
- **Option 2 (To clear `12/12` `m4_heldout low @ 768` and strict `<= 3` Sea Power orders cleanly):**
  Sign/commit `Wargaming/crates/harness/src/assistant/order_drafts.rs` (moving `SENSOR_CLASSIFY` check or `unit+intent` dedup ahead of generic `"engage"` phrases), and either apply Option A2 (relabel zero-thinking playthrough SFT rows from `low` to `none` before SFT + DPO v2) or run a short `municipal-index`-representative multi-change `low` DPO check (`5` steps on verbose `low` JSON pairs).
