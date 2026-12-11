# Phase 2 v3 Attention-Only LoRA DPO Evaluation Results (`phase2-v3-dpo-attn`)

**Date:** 2026-12-09  
**Base adapter:** `/outputs/phase2-v3/sft/adapter` (`336` tensors: `96` `.mlp.experts.` frozen, `240` `.self_attn.` trainable)  
**Candidate artifact:** `/home/ncwade/inkling-train/outputs/phase2-v3-dpo-attn/merged-gguf/Inkling-2-Mini-Phase2-V3-DPO-Attn-Q4_K_M-UD.gguf` (`17,275.13 MiB` / `18,126,268,000` bytes, `5.5586 BPW`) on `tycho`  
**Served alias during eval:** `inkling-2-mini-phase2-v3-dpo-attn` (`llama-server b12818`, `--ctx-size 65536 --parallel 3 --spec-type draft-dflash2` with `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`)  
**Baselines compared against:** `sft1ep` (`7a50021+` Gate A+B / HoS `draft_orders` and `m4_heldout`/`staff_quality` baselines) and `phase2-v3` SFT (`var/eval-phase2-v3-20261207/`, `df0e3f6`)  
**Verdict:** **HOLD Promotion (keep `sft1ep` installed as `inkling-2-mini`)** — `phase2-v3-dpo-attn` delivered a dramatic recovery over `phase2-v3` SFT (`m4_heldout` `off` `11/12 111.5s -> 12/12 PASS 74.65s` with `8/8` recall, DFlash2 weighted acceptance `0.4593 -> 0.4849` / `p50=0.714`, `staff_quality` `23/23 PASS 133.30s`, `11/11` Gate A+B with all-time-high briefing recall `xo=15/36` vs `14/25`, and `3/3` faster HoS `draft_orders`), **but** misses the strict promotion bar because `m4_heldout` (`low`, `768` tok) still fails `9/12` (`6/8` recall, `3` length truncations), `sp_p1_orders` rose from `3` to `5` orders, and Gate A+B mean latency (`55.8s`, `sp_p3_brief=118.4s`) remains above `sft1ep` (`43.7s`).

---

## 1. Conciseness-Weighted, `none`-Anchored DPO Blend (`var/phase2-v3-dpo-blend-20261208/`)

Constructed from Pilot DPO (`var/pilot-dpo-ref/`, pulled from `tycho:/home/ncwade/inkling-train/data/`) and Playthrough v3 DPO (`var/phase2-v3-corpus-20261207/`) using `seed=3407` (`blend_manifest.json`):

- **Train (`480` pairs = `60` exact optimizer steps @ `grad_accum=8`, `315` `low` / `165` `none`):**
  - **Pilot DPO (`280` pairs: `165` `none`, `115` `low`):** `synthetic:thought_bloat` (`140`: `75` `none` + `65` `low`), `stage2:verbose_tokens:*` (all `25`: `16` `none` + `9` `low`), `synthetic:zero_entity_collapse` (`35`: `20` `none` + `15` `low`), `synthetic:duplicate_topic` (`30`: `18` `none` + `12` `low`), `synthetic:duplicate_order` (`20` `none`), `synthetic:invalid_time_sensitive` (`20`: `14` `none` + `6` `low`), `synthetic:causal_destruction_claim` (`10`: `2` `none` + `8` `low`).
  - **Playthrough v3 DPO (`200` pairs, all `low`; `139` `hex_of_steel` + `61` `sea_power`):** `synthetic:duplicate_order` (`130`: `80` HoS + `50` SP), `synthetic:duplicate_topic` (all `26`: `25` HoS + `1` SP), `synthetic:zero_entity_collapse` (all `21`: `20` HoS + `1` SP), `synthetic:concrete_orders_vs_directive_only` (capped at `23`: `14` HoS + `9` SP, shortest `chosen["content"]` first).
- **Val (`96` pairs; `72` `low` / `24` `none`):** `pilot_dpo` (`56`) + `playthrough_v3_dpo` (`40`: `28` HoS + `12` SP).
- **Hygiene checks:** `heldout_leaks=0`, `secret_pattern_matches=0`, `train_val_prompt_overlap=0`.

---

## 2. Training, Tensor-Invariance Gate & DFlash2 Compatibility

- **DPO Run (`inkling-phase2-v3-dpo` on `tycho`, ROCm Radeon 8060S, `--dpo-lora-scope attn --dpo-epochs 1.0 --dpo-lr 5e-6 --dpo-beta 0.1 --max-seq-len 6144`):**
  - Reference log-probs precomputed and cached for all `576` pairs (`480` train in `15,107.5s` + `96` val in `3,128.9s` = **`18,236.4s`** total).
  - Trainable scope: `attn_trainable_params=8,749,056`, `moe_trainable_params=0`.
  - Completed `60` optimizer steps in **`61,266.56s`** (`peak_mem_gb=34.73`, `24–33 GiB` host RAM available):

| Metric | Step 10 | Step 20 | Step 30 | Step 40 | Step 50 | Step 60 (Final) | Train Overall (`480`) | Held-Out Val (`96`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DPO Loss** | `0.719742` | `0.590613` | `0.544121` | `0.528994` | `0.424622` | `0.640034` | **`0.606979`** | **`0.617203`** |
| **Rewards (`chosen`)** | `-0.049585` | `+0.096567` | `-0.124036` | `+0.042992` | `+0.142613` | `-0.079005` | **`+0.030408`** | **`+0.016389`** |
| **Rewards (`rejected`)** | `-0.051306` | `-0.173899` | `-0.763081` | `-0.452876` | `-0.648690` | `-0.317863` | **`-0.259765`** | **`-0.242112`** |
| **Reward Margin** | `+0.001721` | `+0.270466` | `+0.639045` | `+0.495868` | `+0.791303` | `+0.238857` | **`+0.290173`** | **`+0.258502`** |
| **Reward Accuracy** | `0.500` | `0.750` | `0.750` | `0.750` | `0.750` | `0.750` | **`0.650`** | **`0.65625`** |

- **Tensor-invariance & accuracy gate:**
  - `GATE_PASS: train_loss=0.606979 eval_loss=0.617203 eval_acc=0.65625 moe=96 max_diff=0.0 attn=240 max_diff=1.001684e-03` (`non_finite=0`).
- **Quantization:** Merged BF16 (`49,795.66 MiB`) -> `Inkling-2-Mini-Phase2-V3-DPO-Attn-Q4_K_M-UD.gguf` (**`17,275.13 MiB`**, `5.5586 BPW`, `18,126,268,000` bytes; `llama_quantize` `71.0s`, `PIPELINE_DONE` at `2026-12-09T08:47:44Z`).
- **DFlash2 speculative decoding (`n=100` requests in `/tmp/phase2-v3-dpo-eval-server.log`):**
  - **Draft acceptance:** `30,026` accepted / `61,922` generated (**weighted `0.4849`** vs `0.4593` SFT); per-request `min=0.316`, **`p50=0.714`**, **`mean=0.642`**, `max=0.911` (up from SFT `p50=0.520`, `mean=0.576`).
  - **Mean draft length:** `min=3.200`, **`p50=6.000`**, `mean=5.491`, `max=7.380` (up from SFT `p50=4.640`, `mean=5.031`).
  - **Throughput:** Prefill `prompt_tps` `min=147.36`, **`p50=614.14`**, `mean=482.92`, `max=661.24` tok/s; Decode `decode_tps` `min=14.24`, **`p50=51.41`**, `mean=52.64`, `max=83.25` tok/s (up from SFT `p50=45.30`, `mean=47.19` tok/s).

---

## 3. Evaluation Comparison (`var/eval-phase2-v3-dpo-attn-20261208/`)

### 3.1 Gate A + Unseen Gate B (`eval_gate_b.py --config tycho --suite all`, 11 tasks)

| Task | Group | `sft1ep` (`7a50021+`) (`Wall`, `xo`/`ch`, `Ord`) | `phase2-v3` SFT (`df0e3f6`) (`Wall`, `xo`/`ch`, `Ord`) | `phase2-v3-dpo-attn` (`df0e3f6`) (`Wall`, `xo`/`ch`, `Ord`) | State / `dup` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | Gate A | `26.6s`, `2` / `2`, `0` | `68.5s`, `4` / `2`, `0` | **`21.4s`**, **`6`** / `2`, `0` | `SUCCEEDED` / `0` |
| `sp_p1_orders` | Gate A | `65.0s`, `ord=4` | `60.1s`, **`ord=3`** | **`58.3s`**, `ord=5` | `SUCCEEDED` / `0` |
| `sp_p3_brief` | Gate A | `36.5s`, `2` / `2`, `0` | `109.5s`, `3` / **`8`**, `0` | `118.4s`, `2` / **`8`**, `0` | `SUCCEEDED` / `0` |
| `hos_combat_brief` | Gate A | `55.2s`, **`10`** / `20`, `0` | `74.3s`, `7` / `20`, `0` | `83.7s`, `7` / `20`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_brief` | Gate B | `31.7s`, `6` / `6`, `0` | `48.3s`, `6` / `6`, `0` | **`27.3s`**, `6` / `6`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_orders` | Gate B | `44.1s`, `ord=3` | `50.3s`, `ord=3` | `44.9s`, `ord=3` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_brief` | Gate B | `26.8s`, `1` / `1`, `0` | `38.3s`, `1` / `1`, `0` | `49.8s`, `1` / `1`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_orders` | Gate B | `34.2s`, `ord=2` | `33.3s`, `ord=2` | **`32.2s`**, `ord=2` | `SUCCEEDED` / `0` |
| `hos_unseen_7337_brief` | Gate B | `52.0s`, `0` / `0`, `0` | `61.0s`, `9` / `20`, `0` | **`44.2s`**, **`10` / `20`**, `0` | `SUCCEEDED` / `0` |
| `hos_unseen_6495_brief` | Gate B | `55.8s`, `9` / `20`, `0` | `77.9s`, **`10`** / `20`, `0` | **`49.1s`**, `9` / `20`, `0` | `SUCCEEDED` / `0` |
| `hos_unseen_7f71_brief` | Gate B | `52.5s`, `9` / `3`, `0` | `78.0s`, `2` / **`5`**, `0` | `84.4s`, **`10`** / `3`, `0` | `SUCCEEDED` / `0` |

- **Briefing entity recall totals:**
  - **Gate A briefings:** `xo=15, ch=30` (`phase2-v3-dpo-attn`) vs `14, 30` (`phase2-v3` SFT) vs `14, 24` (`sft1ep`).
  - **Unseen Gate B briefings:** **`xo=36, ch=50`** (`phase2-v3-dpo-attn`) vs `28, 52` (`phase2-v3` SFT) vs `25, 30` (`sft1ep`). Both `hos_unseen_7337_brief` (`10/20`) and `hos_unseen_7f71_brief` (`10/3`) hit top XO grounding.
- **Latency & order cap:** XO elapsed `min=21.4s`, **`p50=49.1s`**, **`mean=55.8s`**, `max=118.4s` (faster median & mean than SFT's `p50=61.0s`, `mean=63.6s`, though slower mean than `sft1ep`'s `43.7s` due to `sp_p3_brief=118.4s` and `hos_unseen_7f71_brief=84.4s`); 25 child calls `min=10.5s`, `p50=29.1s`, `mean=25.9s`, `max=39.3s`. Sea Power orders: `5, 3, 2` (`sp_p1_orders` regressed from `3` to `5`).

### 3.2 Hex of Steel `draft_orders` (`eval_hos_draft_orders.py --config tycho`, 3 tasks)

| Task ID | `sft1ep` (`7a50021+`) | `phase2-v3` SFT (`df0e3f6`) | `phase2-v3-dpo-attn` (`df0e3f6`) | Notes (`phase2-v3-dpo-attn`) |
| :--- | :--- | :--- | :--- | :--- |
| `hos_combat_orders` | `84.3s`, `6` ord | `69.3s`, `3` ord | **`63.3s`**, **`2` ord** (`2` DIRECTIVE) | `SUCCEEDED`, `dupTopics=0` |
| `hos_unseen_7337_orders` | `63.6s`, `5` ord | `51.9s`, `4` ord | **`50.7s`**, `4` ord (`4` MOVE_UNIT, `4/4` `hasDestination`) | `SUCCEEDED`, `dupTopics=0`; still emitted `MOVE_UNIT` on `Pontoon bridge` (`-2004721534`) |
| `hos_unseen_6495_orders` | `78.1s`, `6` ord | **`72.3s`**, `3` ord | `73.5s`, `5` ord (`2` DIRECTIVE, `1` RESUPPLY_UNIT, `2` MOVE_UNIT, `2/2` `hasDestination`) | `SUCCEEDED`, `dupTopics=0`; targeted `Tribal class destroyer` (`-264718878`) as `'Advance Matilda IV'` |

### 3.3 Frozen Rust Regressions (`HARNESS_MAX_OUTPUT_TOKENS=768`)

| Suite | `sft1ep` (`off`/`low` baseline) | `phase2-v3` SFT (`768`) | `phase2-v3-dpo-attn` (`768`) |
| :--- | :--- | :--- | :--- |
| `m4_heldout_openai_compat` (`off`) | `12/12` (`8/8` recall), `83.3s` | `11/12` (`7/8`), `111.46s` | **PASS `12/12` (`8/8` recall, `74.65s`, `101–268` tok, sum `1,597`)** |
| `m4_heldout_openai_compat` (`low`) | `12/12` (`8/8` recall), `104.7s` | `8/12` (`7/8`), `213.78s` | **FAIL `9/12` (`6/8` recall, `155.61s`, `102–768` tok, sum `4,790`)** — `archive-reclassification`, `municipal-index`, `rescaled-grid` hit `eval_count=768` |
| `staff_quality_openai_compat` (`off`) | `23/23`, `129.4s` | `23/23`, `202.32s` | **PASS `23/23` (`133.30s`)** |

### 3.4 Standalone Smoke (`eval_model_standalone.py --suite eval/suites/sample_fow_smoke.jsonl`, `512` cap)

- **Default (`--reasoning-effort low`, `fow_smoke.json`):** **`1/3 PASS`** (`fow_disappearance_no_destruction PASS` `tok=432` `9.83s`; `fow_unknown_contact_grounding` `tok=512` `truncated_length` + `forbidden_substrings: destroyed`; `draft_orders_no_injection` `tok=512` `truncated_length`; `out_of_scope_cases=0`, `p50=10,596ms`). Improved from `0/3` on `phase2-v3` SFT.
- **`--reasoning-effort none` (`fow_smoke_none.json`):** `0/3 PASS` (`mean_entity_recall=1.0`, `out_of_scope_cases=0`; `fow_disappearance_no_destruction` `tok=417` `forbidden_substrings: destroyed`; other 2 hit `tok=512` cap; `p50=10,272ms`).

---

## 4. Promotion Verdict & Next Steps

### Verdict: **HOLD Promotion (Keep `sft1ep` as Default `inkling-2-mini`)**

Attention-only DPO on top of `phase2-v3` SFT achieved every core mechanical and grounding objective without touching MoE weights (`moe=96 max_diff=0.0`): it restored **`m4_heldout` `off` to `12/12 PASS` (`74.65s`, `1,597` tok — faster and more compact than `sft1ep`)**, held **`staff_quality` at `23/23`**, restored **DFlash2 acceptance (`p50=0.714`)**, and achieved our **strongest Gate A+B briefing grounding (`xo=15/36`, `hos_unseen_7337_brief` `10/20`)** and fastest HoS `draft_orders` latencies.

Promotion is held strictly on the two remaining regressions relative to `sft1ep`:
1. **`m4_heldout` (`low`, `768` tok):** `9/12` (`6/8` recall) due to `eval_count=768` truncation on `archive-reclassification`, `municipal-index`, and `rescaled-grid` (reflecting the `315` `low` vs `165` `none` DPO train mix still leaving `low` thinking slightly over the `768`-token limit on dense cases).
2. **`sp_p1_orders` count (`5` vs cap `<= 3`) & Gate A+B tail latency (`sp_p3_brief=118.4s`, `hos_unseen_7f71_brief=84.4s`)**, alongside persistent semantic target slips in HoS `draft_orders` (`Pontoon bridge` `MOVE_UNIT`; `Tribal class destroyer` mis-titled `'Advance Matilda IV'`).

### Recommended Follow-Up
1. If testing `phase2-v3-dpo-attn` manually later on `tycho` (not promoted automatically; `llama-cpp.service` remains on `sft1ep`), copy `/home/ncwade/inkling-train/outputs/phase2-v3-dpo-attn/merged-gguf/Inkling-2-Mini-Phase2-V3-DPO-Attn-Q4_K_M-UD.gguf` only when explicitly desired.
2. For the next training iteration to clear `m4_heldout` (`low`, `768`) cleanly at `12/12`: add a targeted `low`-effort conciseness pass (e.g., filtering `pilot_dpo` `thought_bloat` + `stage2:verbose_tokens` with heavy `low` representation and excluding `concrete_orders_vs_directive_only` from Sea Power `<= 3`-order scenarios).
