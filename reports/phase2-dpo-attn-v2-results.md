# Phase 2 v2 Blended Attention-Only LoRA DPO Evaluation Results (`dpo-attn-v2`)

This report records the dataset construction, training & tensor-invariance verification, DFlash2 compatibility, and apples-to-apples head-to-head evaluation results for the **Phase 2 v2 Attention-Only LoRA DPO** model (`inkling-2-mini-dpo-attn-v2`), layered on top of the Round-3 harness/tactical updates (`e3d1a7f`, `7c12950`, `d44168f`, `85c256f`) and the strictly same-prompt DPO pipeline fix (`e3b975c`).

---

## 1. Motivation & Blended Dataset (`var/phase2-v2-dataset/`)

In [`docs/phase2-dpo-attn-ablation-results.md`](phase2-dpo-attn-ablation-results.md), Phase-2 `dpo-attn` proved attention-only DPO mechanics (`8,749,056` `.self_attn.` params = `0.03%` of weights, `0.0` MoE drift, preserved DFlash2 acceptance), while holding promotion pending:
1. A clean same-prompt pairing fix in [`collect_playthrough_data.py`](../tools/inkling-train/collect_playthrough_data.py) and [`train_splits.py`](../tools/inkling-train/train_splits.py) (`e3b975c`, eliminating `308/310` cross-turn unit-ID mismatches).
2. An apples-to-apples `sft1ep` re-baseline on the `d44168f` harness ([`var/sft1ep-d44168f-baseline-20261203/`](../var/sft1ep-d44168f-baseline-20261203/)).
3. Round-3 live playthrough captures (`13` Sea Power cycles + `60` continuous Hex of Steel turns in [`docs/playthrough-20261203-retest-results.md`](playthrough-20261203-retest-results.md)).

To test whether blending fresh same-prompt Round-3 operational DPO pairs with stratified Pilot DPO pairs fixes order consolidation while preserving grounding, we constructed [`var/phase2-v2-dataset/blend_manifest.json`](../var/phase2-v2-dataset/blend_manifest.json):

- **Split sizes (`seed=3407`, `55` optimizer steps @ `grad_accum=8`):**
  - **Train (`440` pairs):** `240` `playthrough_same_prompt` (`140` Hex of Steel incl. `38` embark pairs + `100` Sea Power) + `200` `pilot_stratified` (`342` `low` / `98` `none`).
  - **Val (`80` pairs):** `40` `playthrough_same_prompt` + `40` `pilot_stratified` (`59` `low` / `21` `none`).
- **Train reason clusters:** `synthetic:duplicate_order` (`120`), `synthetic:concrete_orders_vs_directive_only` (`100`), `synthetic:zero_entity_collapse` (`59`), `synthetic:duplicate_topic` (`56`), `synthetic:invalid_time_sensitive` (`40`), `synthetic:causal_destruction_claim` (`30`), `synthetic:thought_bloat` (`20`), and `stage2:verbose_tokens:*` (`15`).
- **Hygiene & pairing checks:** `heldout_leaks=0`, `secret_pattern_matches=0`, `train_val_prompt_overlap=0`, `playthrough_same_prompt_validated=280` (`cross_turn_entity_mismatches=0`).

---

## 2. Training, Tensor-Invariance Gate & DFlash2 Compatibility

- **Training run (`inkling-dpo-attn-v2` on `tycho`, Radeon 8060S / ROCm 7.2.4, `--dpo-lora-scope attn --dpo-epochs 1.0 --dpo-lr 5e-6 --dpo-beta 0.1 --max-seq-len 6144`):**
  - Precomputed & cached all `520` (`440` train + `80` val) reference log-probs (`17,282.0s`, saved to `phase2_v2_ref_logps.json`).
  - Trainable scope: `attn_trainable_params=8,749,056`, `moe_trainable_params=0`.
  - Completed `55` optimizer steps in `59,225.98s` (`~16.45h`, `peak_mem_gb=34.79`):

| Metric | Step 15 | Step 20 | Step 30 | Step 40 | Step 50 | Step 55 (Final) | Held-Out Val (`80` pairs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DPO Loss** | `0.696866` | `0.523246` | `0.662268` | `0.452007` | `0.621339` | `0.731999` (avg **`0.667287`**) | **`0.626301`** |
| **Rewards (`chosen`)** | `-0.067368` | `+0.035155` | `+0.084126` | `-0.201763` | `-0.561161` | `-0.598097` (avg **`-0.142994`**) | **`-0.249195`** |
| **Rewards (`rejected`)** | `-0.167333` | `-0.433192` | `-0.001925` | `-0.887522` | `-0.840194` | `-0.581038` (avg **`-0.327302`**) | **`-0.533688`** |
| **Reward Margin** | `+0.099966` | `+0.468346` | `+0.086051` | `+0.685759` | `+0.279033` | `-0.017059` (avg **`+0.184308`**) | **`+0.284494`** |
| **Reward Accuracy** | `0.625` | `0.875` | `0.500` | `0.875` | `0.750` | `0.625` (avg **`0.650`**) | **`0.700`** |

- **Tensor-invariance & metric gate:**
  - `GATE_PASS: train_loss=0.667287 eval_loss=0.626301 eval_acc=0.7 moe=96 max_diff=0.0 attn=240 max_diff=1.612552e-04` (`non_finite=0`).
- **Merged & quantized GGUF (`Inkling-2-Mini-Pilot-DPO-Attn-V2-Q4_K_M-UD.gguf`):**
  - Merged `168` LoRA weights into BF16 (`48.64 GiB` / `49,795.66 MiB`) and quantized to **`17,275.13 MiB` (`5.5586 BPW`, `17 GiB`)** on `tycho`.
  - Served cleanly on `tycho:8082` (`llama-server b12818`, `--ctx-size 65536 --parallel 3 --spec-type draft-dflash2` with `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`, `26Gi` used / `35Gi` available RAM during run, `56Gi` available after teardown).
- **DFlash2 speculative decoding compatibility (`n=94` turns in `llama-server.log`):**
  - **Draft acceptance:** `min=0.293`, **`p50=0.705`**, **`mean=0.643`**, `max=0.890` (`mean_len`: `min=3.05`, **`p50=5.93`**, `max=7.23`), matching `dpo-attn` (`p50=0.709`, `mean=0.643`, `mean_len p50=5.96`).
  - **Prefill speed (`n=94`):** `min=142.6`, **`p50=565.8`**, `mean=458.0`, `max=612.7` tok/s. *(Note: end-to-end wall latencies below directly match `dpo-attn`; the separate `decode_tps`-only grep over SSH timed out after teardown.)*

---

## 3. Frozen Regression Suites (`HARNESS_MAX_OUTPUT_TOKENS=768`)

Evaluated against `http://127.0.0.1:18080` (`tycho:8082` tunnel) and archived in [`var/phase2-dpo-attn-v2-20261205/`](../var/phase2-dpo-attn-v2-20261205/):

| Suite | `sft1ep` (`Q4_K_M-UD` + DFlash2) | `dpo-attn` (`Q4_K_M-UD` + DFlash2) | `dpo-attn-v2` (`Q4_K_M-UD` + DFlash2) | Delta vs Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **`m4_heldout_openai_compat` (`off`)** | `12/12` (`8/8` recall), `83.3s` (`5.8–9.6s`, `105–279` tok) | `12/12` (`8/8` recall), `84.74s` (`5.9–9.5s`, sum `1,893` tok) | **`12/12 PASS` (`8/8` recall), `83.78s` (`5.8–9.6s`, `105–279` tok, sum `1,821`)** | Parity (`-72` tok vs `v1`, `0` regressions) |
| **`m4_heldout_openai_compat` (`low`)** | `12/12` (`8/8` recall), `104.7s` (`7.2–11.8s`, `160–326` tok) | `12/12` (`8/8` recall), `103.65s` (`7.1–11.5s`, sum `2,298` tok) | **`12/12 PASS` (`8/8` recall), `104.86s` (`7.4–11.3s`, `160–326` tok, sum `2,333`)** | Parity (`0` regressions) |
| **`staff_quality_openai_compat` (`off`)** | `23/23`, `129.4s` (`4.5–8.4s`) | `23/23`, `136.11s` (`4.7–8.4s`) | **`23/23 PASS`, `132.96s` (`4.6–8.4s`)** | Parity (`0` regressions) |

---

## 4. Apples-to-Apples `d44168f` Comparison: Gate A+B & HoS `draft_orders`

All three models below were evaluated on the identical **`d44168f`** harness, **`tycho` `DFlash2` (`--parallel 3`)** configuration, and effort settings (`xo=low`, `children=off`):
- `sft1ep` (`d44168f`): [`var/sft1ep-d44168f-baseline-20261203/`](../var/sft1ep-d44168f-baseline-20261203/)
- `dpo-attn`: [`var/phase2-dpo-attn-ablation-20261201/`](../var/phase2-dpo-attn-ablation-20261201/)
- `dpo-attn-v2`: [`var/phase2-dpo-attn-v2-20261205/`](../var/phase2-dpo-attn-v2-20261205/)

### 4.1 Gate A Replay + Unseen Gate B (`eval_gate_b.py`, 11 tasks)

| Task | Group | `sft1ep` (`d44168f`) (`Wall`, `xo`/`ch`, `Ord`) | `dpo-attn` (`Wall`, `xo`/`ch`, `Ord`) | `dpo-attn-v2` (`Wall`, `xo`/`ch`, `Ord`) | State / `dup` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | Gate A | `28.6s`, `2` / `4`, `0` | `27.8s`, `2` / `4`, `0` | `28.6s`, `2` / `4`, `0` | `SUCCEEDED` / `0` |
| `sp_p1_orders` | Gate A | `65.6s`, `0` / `0`, `5` | `65.6s`, `0` / `0`, `5` | `64.8s`, `0` / `0`, `6` | `SUCCEEDED` / `0` |
| `sp_p3_brief` | Gate A | `39.5s`, `2` / `3`, `0` | `37.8s`, `2` / `3`, `0` | `41.1s`, `2` / **`6`**, `0` | `SUCCEEDED` / `0` |
| `hos_combat_brief` | Gate A | `55.6s`, `6` / `20`, `0` | `57.1s`, **`7`** / `20`, `0` | `55.0s`, **`7`** / `20`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_brief` | Gate B | `33.5s`, `6` / `6`, `0` | `33.4s`, `6` / `6`, `0` | `33.4s`, `6` / `6`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_orders` | Gate B | `50.5s`, `0` / `0`, `6` | `45.6s`, `0` / `0`, **`5`** | `43.3s`, `0` / `0`, `6` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_brief` | Gate B | `26.4s`, `1` / `1`, `0` | `28.8s`, `1` / `1`, `0` | `26.0s`, `1` / `1`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_orders` | Gate B | `36.9s`, `0` / `0`, `4` | `32.7s`, `0` / `0`, `4` | `39.2s`, `0` / `0`, `4` | `SUCCEEDED` / `0` |
| `hos_unseen_7337_brief` | Gate B | `54.2s`, **`10`** / `3`, `0` | `55.6s`, **`10`** / `3`, `0` | `53.9s`, **`3`**, `3`, `0` | `SUCCEEDED` / `0` |
| `hos_unseen_6495_brief` | Gate B | `57.0s`, `7` / `20`, `0` | `56.7s`, `7` / `20`, `0` | `57.5s`, `7` / `20`, `0` | `SUCCEEDED` / `0` |
| `hos_unseen_7f71_brief` | Gate B | `52.1s`, **`7`** / `3`, `0` | `52.1s`, `6` / `3`, `0` | `53.0s`, `6` / `3`, `0` | `SUCCEEDED` / `0` |

**Aggregates across the 11 tasks:**
- **Gate A totals (`4` tasks):**
  - `sft1ep`: `xoEntities = 10`, `childUniqueEntities = 27`
  - `dpo-attn`: `xoEntities = 11`, `childUniqueEntities = 27`
  - `dpo-attn-v2`: **`xoEntities = 11`**, **`childUniqueEntities = 30`** (`sp_p3_brief` `childEnt` improved `3 -> 6`)
- **Unseen Gate B totals (`7` tasks):**
  - `sft1ep`: **`xoEntities = 31`**, `childUniqueEntities = 33`
  - `dpo-attn`: `xoEntities = 30`, `childUniqueEntities = 33`
  - `dpo-attn-v2`: **`xoEntities = 23`**, `childUniqueEntities = 33` (regressed `-8` / `-25.8%` vs `sft1ep`, driven by `hos_unseen_7337_brief` dropping from `10` to `3` XO citations)
- **End-to-end idle latency (`11` XO tasks, `25` child calls):**
  - `sft1ep`: XO `p50=50.5s`, `mean=45.4s`, `max=65.6s` | Child `p50=33.7s`, `mean=29.4s`, `max=42.7s`
  - `dpo-attn`: XO `p50=45.6s`, `mean=44.8s`, `max=65.6s` | Child `p50=34.0s`, `mean=29.1s`, `max=39.9s`
  - `dpo-attn-v2`: XO **`p50=43.3s`**, `mean=45.1s`, `max=64.8s` | Child `p50=35.3s`, `mean=29.6s`, `max=41.1s`
- **Sea Power `DRAFT_ORDERS` counts (`<= 3` cap):**
  - `sft1ep`: **`5, 6, 4`** (`sp_p1`: `2` `MOVE_UNIT` + `2` `DIRECTIVE` + `1` `ATTACK_TARGET`; `carriers`: `4` `MOVE_UNIT` + `2` `DIRECTIVE`; `belgrano`: `3` `DIRECTIVE` + `1` `MOVE_UNIT`)
  - `dpo-attn`: **`5, 5, 4`**
  - `dpo-attn-v2`: **`6, 6, 4`** (`sp_p1` covered `'Advance SE for Breakout'` alongside engagement and standoff, but still emitted `6` total orders; `sp_unseen_carriers_orders` emitted `4` `'Forward * Reconnaissance'` `MOVE_UNIT` orders across `own-1`/`own-3`/`own-28`/`own-37` + `2` `DIRECTIVE`s; all three runs exceeded `<= 3`)

### 4.2 Hex of Steel `draft_orders` (`eval_hos_draft_orders.py`, 3 tasks)

| Task ID | `sft1ep` (`Wall`, `Ord`, kinds, `moveDest`) | `dpo-attn` (`Wall`, `Ord`, kinds, `moveDest`) | `dpo-attn-v2` (`Wall`, `Ord`, kinds, `moveDest`) |
| :--- | :--- | :--- | :--- |
| `hos_combat_orders` | `80.4s`, **`8`** (`4` DIR, `3` RESUPPLY, `1` MOVE), `1/1` | `78.2s`, **`7`** (`3` DIR, `2` RESUPPLY, `2` MOVE), `2/2` | `85.5s`, **`9`** (`4` DIR, `4` RESUPPLY, `1` MOVE), `1/1` |
| `hos_unseen_7337_orders` | `59.9s`, **`4`** (`1` DIR, `2` MOVE, `1` RESUPPLY), `2/2` | `59.5s`, **`5`** (`2` DIR, `3` MOVE), `3/3` | `60.7s`, **`5`** (`2` DIR, `2` MOVE, `1` RESUPPLY), `2/2` |
| `hos_unseen_6495_orders` | `73.5s`, **`6`** (`3` DIR, `1` RESUPPLY, `2` MOVE), `2/2` | `80.2s`, **`8`** (`4` DIR, `2` RESUPPLY, `2` MOVE), `2/2` | `74.6s`, **`8`** (`4` DIR, `2` RESUPPLY, `2` MOVE), `2/2` |

All `3/3` HoS tasks succeeded cleanly on `dpo-attn-v2` with `0` schema errors, `0` duplicate topics, and valid `destination` payloads on all `5/5` `MOVE_UNIT` orders (`1/1`, `2/2`, `2/2`). However, order counts increased slightly (`9, 5, 8` vs `8, 4, 6` for `sft1ep`), with repeated multi-order targeting (`-1999243537`, `-618251354`, `572601971` on `hos_combat_orders`; `251543263` on `hos_unseen_7337_orders`; `842978948` on `hos_unseen_6495_orders`).

---

## 5. Verdict & Root-Cause Diagnosis

### Verdict: **Hold Promotion (Keep `sft1ep` Installed as `inkling-2-mini-wargaming`)**

While `dpo-attn-v2` cleared every functional, safety, frozen-regression (`12/12`, `12/12`, `23/23`), completion (`11/11` Gate A+B, `3/3` HoS `SUCCEEDED`), tensor-invariance (`moe=96 max_diff=0.0`), and DFlash2 (`p50=0.705`) check with zero OOMs or crashes, it **does not outperform the installed `sft1ep` baseline** on `d44168f`:

1. **Unseen XO entity recall regressed (`31 -> 23`):** On `hos_unseen_7337_brief`, `dpo-attn-v2` dropped from `10` XO entities (`sft1ep` and `dpo-attn`) to `3`, mirroring the child assessments rather than citing the XO's `10/78` supplied contact observations. Meanwhile, `dpo-attn-v2` validation loss/accuracy was substantially noisier than `dpo-attn` (`eval_loss=0.626`, `eval_acc=70%`, `margin=+0.284` vs `dpo-attn`'s `eval_loss=0.345`, `eval_acc=95.7%`, `margin=+1.029`).
2. **Competing DPO objectives on order count (`6, 6, 4` on Sea Power; `9, 5, 8` on HoS):** Blending `100` `synthetic:concrete_orders_vs_directive_only` pairs (which penalize sparse/directive-only completions) alongside `120` `synthetic:duplicate_order` pairs reinforced emitting *more* concrete orders across the board (`9` orders on `hos_combat_orders`, `6` on `sp_p1_orders`, `6` on `sp_unseen_carriers_orders`) instead of suppressing redundant XO additions (`draft_orders: []` when child staffs already covered units).
3. **Child dense-capture recall (`hos_unseen_7337_brief chEnt=3`):** Remained identical (`3`) across `sft1ep`, `dpo-attn`, and `dpo-attn-v2` on `d44168f`, confirming this remaining gap is harness/child-prompt-budgeted rather than attention DPO weight drift.

### Recommended Follow-Up
1. **Rebalance Phase-2 v3 DPO pairs cleanly:** Separate `DRAFT_ORDERS` consolidation pairs (`XO draft_orders: []` or `<= 3` total vs redundant XO additions on top of `d44168f` child drafts) from `concrete_orders_vs_directive_only` (limit that contrast to `0`-concrete-order failure cases rather than general playthrough turns), and weight clean high-entity-recall `CONTACT_INFORMATION_GAP` briefing pairs so `eval_acc` returns toward `>= 85–90%`.
2. **Optional manual installation (`dpo-attn-v2` artifact preserved on `tycho`, NOT promoted):**
   ```bash
   # Only if you explicitly want to test dpo-attn-v2 as the default service later:
   sudo install -o llama-cpp -g llama-cpp -m 0640 \
     ~ncwade/inkling-train/outputs/pilot/dpo-attn-v2/merged-gguf/Inkling-2-Mini-Pilot-DPO-Attn-V2-Q4_K_M-UD.gguf \
     /var/lib/llama-cpp/models/Inkling-2-Mini-Pilot-DPO-Attn-V2-Q4_K_M-UD.gguf
   ```
