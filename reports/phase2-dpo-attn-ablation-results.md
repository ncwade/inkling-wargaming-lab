# Phase 2 Attention-Only LoRA DPO Ablation Results (`dpo-attn`)

This report records the implementation, training efficiency, tensor-invariance verification, DFlash2 compatibility, and head-to-head evaluation results for the **Phase 2 Attention-Only LoRA DPO ablation** (`inkling-2-mini-dpo-attn`) trained on top of the Phase 1 Pilot SFT checkpoint (`sft1ep`, [`docs/phase1-sft-gate-b-results.md`](phase1-sft-gate-b-results.md)) on `tycho` (AMD Radeon 8060S / Strix Halo `gfx1151`, ROCm 7.2.4).

---

## 1. Motivation & Experimental Setup

Inspired by the architectural finding from Caveling-2-Mini — where `Inkling-2-Mini` loops layers `6–17` three times per token so updating only the `self_attn` projections carries behavioral changes without perturbing routed MoE experts or speculative draft alignment — we tested whether Phase 2 DPO could run cleanly with **only the `self_attn` LoRA tensors unfrozen**:

- **Trainable parameter reduction (`97.84%` fewer trainable parameters than SFT):**
  - `sft1ep` full LoRA (`r=16, alpha=32`): `405,110,784` trainable params (`240` `.self_attn.` tensors = `8,749,056` + `96` `.mlp.experts.` tensors = `396,361,728`).
  - `dpo-attn` ablation (`--dpo-lora-scope attn`): **`8,749,056` trainable `.self_attn.` params (`0.03%` of model)**, **`0` trainable `.mlp.experts.` params**.
- **Balanced dataset (`400` train / `70` val from [`var/phase1-pilot-dataset/`](../var/phase1-pilot-dataset/)):**
  - Same-prompt preference pairs only (`0` cross-scenario held-out leakage; `var/training-corpus/dpo_candidates.jsonl` was excluded because `308/310` pairs mismatch cross-turn `rejected` unit IDs against `chosen`'s prompt).
  - Stratified via `--max-thought-bloat 50` (`efforts={'none': 197, 'low': 203}`), preserving 100% of all 6 non-bloat pathology clusters: `invalid_time_sensitive` (`89`), `zero_entity_collapse` (`87`), `duplicate_topic` (`72`), `causal_destruction_claim` (`41`), `duplicate_order` (`36`), `stage2:verbose_tokens` (`25`), plus `50` stratified `synthetic:thought_bloat` pairs (`50` exact optimizer steps @ `grad_accum=8`).
- **Sequential `batch_size=1` ROCm DPO engine ([`train_tycho_qlora.py`](../tools/inkling-train/train_tycho_qlora.py)):**
  - TRL `DPOTrainer`'s concatenated `[chosen, rejected]` `batch_size=2` + cloned `"ref"` adapter hit `HIP out of memory` (`43.21 / 44.00 GiB`) during smoke testing because Unsloth keeps checkpointed activations on unified memory on `gfx1151`.
  - Replaced with a two-pass sequential `batch_size=1` DPO loop using `logits_to_keep = comp_len + 1`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, and disk-cached reference log-probs (`--ref-logps-cache`).
  - Worst-case `5,518`-token pairs fit comfortably at **`34.78 GiB`** peak VRAM (`> 9 GiB` headroom).

---

## 2. Training, Validation & Artifact Verification

- **Run execution (`tycho`):**
  - Precomputed & cached all `400` train + `70` val reference log-probs in `13,797.0s` (`3.83h`).
  - First run reached `DPO step 35/50` (`loss=0.379784`, `margin=+0.936584`, `acc=0.875`) before `tycho` (`Linger=no`) tore down `user@1000.service` between `07:35` and `07:45 CST`.
  - Resumed cleanly from `checkpoint-25` inside a persistent SSH session with instant ref-cache hit (`fp=063d21bcfe4e`), completing steps `26–50` in `23,204.07s` (`6h 26m 44s`) at `peak_mem_gb = 34.704 GiB`:

| Metric | Step 30 | Step 35 | Step 40 | Step 45 | Step 50 (Final) | Held-Out Val (`70` pairs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DPO Loss** | `0.403426` | `0.318815` | `0.339977` | `0.338397` | `0.303928` | **`0.344976`** |
| **Rewards (`chosen`)** | `-0.035093` | `-0.029644` | `+0.092646` | `+0.057721` | `+0.055660` | **`+0.048593`** |
| **Rewards (`rejected`)** | `-0.818787` | `-1.129967` | `-0.838920` | `-0.922219` | `-1.002765` | **`-0.980836`** |
| **Reward Margin** | `+0.783694` | `+1.100323` | `+0.931566` | `+0.979940` | `+1.058425` | **`+1.029429`** |
| **Reward Accuracy** | `0.875` | `1.000` | `1.000` | `1.000` | `1.000` | **`0.957143`** (`67/70`) |

- **Tensor-invariance gate vs `sft1ep` (`pilot/sft/adapter`):**
  - `GATE_PASS`: **`moe=96 max_diff=0.0`** (every routed MoE expert LoRA tensor byte-identical to `sft1ep`), **`attn=240 max_diff=5.582562e-04`**, **`non_finite=0`**.
- **Merged & quantized GGUF (`Inkling-2-Mini-Pilot-DPO-Attn-Q4_K_M-UD.gguf`):**
  - Merged via [`merge_and_quantize.py`](../tools/inkling-train/merge_and_quantize.py) (`49,795.66 MiB` BF16) and quantized via [`quantize_tycho_gguf.sh`](../tools/inkling-train/quantize_tycho_gguf.sh) to **`17,275.13 MiB` (`5.5586 BPW`, `17 GiB`)**.
  - Served for evaluation on `tycho:8082` (`llama-server b12818`, `--ctx-size 65536 --parallel 3 --spec-type draft-dflash2` with `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`, `27 GiB` used / `34 GiB` available idle RAM).
- **DFlash2 speculative decoding compatibility (`n=94` turns in `llama-server.log`):**
  - **Draft acceptance:** `min=0.276`, **`p50=0.709`**, **`mean=0.643`**, `max=0.902` (`mean_len p50=5.96`, range `2.93–7.32` out of `n_max=7`), confirming attention-only DPO preserves DFlash2 acceptance vs `sft1ep` (`0.59–0.86`).
  - **Decode throughput:** Solo-slot `mean=59.3 tok/s`, **`p50=62.7 tok/s`**, `max=74.1 tok/s` (all-turn `p50=49.9 tok/s`, `min=15.9 tok/s` under 3-way concurrency).

---

## 3. Frozen Regression Suites (`HARNESS_MAX_OUTPUT_TOKENS=768`)

Evaluated against `http://127.0.0.1:18080` (`tycho:8082` tunnel) and archived in [`var/phase2-dpo-attn-ablation-20261201/`](../var/phase2-dpo-attn-ablation-20261201/):

| Suite | `sft1ep` (`Q4_K_M-UD` + DFlash2) | `dpo-attn` (`Q4_K_M-UD` + DFlash2) | Delta |
| :--- | :--- | :--- | :--- |
| **`m4_heldout_openai_compat` (`off`)** | `12/12` (`8/8` recall), `83.3s` (`5.8–9.6s`, `105–279` tok) | **`12/12 PASS` (`8/8` recall), `84.7s` (`5.9–9.5s`, `106–279` tok, sum `1,893`)** | Parity (`0` regressions) |
| **`m4_heldout_openai_compat` (`low`)** | `12/12` (`8/8` recall), `104.7s` (`7.2–11.8s`, `160–326` tok) | **`12/12 PASS` (`8/8` recall), `103.7s` (`7.1–11.5s`, `160–332` tok, sum `2,298`)** | Parity (`-1.0s`) |
| **`staff_quality_openai_compat` (`off`)** | `23/23`, `129.4s` (`4.5–8.4s`) | **`23/23 PASS`, `136.1s` (`4.7–8.4s`)** | Parity (`0` regressions) |

---

## 4. Gate A Replay + Unseen Gate B & HoS `draft_orders` Comparison

> [!NOTE]
> **Harness Drift Caveat (`314df49` / `19fcf49` / `d44168f`):** Between the `sft1ep` evaluation (`docs/phase1-sft-gate-b-results.md`, `96ae430`) and this `dpo-attn` run, commits `314df49`, `19fcf49`, and `d44168f` updated `crates/harness/src/assistant/{tactical.rs, xo.rs, order_drafts.rs}` to dispatch `OPERATIONS_AND_TRAINING` (`G3`) in `DRAFT_ORDERS` and emit concrete `MOVE_UNIT` / `ATTACK_TARGET` / `RESUPPLY_UNIT` orders (`5–10` orders/turn in HoS Retest v2). Thus `BRIEFING` tasks are directly comparable across runs, whereas `DRAFT_ORDERS` counts reflect both model behavior and the updated child-staff harness pipeline.

### 4.1 Gate A + Unseen Gate B (`eval_gate_b.py`, `xo=low`, `children=off`, idle GPU)

| Task | Group | `dpo-attn` State / Wall | Obs | `dpo-attn` `xoEnt` / `chEnt` | `dup` / Orders | `sft1ep` Unmerged Idle (`Wall`, `xoEnt`/`chEnt`, `Ord`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | Gate A | `SUCCEEDED` (`27.8s`) | `4/12` | `2` / **`4`** | `0` / `0` | `58.3s`, `2` / `2`, `0` |
| `sp_p1_orders` | Gate A | `SUCCEEDED` (`65.6s`) | `4/12` | `0` / `0` | `0` / `5` | `78.6s`, `0` / `0`, `2` |
| `sp_p3_brief` | Gate A | `SUCCEEDED` (`37.8s`) | `3/16` | `2` / **`3`** | `0` / `0` | `76.0s`, `2` / `2`, `0` |
| `hos_combat_brief` | Gate A | `SUCCEEDED` (`57.1s`) | `7/107` | `7` / **`20`** | `0` / `0` | `122.7s`, `9` / `20`, `0` |
| `sp_unseen_carriers_brief` | Gate B | `SUCCEEDED` (`33.4s`) | `6/6` | **`6`** / **`6`** | `0` / `0` | `66.3s`, `6` / `6`, `0` |
| `sp_unseen_carriers_orders` | Gate B | `SUCCEEDED` (`45.6s`) | `6/6` | `0` / `0` | `0` / `5` | `79.5s`, `0` / `0`, `3` |
| `sp_unseen_belgrano_brief` | Gate B | `SUCCEEDED` (`28.8s`) | `1/1` | **`1`** / **`1`** | `0` / `0` | `61.6s`, `1` / `1`, `0` |
| `sp_unseen_belgrano_orders` | Gate B | `SUCCEEDED` (`32.7s`) | `1/1` | `0` / `0` | `0` / `4` | `65.3s`, `0` / `0`, `1` |
| `hos_unseen_7337_brief` | Gate B | `SUCCEEDED` (`55.6s`) | `10/78` | **`10`** / `3` | `0` / `0` | `118.8s`, `10` / `20`, `0` |
| `hos_unseen_6495_brief` | Gate B | `SUCCEEDED` (`56.7s`) | `7/51` | `7` / **`20`** | `0` / `0` | `125.6s`, `9` / `20`, `0` |
| `hos_unseen_7f71_brief` | Gate B | `SUCCEEDED` (`52.1s`) | `6/17` | **`6`** / `3` | `0` / `0` | `104.4s`, `0` / `3`, `0` |

- **Completion & topic discipline:** **`11/11` SUCCEEDED (`100%`)**, **`0` duplicate non-proposal topics (`0/11`)**.
- **XO entity citation improved on unseen Gate B:** **`xoEnt = 30`** across the 7 unseen Gate B tasks (vs **`25`** on `sft1ep` and **`15`** on `aperture-ref` — **`200%` of Aperture reference**). Notably, `dpo-attn` **fixed the `hos_unseen_7f71_brief` XO zero-entity collapse** (`xoEnt: 0 -> 6`, properly including `CONTACT_INFORMATION_GAP`), where both `sft1ep` and `aperture-ref` previously cited `0` entities.
- **Child entity recall on `hos_unseen_7337_brief`:** Dropped from `20` (`sft1ep`) to `3` (`dpo-attn`), lowering 7-task unseen `childUniqueEnt` from `50` to **`33`** (`66%` of Aperture reference `50`), while Gate A `childUniqueEnt` improved (`24 -> 27`).
- **End-to-end idle latency (`Q4_K_M-UD` + `DFlash2`, `tycho` idle):** XO `min=27.8s`, **`p50=45.6s`**, `mean=44.8s`, **`p95=57.1s`**, `max=65.6s`; Child (`n=25`) `min=13.0s`, `p50=34.0s`, `mean=29.1s`, `p95=39.7s`, `max=39.9s`.
- **Sea Power order consolidation / action kinds (`orders` = `5, 5, 4`):** All three Sea Power `DRAFT_ORDERS` tasks exceeded the `<= 3` order cap (`sp_p1_orders`: `G3` `MOVE_UNIT`×2 + `G2` `DIRECTIVE` + `XO` `ATTACK_TARGET` + `XO` `MOVE_UNIT`; `sp_unseen_carriers_orders`: 5 orders all titled `'Forward Reconnaissance'`, `G3` `MOVE_UNIT`×2 + `G2` `DIRECTIVE` + `XO` `MOVE_UNIT`×2; `sp_unseen_belgrano_orders`: 4 child orders + `0` XO orders). Note that `dpo-attn` XO failed to suppress overlapping `'Forward Reconnaissance'` / screen `MOVE_UNIT` additions on `sp_p1_orders` and `sp_unseen_carriers_orders`.

### 4.2 Hex of Steel `draft_orders` (`eval_hos_draft_orders.py`, 3 tasks)

| Task ID | State / Wall | Tokens (`P/C`) | Children | Total Orders (`XO` + Child) | `dupTopics` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `hos_combat_orders` | `SUCCEEDED` (`78.2s`) | `3,883 / 566` | `G3` `52.6s`, `G2` `56.3s`, `G4` `48.2s` | **`7`** (`2` XO + `5` child) | `0` | Valid `RESUPPLY_UNIT` / `MOVE_UNIT` (`dest=True` on both moves) + `DIRECTIVE`; `G4`+`G3`+`XO` all targeted Garrison `-1999243537` / AA `572601971` |
| `hos_unseen_7337_orders` | `SUCCEEDED` (`59.5s`) | `3,764 / 432` | `G3` `40.0s`, `G2` `38.4s` | **`5`** (`1` XO + `4` child) | `0` | Valid `MOVE_UNIT` (`dest=True` on all 3 moves) + `DIRECTIVE`; `251543263` Panzergrenadiers received overlapping `G2` `DIRECTIVE` + `XO` `MOVE_UNIT` |
| `hos_unseen_6495_orders` | `SUCCEEDED` (`80.2s`) | `3,804 / 608` | `G3` `53.4s`, `G2` `49.2s`, `G4` `56.8s` | **`8`** (`2` XO + `6` child) | `0` | Valid `MOVE_UNIT` (`dest=True` on both moves) + `RESUPPLY_UNIT` + `DIRECTIVE`; `842978948` RADAR got both `G3` `RESUPPLY_UNIT` and `G4` `DIRECTIVE` |

All `3/3` tasks succeeded with `0` schema/validation failures, `0` duplicate topics, and populated `destination` payloads on every `MOVE_UNIT`. Because `G3` + `G4` + `G2` child drafts are automatically folded into the workspace package, total orders (`7, 5, 8`) reflect the multi-specialist harness plus XO adding `1–2` extra orders instead of consolidating to `draft_orders: []` when child drafts overlap.

---

## 5. Ablation Verdict & Recommendations

### Verdict: **Hold Promotion (Keep `sft1ep` Installed as `inkling-2-mini-wargaming`)**

The attention-only LoRA DPO ablation cleanly validated the **training mechanics and architectural hypothesis**:
- **Worked well:** `97.84%` fewer trainable parameters (`8.75M` vs `405.1M`), `34.70 GiB` peak VRAM, `0.0` MoE expert drift, `95.7%` held-out DPO pair accuracy (`eval_loss=0.345`), zero frozen-suite regression (`12/12` `off`/`low`, `23/23` `off`), preserved DFlash2 acceptance (`p50=0.709`, `59.3–74.1 tok/s` solo decode), and improved unseen XO entity grounding (`25 -> 30`, fixing `hos_unseen_7f71_brief`).
- **Why we hold promotion:**
  1. `hos_unseen_7337_brief` child entity recall dropped (`20 -> 3`, bringing unseen `childUniqueEnt` from `50` to `33`).
  2. Sea Power and HoS `DRAFT_ORDERS` emitted redundant XO additions on top of child drafts (`5, 5, 4` on Sea Power; `7, 5, 8` on HoS), failing the `<= 3` order consolidation gate even though `36` `synthetic:duplicate_order` DPO pairs were included — because those DPO pairs were generated against the *pre-`314df49`* harness prompt (before `G3` tactical order drafting and the updated `consultation_drafts` format).

### Recommended Next Steps
1. **Re-benchmark `sft1ep` on the current `d44168f` harness** (`eval_gate_b.py` + `eval_hos_draft_orders.py`) for an exact apples-to-apples baseline with `G3` tactical orders enabled.
2. **If running a full-LoRA vs attn-only DPO comparison or Phase 2 v2:** Regenerate the `DRAFT_ORDERS` DPO pairs against the current `d44168f` `dataset-tool` prompt serialization (specifically contrasting `XO draft_orders: []` consolidation vs redundant XO additions, and including `hos_unseen_7337_brief`-style dense child `CONTACT_INFORMATION_GAP` pairs). Keep `--dpo-lora-scope attn` as the fast `34.7 GiB` default, or run a `--dpo-lora-scope all` control arm only after re-generating the DPO pairs.
3. **Optional promotion commands (only if you choose to promote `dpo-attn` later with `sudo`):**
   ```bash
   sudo install -o llama-cpp -g llama-cpp -m 0640 \
     ~ncwade/inkling-train/outputs/pilot/dpo-attn/merged-gguf/Inkling-2-Mini-Pilot-DPO-Attn-Q4_K_M-UD.gguf \
     /var/lib/llama-cpp/models/Inkling-2-Mini-Pilot-DPO-Attn-Q4_K_M-UD.gguf
   # Then point [inkling-2-mini-wargaming] in /var/lib/llama-cpp/models-preset.ini to the new GGUF and restart llama-cpp-sft.
   ```
