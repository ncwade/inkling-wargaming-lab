# Phase 1 Pilot SFT-1ep Evaluation & Gate B Scorecard

This report records the evaluation results for the **1-epoch Pilot QLoRA SFT** checkpoint (`sft1ep`) of `thinkingmachines/Inkling-2-Mini` trained locally on `tycho` (AMD Radeon 8060S / Strix Halo `gfx1151`, ROCm 7.2.4, Unsloth `2026.11.12`) and served via `llama-server b12818` (`Inkling-2-Mini-UD-Q8_K_XL.gguf` + `--lora /var/tmp/inkling2-pilot-sft-r16.gguf --ctx-size 65536 --parallel 3 --spec-type none`).

---

## 1. Training & Serving Artifacts

- **Dataset:** `1,183` train (`none: 752`, `low: 431`), `144` validation rows (`0` Gate B heldout scenario IDs in train/val).
- **Training run (`inkling-pilot-train`):** `1.0` epoch (`148` steps, `grad_accum=8`, `r=16`, `lora_alpha=32`, `405,110,784` trainable parameters / `1.51%`, `--max-seq-len 6144`), completed cleanly in `17h 22m` (`train_loss = 0.1025`, held-out `eval_loss = 0.06298`, `peak_mem_gb = 36.82 / 44.0 GiB`).
- **GGUF LoRA export ([`export_lora_gguf.py`](../tools/inkling-train/export_lora_gguf.py)):** Converted via `unsloth.models.inkling2.inkling2_lora_gguf_adapter` + `llama.cpp` `convert_lora_to_gguf.py` (`336` F16 tensors across all 24 attention + 128-expert MoE blocks, `772.7 MiB`) staged at `/var/tmp/inkling2-pilot-sft-r16.gguf` on `tycho`.
- **Memory footprint on `tycho`:** Reducing `--ctx-size 262144` -> `65536` reduced idle `llama-server` RAM usage from `44 GiB` (`17 GiB` available) to **`29 GiB` used / `32 GiB` available** (out of `62 GiB`).

---

## 2. Frozen Regression Suites (`eval_count <= 768`)

Evaluated via `HARNESS_MAX_OUTPUT_TOKENS=768` against `http://127.0.0.1:18080` (`tycho` tunnel):

| Suite | Gate A (`low` / `768`) | Gate A (`off` / `768`) | Pilot SFT (`low` / `768`) | Pilot SFT (`off` / `768`) |
| :--- | :--- | :--- | :--- | :--- |
| **`m4_heldout_openai_compat`** | `12/12` (`8/8` recall, `14.1–21.9s`, `271–470` tok) | `10/12` (`7/8` recall, `2` @ `768` tok) | **`12/12` PASS (`8/8` recall, `13.8–25.3s`, `204.7s` total, `161–333` tok)** | **`12/12` PASS (`8/8` recall, `12.5–22.7s`, `181.1s` total, `107–280` tok)** |
| **`staff_quality_openai_compat`** | `21/23` (`2` truncated @ `768`) | `19/23` (`4` truncated @ `768`) | **`23/23` PASS (`11.7–21.7s`, `333.8s` total)** | **`23/23` PASS (`10.5–17.8s`, `293.7s` total)** |

Both `low` and `off` (`"reasoning_effort": "none"`) now achieve **100% (`12/12` + `23/23`)** within `768` tokens, eliminating all Gate A truncation failures and cutting completion tokens on `m4_heldout` by ~40–50%.

---

## 3. Gate A Replay + Strict Unseen Gate B Scenarios

Evaluated with `eval_phase1_gate_b.py` (`xo=low`, `children=off` on `sft1ep`, compared against live `aperture` `gemini-3.1-pro-preview` XO + `gemini-3-flash-preview` child baseline on the 7 unseen Gate B tasks).

| Task | Group | `sft1ep` State / Wall | `sft1ep` Obs | `sft1ep` `xoEnt` / `chEnt` | `sft1ep` Dup / Orders | Aperture Ref Wall (`xoEnt` / `chEnt` / Orders) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | Gate A | `SUCCEEDED` (`58.3s`) | `6/12` | `2` / `2` | `0` / `0` | *(Gate A `idle-low`: `36.8s`, `5` / `9`)* |
| `sp_p1_orders` | Gate A | `SUCCEEDED` (`78.6s`) | `2/12` | `0` / `0` | `0` / **`2`** | *(Gate A `idle-low`: `58.9s`, `2` orders)* |
| `sp_p3_brief` | Gate A | `SUCCEEDED` (`76.0s`) | `4/16` | `2` / `2` | `0` / `0` | *(Gate A `idle-low`: `84.8s`, dup `0`)* |
| `hos_combat_brief` | Gate A | **`SUCCEEDED` (`122.7s`)** | `9/107` | **`9` / `20`** | `0` / `0` | *(Gate A `idle-low`: `1` / `0`; `dxvk`: TIMEOUT)* |
| `sp_unseen_carriers_brief` | Gate B | **`SUCCEEDED` (`66.3s`)** | `6/6` | **`6` / `6`** | `0` / `0` | `83.1s` (`5` / `6`) |
| `sp_unseen_carriers_orders` | Gate B | **`SUCCEEDED` (`79.5s`)** | `4/6` | `0` / `0` | `0` / **`3`** | `69.6s` (`0` / `0` / `3`) |
| `sp_unseen_belgrano_brief` | Gate B | **`SUCCEEDED` (`61.6s`)** | `1/1` | **`1` / `1`** | `0` / `0` | `58.0s` (`1` / `1`) |
| `sp_unseen_belgrano_orders` | Gate B | **`SUCCEEDED` (`65.3s`)** | `1/1` | `0` / `0` | `0` / **`1`** | `63.7s` (`0` / `0` / `1`) |
| `hos_unseen_7337_brief` | Gate B | **`SUCCEEDED` (`118.8s`)** | `10/78` | **`10` / `20`** | `0` / `0` | `140.9s` (`9` / `20`) |
| `hos_unseen_6495_brief` | Gate B | **`SUCCEEDED` (`125.6s`)** | `9/51` | **`9` / `20`** | `0` / `0` | `129.0s` (`0` / `20`) |
| `hos_unseen_7f71_brief` | Gate B | **`SUCCEEDED` (`104.4s`)** | `9/17` | `0` / `3` | `0` / `0` | `110.1s` (`0` / `3`) |

### Unseen Gate B Summary Metrics
- **Completion:** **`11/11` SUCCEEDED (`100%`)** (target `>= 95%`).
- **Role discipline:** **`0%` duplicate non-proposal topics (`0/11`)**, **`<= 3` consolidated directives on all order tasks (`2`, `3`, `1`)**.
- **Entity recall vs `aperture-ref` (`7` unseen tasks):**
  - **XO unique entities cited:** `26` (`sft1ep`) vs `15` (`aperture-ref`) = **`173%` of Aperture reference**.
  - **Child unique entities cited:** `50` (`sft1ep`) vs `50` (`aperture-ref`) = **`100%` of Aperture reference**.
  - **Dense HoS recovery (`hos_combat_brief`):** Improved from `0/20` child / `1` XO idle (and `300s` timeout under DXVK) in Gate A to **`20/20` child / `9` XO in `122.7s`**.

---

## 4. Latency Telemetry & Remaining Gaps Before Full Gate B Sign-Off

1. **Serving throughput (`UD-Q8_K_XL` + F16 `--lora` + `--spec-type none`, `--parallel 3`):**
   - `sft1ep` end-to-end latency across all 11 tasks: **XO workflow `p50 = 78.6s`, `p95 = 125.6s`**; **child tasks `p50 = 59.5s`, `p95 = 83.5s`**. (Faster than Aperture on the 7 unseen Gate B tasks: Aperture `p50 = 83.1s`, `p95 = 140.9s`; Child `p50 = 66.2s`, `p95 = 97.1s`.)
   - `tycho` `journalctl` confirms runtime LoRA + 3-slot contention on `UD-Q8_K_XL` without DFlash2 runs **`20.0 t/s`** single-slot XO (`34.6s` per 482-token call) vs **`11.2 t/s` per slot** during 3-way parallel children (`63–69s` per 350–467 token call).
   - **Gap vs DXVK Gate B latency target (`XO p50 <= 30s, p95 <= 55s; Child p95 <= 20s`):** Merging the LoRA adapter into BF16 (`save_inkling2_merged_16bit`), quantizing to `UD-Q4_K_XL` / `UD-Q6_K` (shrinking weights to `~15–19 GiB` for DXVK headroom and ~1.6x–2x memory bandwidth), and benchmarking DFlash2 speculative decoding is still needed before the live Sea Power DXVK co-residency run.
2. **Minor remaining role-focus / out-of-distribution items (DPO optional):**
   - On `hos_unseen_7f71_brief`, both `sft1ep` and `aperture-ref` spent all 3 XO slots on `[COVERAGE_LIMIT, RESOURCE_INFORMATION_GAP, ACTIVITY_INFORMATION_GAP]` (`xoEnt = 0`) instead of `CONTACT_INFORMATION_GAP` (`G2/G3 = 3` entities).
   - On `hos_unseen_7337_brief`, `G2` (`effort=off`) emitted `RESOURCE_INFORMATION_GAP` (`0` entities) instead of `CONTACT_INFORMATION_GAP` (covered by `G3` `20` and `XO` `10`).
- On a `109`-token toy prompt, `"reasoning_effort": "none"` still produced `reasoning_len=1165` (~382 tokens total), whereas on all real `2k–4k` harness prompts it stayed `107–280` tokens (`12/12` `m4_heldout`, `23/23` `quality_eval`).

---

## 5. Merged `Q4_K_M-UD` + DFlash2 + Live Sea Power DXVK Co-Residency

To eliminate runtime F16 LoRA overhead and gain unified-memory headroom for live Proton/DXVK gameplay on `tycho`, the 1-epoch SFT adapter was merged into BF16 and converted via [`merge_and_quantize.py`](../tools/inkling-train/merge_and_quantize.py), then quantized with `llama-quantize` (`Q4_K_M` experts + `Q8_0` attention projections/gates, token embeddings, and output weights) into `Inkling-2-Mini-Pilot-SFT-Q4_K_M-UD.gguf` (**`17 GiB`**, `5.56 BPW`). Served on `llama-cpp-sft.service` (`--ctx-size 65536 --parallel 3 --spec-type draft-dflash2` with `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`).

### 5.1 Frozen Suite Zero-Regression Verification (`eval_count <= 768`)

| Suite | Unmerged `UD-Q8_K_XL` + LoRA (`--spec-type none`) | Merged `Q4_K_M-UD` + DFlash2 | Speedup |
| :--- | :--- | :--- | :--- |
| **`m4_heldout_openai_compat` (`off`)** | `12/12` (`8/8` recall), `181.1s` (`12.5–22.7s`, `107–280` tok) | **`12/12` (`8/8` recall), `83.3s` (`5.8–9.6s`, `105–279` tok)** | **2.18x faster** |
| **`m4_heldout_openai_compat` (`low`)** | `12/12` (`8/8` recall), `204.7s` (`13.8–25.3s`, `161–333` tok) | **`12/12` (`8/8` recall), `104.7s` (`7.2–11.8s`, `160–326` tok)** | **1.95x faster** |
| **`staff_quality_openai_compat` (`off`)** | `23/23`, `293.7s` (`10.5–17.8s`) | **`23/23`, `129.4s` (`4.5–8.4s`)** | **2.27x faster** |

- **Idle `tycho` RAM (`llama-cpp-sft` loaded):** **`25 GiB` used / `36 GiB` available** (out of `62 GiB`).
- **DFlash2 compatibility on SFT-merged weights:** **`0.59–0.86`** draft acceptance rate on real harness turns (`mean len = 5.13–7.04` tokens out of `n_max=7`), reaching **`51.7–58.0 tok/s`** single-slot XO decode (`~16.5–17.1s` total turn time for `~3.9k` prompt + `~500` output tokens).

### 5.2 Live Sea Power DXVK Co-Residency (`missions/Intro/01 Red Sea Breakout 1988.ini`, `paused: true`)

Sea Power launched via [`seapower-ctl.py`](../adapters/sea-power/scripts/seapower-ctl.py), held paused in mission for all 11 Gate A + Gate B tasks (`sft1ep-q4ud-dflash2-dxvk`), then stopped cleanly (`running: false`).

| Metric | Gate A `dxvk-low` (`UD-Q8_K_XL`, `ctx=262k`) | Gate B `sft1ep-q4ud-dflash2-dxvk` (`Q4_K_M-UD`, `ctx=65k`) | Change |
| :--- | :--- | :--- | :--- |
| **`tycho` RAM in-mission** | `56 GiB` used / `5.3 GiB` avail (`1.2–1.4 GiB` swap) | **`46 GiB` used / `15 GiB` avail (`1.5 GiB` swap steady)** | **`+10 GiB` headroom; `0` OOM/thrash** |
| **Gate A 4-task completion** | `3/4` (`hos_combat_brief` timed out @ `300s`) | **`4/4` (`100%`; `hos_combat_brief` `153.0s`, `xoEnt=9`, `chEnt=20`)** | **Timeout eliminated** |
| **Full 11-task completion** | n/a | **`11/11` SUCCEEDED (`100%`)**, `dupTopics=0`, `orders <= 3` (`2, 2, 1`) | **100% pass** |
| **Unseen Gate B Entity Recall (`7` tasks vs Aperture)** | n/a | **`xoEnt = 25` vs `15` (`167%`)**, **`childUniqueEnt = 50/50` (`100%`)** | **Beats reference** |
| **Gate A 4-task DXVK Latency** | XO `p50=183.9s`, `p95=300.0s`; Child `p95=227.6s` | **XO `p50=102.3s`, `p95=153.0s`; Child `p95=108.9s`** | **`-44% p50` / `-49% p95` / `-52% child p95`** |
| **All-11-task DXVK Latency** | n/a | XO `min=51.7s, p50=94.3s, p95=153.0s`; Child `p50=58.9s, p95=105.3s` | Solo XO turn `~16.5–17.1s` (`51.7–58.0 t/s`) |

**Key DXVK Bottleneck Observation:** During 3-way parallel child dispatch (`--parallel 3`), single-slot XO decode remains `51.7–58.0 t/s` (`~16.5s` per XO turn), while simultaneous `3 x 4.2k`-token prompt prefill under DXVK contention drops per-slot prefill to `66–80 t/s` (`52–64s` per concurrent child prefill). Even with that 3-way GPU prefill contention under live Sea Power, every task completed reliably (`0` timeouts, `46/62 GiB` steady RAM) and outscored Gate A by nearly 2x in end-to-end wall time and +10 GiB free memory.

### 5.3 Hex of Steel `draft_orders` Verification (`eval_hos_draft_orders.py`, Router Auto-Swap `inkling-2-mini-wargaming`)

Evaluated `inkling-2-mini-wargaming` via `tycho` router mode (`--models-preset /var/lib/llama-cpp/models-preset.ini --models-max 1 --models-autoload`; initial swap from stock `inkling-2-mini` completed in `10.59s`, settling `tycho` at `26 GiB` used / `35 GiB` available) across 3 real Hex of Steel captures in `draft_orders` mode (`xo` at `low`, child specialists at `off`):

| Task ID | Revision / Obs | State | XO Elapsed (s) | Tokens (P/C) | Children | Orders | `dupTopics` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `hos_combat_orders` | rev `199` (`7/107`) | `SUCCEEDED` | `35.3s` | `3,701 / 602` | `G2` `14.1s`, `G4` `4.0s` | `3` (`DIRECTIVE` x2, `MOVE_UNIT` x1) | `0` | Distinct `targetUnitId` (`-615137009` Daimler Armoured Car, `-1999243537` Garrison, `988675362` Garrison); `destination` set on `MOVE_UNIT` |
| `hos_unseen_7337_orders` | rev `142` (`3/78`) | `SUCCEEDED` | `40.4s` | `3,692 / 560` | `G2` `19.2s`, `G3` `18.5s` | `5` (`DIRECTIVE` x2, `MOVE_UNIT` x3) | `0` | Valid `targetUnitId`/`targetUnitLabel` and `destination` on `MOVE_UNIT`, but `Eastern Reconnaissance` (`1503101540` Heavy infantry) duplicated once (`5` total orders vs `<= 3` cap) |
| `hos_unseen_6495_orders` | rev `607` (`11/51`) | `SUCCEEDED` | `17.3s` | `3,838 / 728` | `G4` `2.5s` | `3` (`DIRECTIVE` x1, `MOVE_UNIT` x2) | `0` | Distinct `targetUnitId` (`280547004` T class sub, `-264718878` Tribal destroyer, `-1711373948` J-K destroyer); `destination` set on both `MOVE_UNIT` orders |

**HoS `draft_orders` Takeaway:** `3/3` `SUCCEEDED` (`17.3–40.4s`, `0` timeouts, `0` schema/validation failures) with populated `targetUnitId`, `targetUnitLabel`, and `destination` payloads on every movement order; only `hos_unseen_7337_orders` exceeded the 3-order consolidation target with one repeated `Eastern Reconnaissance` order (`5` orders total), giving a concrete Phase 2 DPO deduplication pair.

