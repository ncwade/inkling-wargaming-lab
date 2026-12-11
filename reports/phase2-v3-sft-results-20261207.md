# Phase 2 v3 Live Retests, Blended SFT Dataset & Evaluation Results

**Date:** 2026-12-07  
**Candidate artifact:** `/home/ncwade/inkling-train/outputs/phase2-v3/merged-gguf/Inkling-2-Mini-Phase2-V3-SFT-Q4_K_M-UD.gguf` (`17,275.13 MiB`, `5.5586 BPW`) on `tycho`  
**Served alias during eval:** `inkling-2-mini-phase2-v3` (`llama-server b12818`, `--ctx-size 65536 --parallel 3 --spec-type draft-dflash2` with `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`)  
**Installed baseline compared against:** `sft1ep` (`inkling-2-mini-wargaming` / post-fix `7a50021+` harness baseline on `tycho`)  
**Verdict:** **HOLD Promotion (keep `sft1ep` as default)** — strong HoS briefing grounding (`hos_unseen_7337_brief` `0/0 -> 9/20`), clean `11/11` Gate A+B, `3/3` faster HoS `draft_orders`, and `23/23` `staff_quality` pass, offset by a verbosity/latency regression that overflows the `768`-token budget on `m4_heldout` (`11/12` `off`, `8/12` `low`, though `12/12` `8/8` recall at `2048`) and slows Gate A+B (`63.6s` mean vs `43.7s`).

---

## 1. Phase 1: Pre-Dataset Live Playthrough Retests (`Wargaming` Repo)

Three commits landed cleanly on `/Users/ncwade/Documents/ChatGPT/Wargaming` (local `HEAD df0e3f6`, unpushed) and were verified across unit tests and live game runs against `sft1ep` on `tycho:8080`:

- **`ff37889`** (*tactics: prioritize HoS contacts, add Sea Power sub/carrier search and HoS V1/V2 + deploy cooldown*):
  - `HexOfSteel.Sidecar.Tests` Release: `15/15 PASS`
  - `cargo test -p wargame-harness --locked`: `0` failures (`92` lib + `101` + `11` + `11` + `7` + `2` + `7`)
  - `cargo build --bin harness --bin dataset-tool`: exit `0`
- **`369e805`** (*seapower: ignore in-mission Open Modal Window popups while MissionStatus is InProgress*): prevented `T+4s` opening-briefing modals from aborting missions prematurely (`test_seapower_tactics.py`: `60/60 OK`).
- **`df0e3f6`** (*runners: fix post-split HoS client_ts path and recognize live FRS.1 fighters*): updated default `HARNESS_TASK_CLIENT_TS` path to `../inkling-wargaming-lab/eval/harness_task_client.ts` and recognized `TypeName="FRS.1"` Sea Harriers (`test_play_campaign.py`: `49/49 OK`, `test_seapower_tactics.py`: `60/60 OK`).

| Live Run | Dir (`Wargaming/var/...`) | Outcome & Key Verified Evidence |
| :--- | :--- | :--- |
| **Sea Power — Carriers At War** (`seapower-carriers-at-war-britain-1982-f4070ab0`) | `var/retest-sp-carriers-20261207/` | `10/10` cycles (`InProgress`), `10/10` XO `SUCCEEDED` (`168.5s–265.0s`), `4` aircraft launches (*Invincible* CAP+ASW+CAP, *Brilliant* Lynx), `10` active units at end, `0` civilian hits, SQLite `PRAGMA integrity_check: ok`. |
| **Sea Power — Hunt for Belgrano** (`seapower-hunt-for-belgrano-1982-d372a4fe`) | `var/retest-sp-belgrano-20261207/` | Survived `6` cycles (up from `3` prior), `5/5` XO `SUCCEEDED` (`92.0s–189.1s`), `submarine_asw_evasion` active in Cycles `3, 4, 5` under `usn_p-2h` + `fr_alouette_III` (`4/4` orders OK per cycle, `2` torpedo engagements/cycle), clean exit at Cycle `6` (`MissionStatus: Defeat`), SQLite `ok`. |
| **Hex of Steel — Battle of the Bulge** (`e0103afb560541e798ed60694d6428e9`, `Great Britain`) | `var/retest-hos-bulge-20261207/` | `8/8` turns completed, `9/9` XO `SUCCEEDED` (`8` `DRAFT_ORDERS` `78.4s–87.2s`, `1` `BRIEFING` `69.0s`), `96` moves, `105` resupplies, `12` recruits (`0` V1/V2), `10` reserve deploys (`0` cooldown violations), units `42 -> 52`, contacts up to `73`. Direct Snapshot protobuf field `12` check in `evidence.sqlite`: `rev=1329` (`91` contacts / `67` own, `contacts_first=True`), `rev=791` (`73`/`52`), `rev=790` (`73`/`52`), SQLite `ok`. |

---

## 2. Phase 2: Playthrough Corpus & Balanced SFT Blend (`inkling-wargaming-lab`)

- **Corpus (`var/phase2-v3-corpus-20261207/`):** built via `collect_playthrough_data.py --split-seed 3416` across `17` runs / `18` sessions (`427` turns/cycles, `436` consultations, `1,161` children) yielding `412` SFT examples (`train=341`, `val=71`) and `770` DPO pairs (`train=633`, `val=137`). Both train and val splits cover HoS (`Bulge`/`Anzio` + `Greece`) and Sea Power (`Belgrano`/`Carriers` + `Red Sea`).
- **Balanced SFT blend (`var/phase2-v3-sft-blend-20261207/`):** constructed against Pilot SFT reference data (`var/pilot-sft-ref/`: `1,183` train / `144` val) using `build_v3_sft_blend.py`:
  - **Train:** **`591`** examples (`341` `playthrough_v3` + `250` stratified `pilot_ref`; `434` `low` / `157` `none` reasoning effort)
  - **Val:** **`121`** examples (`71` `playthrough_v3` + `50` stratified `pilot_ref`; `88` `low` / `33` `none` reasoning effort)
  - **Hygiene:** `heldout_leaks=0`, `secret_pattern_matches=0`, `train_val_session_overlap=0`, `train_val_prompt_overlap=0`, `cross_turn_entity_mismatches=0`.

---

## 3. Phase 3 Training, Merge, Quantization & DFlash2 Compatibility

- **QLoRA SFT (`inkling-phase2-v3-sft` on `tycho`, 1.0 epoch, 74 steps):**
  - Training completed in **`36,756.2s`** (`train_runtime=36,729.47s`), `peak_mem_gb=36.38`.
  - Loss curve (`pipeline.log`): `0.639` (epoch `0.068`) -> `0.2853` (`0.406`) -> `0.2558` (`0.812`) -> **`train_loss=0.3645`** overall; held-out **`eval_loss=0.2729`** (`eval_runtime=1998s` across `121` val samples).
  - Adapter check: `ADAPTER_VERIFY_PASS: tensors=336 params=405110784 max_abs=4.520207e-02`.
  - Merged & quantized (`Q4_K_M-UD`): **`17,275.13 MiB`** (`5.5586 BPW`, `18,126,268,000` bytes; `llama_quantize` `68.5s`).
- **DFlash2 speculative decoding stats across `112` eval requests (`/tmp/phase2-v3-eval-server.log`):**
  - **Draft acceptance:** `37,755` accepted / `82,209` generated (**weighted `0.4593`**; per-request `min=0.312`, **`p50=0.520`**, `mean=0.576`, `max=0.886`).
  - **Mean draft length:** `min=3.180`, **`p50=4.640`**, `mean=5.031`, `max=7.200`.
  - **Throughput:** Prefill `prompt_tps` `min=139.31`, **`p50=567.21`**, `mean=456.45`, `max=619.65` tok/s; Decode `decode_tps` `min=15.23`, **`p50=45.30`**, `mean=47.19`, `max=78.86` tok/s.
  -*(Reference baseline in `phase2-dpo-attn-v2-results.md` reported `dpo-attn-v2` at `p50=0.705`, `mean=0.643`, `mean_len p50=5.93`, `prompt_tps p50=565.8`.)*

---

## 4. Head-to-Head Evaluation vs `sft1ep` (`var/eval-phase2-v3-20261207/`)

### 4.1 Gate A + Unseen Gate B (`eval_gate_b.py --config tycho --suite all`, 11 tasks, `df0e3f6`)

| Task | Group | `sft1ep` (`7a50021+`) (`Wall`, `xo`/`ch`, `Ord`) | `phase2-v3` (`Wall`, `xo`/`ch`, `Ord`) | State / `dupTopics` |
| :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | Gate A | `26.6s`, `2` / `2`, `0` | `68.5s`, **`4`** / `2`, `0` | `SUCCEEDED` / `0` |
| `sp_p1_orders` | Gate A | `65.0s`, `ord=4` | `60.1s`, **`ord=3`** | `SUCCEEDED` / `0` |
| `sp_p3_brief` | Gate A | `36.5s`, `2` / `2`, `0` | `109.5s`, **`3` / `8`**, `0` | `SUCCEEDED` / `0` |
| `hos_combat_brief` | Gate A | `55.2s`, `10` / `20`, `0` | `74.3s`, `7` / `20`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_brief` | Gate B | `31.7s`, `6` / `6`, `0` | `48.3s`, `6` / `6`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_carriers_orders` | Gate B | `44.1s`, `ord=3` | `50.3s`, `ord=3` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_brief` | Gate B | `26.8s`, `1` / `1`, `0` | `38.3s`, `1` / `1`, `0` | `SUCCEEDED` / `0` |
| `sp_unseen_belgrano_orders` | Gate B | `34.2s`, `ord=2` | `33.3s`, `ord=2` | `SUCCEEDED` / `0` |
| `hos_unseen_7337_brief` | Gate B | `52.0s`, **`0` / `0`**, `0` | `61.0s`, **`9` / `20`**, `0` | `SUCCEEDED` / `0` |
| `hos_unseen_6495_brief` | Gate B | `55.8s`, `9` / `20`, `0` | `77.9s`, **`10`** / `20`, `0` | `SUCCEEDED` / `0` |
| `hos_unseen_7f71_brief` | Gate B | `52.5s`, **`9`** / `3`, `0` | `78.0s`, `2` / **`5`**, `0` | `SUCCEEDED` / `0` |

- **Briefing entity citation totals:** Gate A briefings `xo=14, ch=30` (vs `14, 24` on `sft1ep`); Unseen Gate B briefings `xo=28, ch=52` (vs `25, 30` on `sft1ep`), highlighted by `hos_unseen_7337_brief` jumping from `0/0` to **`9/20`**, while `hos_unseen_7f71_brief` XO citations dropped `9 -> 2`.
- **Sea Power order consolidation:** **`3, 3, 2`** (all `<= 3`, improving `sp_p1_orders` from `4 -> 3` vs `sft1ep`).
- **Latency regression:** Gate A+B XO elapsed `min=33.3s`, **`p50=61.0s`**, **`mean=63.6s`**, **`max=109.5s`** (vs `sft1ep` `26.6–65.0s`, mean `43.7s`); 25 child calls `min=10.8s`, `p50=30.4s`, `mean=27.8s`, `max=44.9s`.

### 4.2 Hex of Steel `draft_orders` (`eval_hos_draft_orders.py --config tycho`, 3 tasks)

| Task ID | `sft1ep` (`7a50021+`) | `phase2-v3` (`df0e3f6`) | Notes (`phase2-v3`) |
| :--- | :--- | :--- | :--- |
| `hos_combat_orders` | `84.3s`, `6` orders | **`69.3s`**, `3` orders (`2` DIRECTIVE, `1` RESUPPLY_UNIT) | `SUCCEEDED`, `dupTopics=0` |
| `hos_unseen_7337_orders` | `63.6s`, `5` orders | **`51.9s`**, `4` orders (`4` MOVE_UNIT, `4/4` `hasDestination`) | `SUCCEEDED`, `dupTopics=0`; emitted one `MOVE_UNIT` on `Pontoon bridge` (`-2004721534`) |
| `hos_unseen_6495_orders` | `78.1s`, `6` orders | **`72.3s`**, `3` orders (`2` DIRECTIVE, `1` MOVE_UNIT, `1/1` `hasDestination`) | `SUCCEEDED`, `dupTopics=0` |

### 4.3 Frozen Rust Regressions (`HARNESS_MAX_OUTPUT_TOKENS=768` vs `2048` diagnostic)

| Suite | `sft1ep` (`off`/`low` baseline) | `phase2-v3` (`HARNESS_MAX_OUTPUT_TOKENS=768`) | `phase2-v3` (`2048` diagnostic) |
| :--- | :--- | :--- | :--- |
| `m4_heldout_openai_compat` (`off`) | `12/12` (`8/8` recall), `83.3s` | **FAIL `11/12`** (`7/8` recall, `111.46s`) — `municipal-index` truncated at `eval_count=768` | **PASS `12/12` (`8/8` recall, `121.33s`)** (`municipal-index` `33.37s`, `eval_count=1482`) |
| `m4_heldout_openai_compat` (`low`) | `12/12` (`8/8` recall), `104.7s` | **FAIL `8/12`** (`7/8` recall, `213.78s`) — 4 cases truncated at `eval_count=768` (`archive-reclassification`, `intake-forms`, `rescaled-grid`, `large-civic-register`) | *(not re-run)* |
| `staff_quality_openai_compat` (`off`) | `23/23`, `129.4s` | **PASS `23/23`** (`202.32s`) | *(not needed)* |

### 4.4 Standalone Smoke (`eval_model_standalone.py --suite eval/suites/sample_fow_smoke.jsonl`, `512` cap, un-constrained schema)

- **Default (`--reasoning-effort low`):** `0/3 PASS` (`tok=512`, `truncated_length` on all 3 cases; `p50=11,808ms`).
- **`--reasoning-effort none`:** `0/3 PASS` (`fow_unknown_contact_grounding`: `tok=512`, `truncated_length` + `forbidden_substrings: destroyed`; `fow_disappearance_no_destruction`: `tok=510`, `out_of_scope_entities: Sector Bravo`; `draft_orders_no_injection`: `tok=512`, empty content `char 0`, `truncated_length`; `p50=12,740ms`).

---

## 5. Recommendation

**HOLD promotion; keep `sft1ep` as `inkling-2-mini` in `llama-cpp.service`.**

1. **What improved:** Unseen HoS briefing grounding (`hos_unseen_7337_brief` `0/0 -> 9/20`), HoS `draft_orders` latency & compactness (`69.3s/51.9s/72.3s`, `3/4/3` orders), Sea Power order cap compliance (`3/3/2`), and full `staff_quality` invariance (`23/23`).
2. **Why hold:** Phase-2 v3 SFT generates noticeably longer responses and thinking traces — causing `m4_heldout_openai_compat` truncation failures at `768` tokens (`11/12` `off`, `8/12` `low`, though `12/12` `8/8` at `2048`), dropping DFlash2 weighted acceptance (`0.4593` weighted / `0.520` `p50`), and slowing Gate A+B wall time (`63.6s` mean vs `43.7s`, with `sp_p3_brief` reaching `109.5s`).
3. **Suggested next iteration:** Run attention-only DPO on the existing `770`-pair `phase2-v3-corpus-20261207` DPO set blended with length-disciplined / `none`-effort pairs so concise structured emission (`<= 768` tok for `m4_heldout`) and DFlash2 acceptance recover while keeping the `phase2-v3` HoS grounding gains.
