# Phase-2 V3 Option A2 Clean SFT — Blind Playthrough Evaluation & Corpus Report (`2026-12-11`–`2026-12-13`)

## 1. Executive Summary

We evaluated the deployed **Option A2 Clean SFT** model (`inkling-2-mini-wargaming` -> `/var/lib/llama-cpp/models/Inkling-2-Mini-Phase2-V3-A2-SFT-Q4_K_M-UD.gguf` served in `llama-server` router mode on `tycho:8080`, tunneled via `127.0.0.1:18080`, `config/specialist-models.tycho-wargaming.json`) across **22 strictly blind playthrough runs** (`16` Sea Power, `6` Hex of Steel) spanning known scenarios, unseen scenarios, and full-campaign victory attempts (`--goal` and `--standing-orders` omitted throughout):

- **All 22 run databases passed `PRAGMA integrity_check = ok` with `0` secret token leaks** across `.log` and `.jsonl` files.
- **Sea Power (`16` runs, `323` cycles):** Achieved a genuine strictly blind **Victory** on **`02 Narvik Counterattack 1985` v2** in **12 cycles** (`19m 56s` wall, `50/65` commands OK, `6/6` XO and `18/18` child tasks `SUCCEEDED`) after landing 4 scenario-agnostic tactical/weapon-fallback fixes in `adapters/sea-power/scripts/play_mission.py` (`65/65` unit tests OK). Overall Sea Power staff reliability was `283/292` (`96.9%`) XO `SUCCEEDED`, `860/876` (`98.2%`) child tasks `SUCCEEDED`, and `1,686/1,762` (`95.7%`) tactical commands OK.
- **Hex of Steel (`6` runs, `121` turns):** Achieved **`136/136` (`100%`) XO `SUCCEEDED`** (run medians `70.5–77.0s` vs Dec 7 `sft1ep` Bulge median `83.9s`), **`408/408` (`100%`) child specialist tasks `SUCCEEDED`**, and `4,201/12,777` (`32.9%`) commands applied, preserving `66` surviving units in 20-turn `Battle of the Bulge` (vs `49` for Dec 7 `sft1ep`) and expanding `54 -> 82` units in unseen `Crimea 1941`.
- **Hex of Steel Victory Gap Diagnosed:** Three multi-turn HoS victory campaigns ran without a win: `Operation Compass` stalled at `8/54` (`4/19` victory hexes) across 20 turns, while `Battle of Khalkhin Gol` ended in symmetric defeats from **both sides** — **`Allies` (USSR, 32 turns, `7` kills / `64` losses)** and **`Axis` (Japan, 28 turns, `1` kill / `33` losses)** — proving a `play_campaign.py` single-unit poke vs. HoS AI multi-unit focus-kill tactical bottleneck rather than model quality or scenario balance.
- **Training Corpus Harvested (`phase2-v4-corpus-20261211`):** Combined `--scan-var` + all 22 `a2sft-*-20261211` runs via `collect_playthrough_data.py` with `dataset-tool` prompt parity: **`32` runs / `33` sessions, `789` turns/cycles, `792` unique consultations, `2,229` child tasks -> `759` SFT candidates (`sft_train=638`, `sft_val=121`) and `1,463` same-prompt DPO preference pairs (`dpo_train=1,225`, `dpo_val=238`)**, with **`0` heldout leaks, `0` secret pattern matches, and `0` train/val session or prompt overlap**.

---

## 2. Known, Unknown & Victory Headline Comparison

| Stage | Game | Scenario | Outcome | Span | XO (`SUCCEEDED`) | XO Median Latency | Commands OK | Key Comparison / Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Known | Sea Power | `Carriers At War - Britain (1982)` | **Defeat** | `23` cycles | `20/20` | `203.8s` | `232/258` | Carrier launch & ops executed cleanly (`6 -> 8` own units) |
| Known | Hex of Steel | `Battle of the Bulge` (Germany) | `20` turns | `20` turns | `23/23` | `71.8s` | `632/2,999` | `66` surviving units vs Dec 7 `sft1ep`'s `49`; XO ~12s faster (`71.8s` vs `83.9s`) |
| Unknown | Sea Power | `02 Narvik Counterattack 1985` v1 | Stopped | `10` cycles | `10/10` | `131.8s` | `89/104` | Stopped by Wine `futex_wait_multiple` hang (`3 -> 3` units) |
| Unknown | Sea Power | `Battle of Latakia` | `25` cycles | `25` cycles | `25/25` | `227.9s` | `106/106` | `100%` command acceptance (`5 -> 5` own units) |
| Unknown | Hex of Steel | `Crimea 1941` (Germany) | `20` turns | `20` turns | `22/22` | `70.5s` | `1,313/2,761` | Army expanded `54 -> 82` units (`59` recruits, `50` deploys) |
| **Victory (SP)** | Sea Power | `02 Narvik Counterattack 1985` v2 | **Victory** | **`12` cycles** | `6/6` | `134.4s` | `50/65` | Genuine Victory after `play_mission.py` ASM priority & native salvo fixes (`19m 56s`) |
| Victory Retry 1 (HoS) | Hex of Steel | `Berlin 1945` (USSR) | Stopped | `1` turn | `1/1` | `76.2s` | `48/209` | Stopped after Turn 1: 3 large AI nations exceeded `420s` `wait_ready_quiet` threshold |
| Victory Retry 2 (HoS) | Hex of Steel | `Battle of Khalkhin Gol - Allies` (USSR) | **Defeat** | `32` turns | `36/36` | `76.2s` | `951/3,082` | `47 -> 24` units, `8 -> 3` obj; `7` kills / `64` losses (`0.1`) vs AI |
| Victory Retry 3 (HoS) | Hex of Steel | `Operation Compass - Allies` (UK) | Stalled | `20` turns | `22/22` | `74.7s` | `524/1,761` | Forces grew `25 -> 50`, but VPs flat `8 -> 8` (`4/19` hexes); triggered move/objective refactor |
| Victory Retry 4 (HoS) | Hex of Steel | `Battle of Khalkhin Gol - Axis` (Japan) | **Defeat** | `28` turns | `32/32` | `77.0s` | `733/1,965` | Post-fix move accept `29.6%` (`465/1,569`), but `1` kill / `33` losses (`0.03`) vs Soviet AI |

---

## 3. Complete 22-Run Verified Inventory (`var/a2sft-*-20261211`)

Every run directory was audited sequentially after completion (`PRAGMA integrity_check = ok`, `0` token leaks, and `assistant_tasks` decoded directly via `collect_playthrough_data.decode_assistant_task_pb`).

| Run Slug (`Wargaming/var/...`) | Game | Session ID | T/C | XO OK | Child OK | XO Med (s) | Cmds OK | Units / Obj | Snaps | Outcome | SQLite / Hygiene |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| `a2sft-hos-known-bulge-20261211` | HoS | `205ef08d11854dee9feae16c6a15c8c0` | 20 | 23/23 | 69/69 | 71.8 | 632/2,999 | 85->66 / 43->38 | 2,108 | 20T Stop | `ok` / `0` |
| `a2sft-hos-unknown-crimea-20261211` | HoS | `16a3af6d12fc40d09ca5645e2b6c5dc4` | 20 | 22/22 | 66/66 | 70.5 | 1,313/2,761 | 54->82 / 23->18 | 2,264 | 20T Stop | `ok` / `0` |
| `a2sft-hos-victory-berlin1945-20261211` | HoS | `f2926a4585554a019b0a019fd7421532` | 1 | 1/1 | 3/3 | 76.2 | 48/209 | 91->91 / 30->30 | 233 | 1T Stop | `ok` / `0` |
| `a2sft-hos-victory-compass-20261211` | HoS | `9b555e3db51f45dcb620b6f17858bbd5` | 20 | 22/22 | 66/66 | 74.7 | 524/1,761 | 25->50 / 8->8 | 1,757 | Stalled | `ok` / `0` |
| `a2sft-hos-victory-khalkhin-20261211` | HoS | `2bbfacc49d62401bb8fa516b0fe6a552` | 32 | 36/36 | 108/108 | 76.2 | 951/3,082 | 47->24 / 8->3 | 2,722 | **Defeat** | `ok` / `0` |
| `a2sft-hos-victory-khalkhin-axis-20261211` | HoS | `d28beb9a3d3845398bef263f360340e4` | 28 | 32/32 | 96/96 | 77.0 | 733/1,965 | 39->32 / 6->3 | 2,204 | **Defeat** | `ok` / `0` |
| `a2sft-sp-known-carriers-20261211` | SP | `seapower-carriers-at-war-britain-1982-884b0485` | 23 | 20/20 | 60/60 | 203.8 | 232/258 | 6->8 | 3,082 | **Defeat** | `ok` / `0` |
| `a2sft-sp-unknown-latakia-20261211` | SP | `seapower-battle-of-latakia-4b4df977` | 25 | 25/25 | 75/75 | 227.9 | 106/106 | 5->5 | 4,652 | InProgress | `ok` / `0` |
| `a2sft-sp-unknown-narvik-20261211` | SP | `seapower-02-narvik-counterattack-1985-da46d201` | 10 | 10/10 | 30/30 | 131.8 | 89/104 | 3->3 | 991 | Wine Hang | `ok` / `0` |
| `a2sft-sp-victory-breakingcontact-20261211` | SP | `seapower-breaking-contact-1982-1f8e9a98` | 24 | 20/21 | 62/63 | 159.1 | 90/90 | 4->2 | 2,698 | **Defeat** | `ok` / `0` |
| `a2sft-sp-victory-morvarid-20261211` | SP | `seapower-operation-morvarid-d9c619ef` | 22 | 17/18 | 54/54 | 133.4 | 82/82 | 5->4 | 1,883 | InProgress | `ok` / `0` |
| **`a2sft-sp-victory-narvik-v2-20261211`** | **SP** | **`seapower-02-narvik-counterattack-1985-ce07f8f8`** | **12** | **6/6** | **18/18** | **134.4** | **50/65** | **3->2** | **840** | **Victory** | **`ok` / `0`** |
| `a2sft-sp-victory-paracels-20261211` | SP | `seapower-plan-01-clash-in-the-paracels-0abb6386` | 45 | 42/42 | 126/126 | 130.8 | 376/377 | 9->7 | 5,350 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-pegasus-20261211` | SP | `seapower-better-part-of-valor-1988-69c58a42` | 5 | 5/6 | 15/18 | 166.4 | 8/10 | 2->1 | 690 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-pegasus-v2-20261211` | SP | `seapower-better-part-of-valor-1988-fc2131c3` | 6 | 5/5 | 15/15 | 161.6 | 5/13 | 2->1 | 643 | **Defeat** | `ok` / `0` |
| `a2sft-sp-victory-redsea-20261211` | SP | `seapower-01-red-sea-breakout-1988-805683c4` | 47 | 43/44 | 129/132 | 182.1 | 168/177 | 2->2 | 6,561 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-subduel-20261211` | SP | `seapower-sub-duel-denmark-strait-1985-da087c5d` | 11 | 10/11 | 30/33 | 159.7 | 12/12 | 1->1 | 1,305 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-texas-20261211` | SP | `seapower-don-t-mess-with-texas-blue-1981-8b130dd7` | 21 | 15/16 | 48/48 | 191.0 | 119/119 | 3->2 | 2,274 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-texas-v2-20261211` | SP | `seapower-don-t-mess-with-texas-blue-1981-1424b5c2` | 21 | 18/18 | 54/54 | 195.9 | 104/104 | 3->2 | 2,520 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-trident-20261211` | SP | `seapower-operation-trident-89ac2b5f` | 11 | 10/11 | 30/33 | 230.6 | 58/58 | 5->5 | 1,943 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-trident-v2-20261211` | SP | `seapower-operation-trident-d5396f66` | 18 | 17/18 | 51/54 | 230.8 | 94/94 | 5->4 | 3,152 | InProgress | `ok` / `0` |
| `a2sft-sp-victory-trident-v3-20261211` | SP | `seapower-operation-trident-55f551e2` | 22 | 20/21 | 63/63 | 230.7 | 93/93 | 5->4 | 3,818 | InProgress | `ok` / `0` |

---

## 4. Scenario-Agnostic Driver Fixes Verified in This Evaluation

### Sea Power (`adapters/sea-power/scripts/play_mission.py`, `65/65` tests OK)
1. **Non-oscillating `translate_xo_orders`:** Suppresses `xo_move` orders within `< 2.5 nm` of current unit position or non-advancing waypoints when active `VisibleAreas` (`mission_area`) apply to ships/subs.
2. **USN SAM fallback after `RIM-66G` depletion:** Retains `USN_SURFACE_COMBATANT_TOKENS` and falls back to native `(None, 2, ...)` outside `6 nm` (`RIM-66E`/`RIM-7E` hulls).
3. **Non-USN ASM engagement vs. gun-only hulls:** Allows `<= 45.0 nm` ASM engagement `(None, 2, 68)` for confirmed hostile `is_surface_combatant`, while marking `is_gun_only_surface_vessel` hulls `ashm_depleted=True` (`petya`, `prj.159`, `grisha`, `type 010`, `hainan`, etc.).
4. **ASM shooter priority & per-shooter native salvo throttle:** Prioritizes `is_asm_surface_vessel` (`+6` above `MAX_GUN_RANGE_NM`) and sets `MAX_SALVOS_BY_AMMO["native"] = 8` with `MAX_NATIVE_SALVOS_PER_SHOOTER = 2` keyed per `(unit_id, contact_id, ammo_key)`. Result: unlocked clean 12-cycle **Victory** on `02 Narvik Counterattack 1985` v2.

### Hex of Steel (`adapters/hex-of-steel/scripts/play_campaign.py`, `52/52` tests OK)
1. **Adjacent fallback move probe (`select_move_probes`):** Prefers the highest-ranked `hex_distance == 1` candidate ahead of longer fallback probes when ZOC/rough terrain blocks full-MP destinations.
2. **Pure-land land focus filtering (`select_mainland_focus_target`):** Filters `mainland_focus` candidates to `terrain.is_land(...)` hostiles on pure-land maps.
3. **Forward open-city capture & local land-front distribution (`choose_move_candidates`):** Moves non-artillery ground units onto reachable unoccupied forward `CITY` objectives when closer to nearest hostile, and bounds `mainland_focus` pull to `<= eff_mp + 4` so wide fronts engage locally instead of bunching behind one hex. Result: raised `move_own_unit` acceptance from `17.3%` (`Compass`) / `18.1%` (`Khalkhin Allies`) to **`29.6%`** (`Khalkhin Axis`, `465/1,569`).

---

## 5. Root Cause of the Hex of Steel Victory Gap

Comparing the two completed Khalkhin Gol terminal outcomes eliminates scenario imbalance or model quality as the primary blocker:
- **Allies (`Soviet Union` Human):** `32` turns -> `7` kills / `64` losses (`0.1`), vs AI Japan `51/4` and Manchukuo `17/3`.
- **Axis (`Japan` Human):** `28` turns -> **`1` kill / `33` losses (`0.03`)**, vs AI Soviet Union `67/4`.
- **Diagnostic findings in `Khalkhin Gol - Axis`:**
  1. Across `28` turns (`~32–43` Japanese units per turn), only `91` total `attack_target` commands succeeded (`3.25` attacks/turn) across `74` `(turn, target)` pairs, and **only `14/74` pairs (`18.9%`) had `>= 2` attackers in the same turn**. Most units moved once without staging to an adjacent firing hex or attacked once without follow-up finishers, letting wounded Soviet units survive, resupply, and counter-encircle.
  2. By contrast, HoS AI concentrated multiple adjacent infantry/armor/artillery strikes onto single hexes until destroyed (`67` kills).
  3. **Phase-3 Recommendation:** Refactor `play_campaign.py`'s per-unit sequential loop into a **turn-level focus-kill planner**: (a) select 2–4 killable local enemy hexes per sector, (b) pre-stage softeners (artillery `rng=2`, air, infantry) and multiple adjacent melee units onto surrounding tiles BEFORE spending single-unit attacks, and (c) only execute encirclement attacks once `>= 2–3` attackers are positioned to finish the target in the same turn.

---

## 6. Corpus Harvest, Hygiene Audit & Host State

- **Output Corpus (`/Users/ncwade/Documents/ChatGPT/inkling-wargaming-lab/var/phase2-v4-corpus-20261211`):**
  - `manifest.json`: `32` runs (`12` HoS, `20` SP), `33` sessions, `789` turns/cycles, `792` unique consultations (`BRIEFING: 46`, `DRAFT_ORDERS: 746`), `2,229` child tasks, `latency_ms` `p50=87,858` / `p95=236,021.6` / `max=300,344`.
  - Quality tiers: `gold=711`, `silver=48`, `bronze=20`, `rejected=13`.
  - Dataset tool prompt parity (`dataset_tool: 759`): `prompt_tokens_total=2,625,126` (`mean=3,314.6`), `completion_tokens_total=517,617` (`mean=653.6`), `child_prompt_tokens_total=8,575,432`, `child_completion_tokens_total=1,169,818`.
  - Train/val splits (`seed=3407`, `session_grouped`): `sft_train=638` (`HoS: 338`, `SP: 300`), `sft_val=121` (`HoS: 60`, `SP: 61`), `dpo_train=1,225` (`HoS: 627`, `SP: 598`), `dpo_val=238` (`HoS: 120`, `SP: 118`).
  - Hygiene: `heldout_leaks=0`, `secret_pattern_matches=0`, `train_val_session_overlap=0`, `train_val_prompt_overlap=0`, `cross_turn_entity_mismatches=0`.
- **Host Cleanup Verified:**
  - `tycho`: `seapower-ctl.py status` reports `running: false`; `tycho-gaming.service` `inactive`; `llama-cpp.service` `active`; `systemctl --failed` `0` units.
  - Luna: ports `18080`, `50051`, `50053` free; zero running Hex of Steel, Sidecar, `hos-control`, `seapower-control`, or `harness` processes.
- **Uncommitted Workspace Changes (Not Committed or Pushed):**
  - `Wargaming`: `adapters/sea-power/scripts/{play_mission.py,test_seapower_tactics.py}` (`65/65` OK), `adapters/hex-of-steel/scripts/play_campaign.py`, and `adapters/hex-of-steel/tests/test_play_campaign.py` (`52/52` OK).
  - `inkling-wargaming-lab`: `reports/phase2-v3-a2-sft-playthroughs-20261211.md` (this report) plus gitignored corpus in `var/phase2-v4-corpus-20261211/`.
