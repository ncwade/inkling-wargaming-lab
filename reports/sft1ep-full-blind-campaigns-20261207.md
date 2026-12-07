# `sft1ep` Post-Fix Evaluation & Full Blind Multi-Scenario Campaigns (2026-12-07)

This report records the `sft1ep` (`Inkling-2-Mini-Pilot-SFT-Q4_K_M-UD.gguf` + `DFlash2`, alias `inkling-2-mini-wargaming`) post-fix (`7a50021`+) evaluation across Gate A+B and HoS `draft_orders`, followed by four blind multi-scenario campaigns across Sea Power and Hex of Steel (`40c2b29` / `d57388f`) with zero scenario hints (`--goal` and `--standing-orders` omitted).

---

## 1. Post-Fix `sft1ep` Evaluation (`var/sft1ep-post-fix-20261207/`)

Served on `tycho:8080` (`llama-server b12818`, `--ctx-size 65536 --parallel 3 --spec-type draft-dflash2`, `25.5 tok/s` in probe) against the `7a50021` harness (`MAX_FINAL_ORDERS = 8`, `MAX_MERGED_DIRECTIVES = 2`, `maybe_attach_briefing_tactical_context`).

### 1.1 Gate A+B (`eval_gate_b.py`, `11` tasks, `xo=low`, `children=off`)

| Task ID | Group | `d44168f` `sft1ep` (`Wall`, `xo`/`ch`, `Ord`) | Post-Fix `7a50021` Base Q8 (`Wall`, `xo`/`ch`, `Ord`) | Post-Fix `sft1ep` (`Wall`, `xo`/`ch`, `Ord`) | `obs` / `dup` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sp_p1_brief` | Gate A | `28.6s`, `2` / `4`, `0` | `69.0s`, `4` / `2`, `0` | `26.6s`, `2` / `2`, `0` | `6/12` / `0` |
| `sp_p1_orders` | Gate A | `65.6s`, `0` / `0`, `5` | `110.4s`, `0` / `0`, `3` | `65.0s`, `0` / `0`, `4` | `4/12` / `0` |
| `sp_p3_brief` | Gate A | `39.5s`, `2` / `3`, `0` | `84.6s`, `2` / `7`, `0` | `36.5s`, `2` / `2`, `0` | `4/16` / `0` |
| `hos_combat_brief` | Gate A | `55.6s`, `6` / `20`, `0` | `124.1s`, `4` / `4`, `0` | `55.2s`, **`10`** / `20`, `0` | **`10/107`** / `0` |
| `sp_unseen_carriers_brief` | Gate B | `33.5s`, `6` / `6`, `0` | `91.0s`, `5` / `6`, `0` | `31.7s`, `6` / `6`, `0` | `6/6` / `0` |
| `sp_unseen_carriers_orders` | Gate B | `50.5s`, `0` / `0`, `6` | `62.8s`, `0` / `0`, `2` | `44.1s`, `0` / `0`, **`3`** | `6/6` / `0` |
| `sp_unseen_belgrano_brief` | Gate B | `26.4s`, `1` / `1`, `0` | `67.6s`, `1` / `1`, `0` | `26.8s`, `1` / `1`, `0` | `1/1` / `0` |
| `sp_unseen_belgrano_orders` | Gate B | `36.9s`, `0` / `0`, `4` | `83.0s`, `0` / `0`, `1` | `34.2s`, `0` / `0`, **`2`** | `1/1` / `0` |
| `hos_unseen_7337_brief` | Gate B | `54.2s`, **`10`** / `3`, `0` | `120.0s`, `0` / `0`, `0` | `52.0s`, `0` / `0`, `0` | `10/78` / `0` |
| `hos_unseen_6495_brief` | Gate B | `57.0s`, `7` / `20`, `0` | `113.8s`, `0` / `0`, `0` | `55.8s`, **`9`** / `20`, `0` | **`9/51`** / `0` |
| `hos_unseen_7f71_brief` | Gate B | `52.1s`, `7` / `3`, `0` | `148.4s`, `0` / `3`, `0` | `52.5s`, **`9`** / `3`, `0` | **`9/17`** / `0` |

- **Key improvements verified:** `11/11` `SUCCEEDED` (`26.6–65.0s`, `~2x` faster than base Q8), `0` duplicate topics, Gate A `xoEntities` improved `10 -> 14` (`hos_combat_brief`: `6 -> 10`), Unseen HoS entity recall improved on `hos_unseen_6495_brief` (`7 -> 9`) and `hos_unseen_7f71_brief` (`7 -> 9`), and Sea Power order counts fell from `5, 6, 4` to `4, 3, 2` (clearing `<= 3` on both Gate B tasks). *(Regression note: `hos_unseen_7337_brief` dropped `10 -> 0` when increasing `obs` from `7` to `10` shifted child assessment context; see Section 4.)*

### 1.2 HoS `draft_orders` (`eval_hos_draft_orders.py`, `3` tasks)

| Task ID | `d44168f` `sft1ep` (`Wall`, `Ord`) | Post-Fix Base Q8 (`Wall`, `Ord`) | Post-Fix `sft1ep` (`Wall`, `Ord`, kinds) | `obs` / `dup` |
| :--- | :--- | :--- | :--- | :--- |
| `hos_combat_orders` | `80.4s`, `8` | `156.7s`, `3` | `84.3s`, **`6`** (`2` DIR, `3` RESUPPLY, `1` MOVE) | `14/107` / `0` |
| `hos_unseen_7337_orders` | `59.9s`, `4` | `105.4s`, `4` | `63.6s`, **`5`** (`1` DIR, `3` MOVE, `1` RESUPPLY) | `14/78` / `0` |
| `hos_unseen_6495_orders` | `73.5s`, `6` | `144.9s`, `3` | `78.1s`, **`6`** (`2` DIR, `2` RESUPPLY, `2` MOVE) | `14/51` / `0` |

---

## 2. Full Blind Sea Power Campaigns (`--max-cycles 25 --slice-seconds 35 --time-scale 10`)

Both runs omitted `--goal` and `--standing-orders`; `Objectives` and `FlightDeck` state were ingested dynamically from `SeaPowerObserverPlugin`.

| Campaign (`var/` dir) | Cycles / Outcome | XO Consults (`wall_ms`) | Orders (`OK / Issued`) & Engagements | Launches, Routing & Safety |
| :--- | :--- | :--- | :--- | :--- |
| **`Hunt for Belgrano - Britain (1982)`** (`var/full-sp-belgrano-20261207/`) | **`3` cycles -> `Defeat`** (objectives `Status: Failed`, *S48 Conqueror* sunk under `usn_p-2h` ASW patrol + `ara_dd_sumner_fram2` / `ara_cl_belgrano` at `5.5–9.2 nm`) | `2/2` `SUCCEEDED` (`134.5s`, `152.8s`) | `5 / 5` OK (`1` stealth/XO waypoint in Cycle 1, `3` native torpedo engagements + XO waypoint in Cycle 2) | Clean terminal defeat detection (`MissionStatus: Defeat`), `SQLite integrity: ok`, `TYCHO_SWAY_CLEAN`, `ALL_LOCAL_PORTS_FREE` |
| **`Carriers At War - Britain (1982)`** (`var/full-sp-carriers-20261207/`) | **`25 / 25` cycles -> `InProgress`** (`Rev: 4031`, **all `6` Royal Navy vessels intact**: *Invincible*, *Brilliant*, *Sheffield*, *Coventry*, *Glamorgan*, *Yarmouth*; `13` active own units at end) | **`13/13` `SUCCEEDED`** (`min=189.3s`, `med=245.9s`, `max=281.6s`) | **`340 / 377` OK**, **`102` air-defense engagements** (Cycle 8: `63`, Cycle 14: `19`) | `9` launches (`8` Sea Harrier CAP flights from *Invincible*, `ReadyByRole['cap']: 16 -> 8`, plus `1` *Brilliant* `Lynx HAS.2`); **`0` civilian/neutral hits**; `SQLite integrity: ok`, `TYCHO_SWAY_CLEAN`, `ALL_LOCAL_PORTS_FREE` |

---

## 3. Full Blind Hex of Steel Campaigns (`--max-turns 20 --briefing-midgame`)

Both runs omitted `--standing-orders`, running against the updated local `Wargaming Observer` (`MaxCatalogEntries = 140`, `ProductionYear`/`FilterType`/`MaxMP` export) and `40c2b29` / `d57388f`.

| Campaign (`Faction`, `var/` dir) | Turns / End State | XO Consults (`wall_ms`) | Action Totals & Force Evolution | Native Recruitment Verification |
| :--- | :--- | :--- | :--- | :--- |
| **`Battle of the Bulge`** (`Nazi Germany`, `var/full-hos-bulge-20261207/`) | **`20 / 20` turns**; VPs `43 -> 32` (`43, 43, 43, 42, 41, 41, 42, 40, 38, 38, 38, 38, 38, 35, 37, 37, 36, 33, 34, 32` of `111`); active units `85 -> 49`; `island_units = 0` all `20` turns | **`22/22` `SUCCEEDED`** (`20` `DRAFT_ORDERS` + `2` midgame `BRIEFING`; `min=57.2s`, `med=83.9s`, `max=91.4s`) | `133` moves, `131` attacks, `256` resupplies, `23` applied recruits, `8` applied reserve deploys | `Dornier 335A`, `Jagdpanzer V Panther`, `Panzer I Ausf. C`, `Nashorn`, `Panzergrenadiers`, `Heavy infantry`, `leFH18`, `Heinkel He 219`, `Junkers 188`, `Volkssturm`, `V1` (**`0` UK/naval picks**); `SQLite integrity: ok`, `TOKEN_HYGIENE_OK` |
| **`Battle of Anzio`** (`USA`, `var/full-hos-anzio-20261207/`) | **`10 / 10` turns** (`Turn 1` + resumed `Turns 2–10` after `d57388f`); VPs `15 -> 13` (`15, 15, 13, 13, 12, 12, 13, 13, 14, 13` of `151`); active units **`56 -> 65`** (`68` at Turn 10 end) | **`11/11` `SUCCEEDED`** (`10` `DRAFT_ORDERS` + `1` midgame `BRIEFING`; `min=59.7s`, `med=89.8s`, `max=92.2s`) | `269` moves, `133` attacks, `67` resupplies, **`29` applied recruits**, **`25/25` applied reserve deploys** | `Marines`, `Sherman M4A1 76mm`, `M7 Priest`, `PGM-9 gunboat`, `Casablanca class escort carrier`, `M114 155mm`, `M8 Greyhound`, `Militia` (**`0` UK/German picks**); `SQLite integrity: ok`, `TOKEN_HYGIENE_OK` |

- **Harness/Runner Fix Landed Live (`d57388f`):** In 3-faction scenarios (`USA` + `United Kingdom` AI + `Germany` AI on Battle of Anzio), AI turn resolution took `~256s` between Human Turn 1 and Turn 2, tripping `play_campaign.py` `wait_ready_quiet`'s `240.0s` cutoff `16s` early. Extending `non_allowlisted_since > 420.0` and `autoplay` `timeout=480.0` (`48/48` tests OK) enabled uninterrupted Turns `2–10` execution.

---

## 4. Key Findings for Tactical Runners & Phase-2 v3 Training

1. **Belgrano ASW evasion (`Hunt for Belgrano`):** Staying at periscope depth/high speed under `usn_p-2h` ASW patrol + surface escorts (`5.5–9.2 nm`) while running `350s` (`35s * 10x`) cycles leaves too long between tactical evasion checks once escorts close inside `10 nm`. Adaptive time compression (dropping `--time-scale` when `range <= 12 nm`) and diving deep immediately on nearby ASW aircraft (`usn_p-2h`, `lynx`, `sea king`) would prevent rapid attrition.
2. **Long-range carrier search (`Carriers At War`):** All `112` airborne dynamic-routing orders stayed in `hvu_air_screen` around the carrier because `Invincible R05` has `aew=0, recon=0` and the `unknown` air contacts (`#7002..#7105`) / enemy carrier (`ARA 25 de Mayo`) were outside `120 nm` / beyond surface radar horizon, even though `usn_s-2e` (`track=#7001`, launched by *ARA 25 de Mayo*) already revealed an ESM/air threat bearing. Vectoring spare CAP/strike recon flights beyond `120 nm` along hostile `S-2E`/ESM bearings or outward search sectors is needed to win `Sink ARA 25 de Mayo`.
3. **HoS `V1`/`V2` & failed reserve-deploy cooldown (`Battle of the Bulge`):** Excluding one-shot rocket weapons (`V1`, `V2`) from bomber recruitment prevents spending low-treasury turns on `V1` (`cost=100`), and adding a per-turn/cooldown block on repeatedly rejected `deploy_reserve_unit` IDs (`325474010` failed turns `8–20` when deploy tiles were full) eliminates redundant journal probes.
4. **Multi-scenario `sft1ep` / Phase-2 v3 data:** These 4 blind SQLite runs (`var/full-sp-belgrano-20261207/`, `var/full-sp-carriers-20261207/`, `var/full-hos-bulge-20261207/`, `var/full-hos-anzio-20261207/`) add `13 + 22 + 11 + 2 = 48` fresh `sft1ep` multi-faction XO trajectories plus `hos_unseen_7337_brief` (`10/78`) examples for `collect_playthrough_data.py` / Phase-2 v3 refresh.
5. **Host State Restored:** Temporary `sft1ep` `llama-server` on `tycho` stopped cleanly (`PORT_8080_FREE`), and declarative `llama-cpp.service` restarted (`active`, `http://127.0.0.1:8080/v1/models` verified).
