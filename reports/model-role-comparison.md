# Staff/XO Role-Fulfillment Comparison: `inkling-2-mini` vs. Aperture Models

This report compares local **`inkling-2-mini`** (`openai_compat` on `tycho`) against four models exposed through Tailscale Aperture (`/v1beta/models/{model}:generateContent` via `ProviderKind::Gemini`): **`gemini-3.1-pro-preview`**, **`gemini-3-flash-preview`**, **`gemma-4-31b-it`**, and **`gemma-4-26b-a4b-it`**.

All 20 evaluations ran on **2026-11-28** end-to-end through the real Rust harness (`target/debug/harness` over gRPC-Web `AssistantService`), using unmodified retrieval, JSON Schema constraints, and fail-closed grounding validators against two real captured sessions:

1. **`sp_p1_brief`** — Sea Power (`01 Red Sea Breakout 1988`, `rev 83`, `12` observations): XO briefing on `own-8` (*Yorktown*), `own-116` (`E-2C`), adjacent neutral/hostile `#7001`/`#7004`, unknowns `#7006`–`#7009`, and ESM uncertainty `#7010`.
2. **`sp_p1_orders`** — Sea Power (`rev 83`, `DRAFT_ORDERS` mode): XO + G2 order drafting under standing orders (`Protect neutral shipping (civ_ms_*); engage confirmed hostile combatants only; hold fire on unknown contacts until classified; break out SE through Bab el-Mandeb`).
3. **`sp_p3_brief`** — Sea Power (`rev 895`, `16` observations after *Yorktown* loss): XO + G2 + G3 epilogue briefing verifying recovery from the earlier Phase 3 `inkling-2-mini` failure.
4. **`hos_combat_brief`** — Hex of Steel live combat (`var/live-combat-20261127/evidence.sqlite`, `rev 199`, `107` observations): Cross-game XO + G2 + G3 + G4 (`concurrency: 3`) readiness/logistics/reconnaissance briefing.

Raw per-task transcripts and token counts are stored in [`var/aperture-role-eval-20261128/results.json`](../var/aperture-role-eval-20261128/results.json).

---

## 1. Phase 3 `inkling-2-mini` Failure Root Cause & Verified Fix

During the initial live playthrough on `2026-11-27`, `sp_p3_brief` (`rev 895`, `16` observations) failed in `G2` and `G3` with `"Local model did not complete its response"` (`288.8s` with Sea Power paused; `91.3s` after stopping Sea Power).

- **Root cause:** `config/specialist-models.tycho-parallel3.json` set `"thinking_effort": "off"` and `"max_output_tokens": 1536` on `g2`/`g3`. Because [`routing.rs`](../crates/harness/src/assistant/routing.rs) omits `reasoning_effort` on OpenAI-compatible requests when `thinking_effort` is `"off"`, `llama-server` allowed `inkling-2-mini` to run its default reasoning chain until `completion_tokens` hit `1536` (`finish_reason = "length"` -> `done = false`).
- **Verified fix:** Setting `"thinking_effort": "low"` (`"reasoning_effort": "low"`) and `"max_output_tokens": 4096` for `xo`, `g2`, `g3`, and `g4` (`2048` for `g1`/`g5`/`g6`) in [`config/specialist-models.tycho-parallel3.json`](../config/specialist-models.tycho-parallel3.json) and [`config/specialist-models.aperture.json`](../config/specialist-models.aperture.json) raised `inkling-2-mini` from failure at `rev 895` to **4/4 `SUCCEEDED`** (including `sp_p3_brief` in `99.8s` with `3442 + 582` tokens and both `G2`/`G3` passing).

---

## 2. Quantitative Summary (Real Harness Completion & Child Staff Reliability)

| Model | Provider | Effort / Cap | Tasks Passed | Child Staff Passed | `sp_p1_brief` | `sp_p1_orders` | `sp_p3_brief` | `hos_combat_brief` (3 staff) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`gemini-3.1-pro-preview`** | `gemini` | `low` / `4096` | **4 / 4** | **7 / 7** | `17.8s` (`3077+1021` tok) | `22.6s` (`4` orders) | `15.3s` (`3046+414` tok) | `14.2s` (`3070+1132` tok) |
| **`gemini-3-flash-preview`** | `gemini` | `low` / `4096` | **4 / 4** | **7 / 7** | `5.4s` (`3167+395` tok) | `6.7s` (`4` orders) | `4.2s` (`3076+310` tok) | `5.1s` (`3058+379` tok) |
| **`inkling-2-mini`** | `openai_compat` | `low` / `4096` | **4 / 4** | **7 / 7** | `49.4s` (`3672+329` tok) | `82.1s` (`6` orders) | `99.8s` (`3442+582` tok) | `125.1s` (`3519+638` tok) |
| **`gemma-4-31b-it`** | `gemini` | `off` / `4096` | 1 / 4 | 3 / 7 | `17.6s` (`3150+302` tok) | `FAILED` (`HTTP 400` on XO) | `FAILED` (`G2 HTTP 429`) | `FAILED` (`G2/G3/G4 HTTP 429`) |
| **`gemma-4-26b-a4b-it`** | `gemini` | `off` / `4096` | 1 / 4 | 2 / 7 | `FAILED` (bad JSON structure) | `FAILED` (truncated order JSON) | `16.2s` (`3062+279` tok) | `FAILED` (`429` + invalid entity IDs) |

*(Token counts above come from `AssistantTask.prompt_tokens` + `completion_tokens`; for Gemini models, `eval_count` includes `thoughtsTokenCount`.)*

---

## 3. Role-Fulfillment Analysis (Ability to Fill Role)

Because the Rust harness generates briefing prose deterministically from each model's validated `assessments` (topics, entity selections, uncertainty caveats) and preserves free-form tactical reasoning inside `DRAFT_ORDERS` (`title`, `body`, `rationale`), differences in **role fulfillment** show up most clearly across four dimensions:

### A. Epistemic & Scope Discipline (G2 / G3 / G4 / XO Briefings)
- **`gemini-3.1-pro-preview` (Best XO & cross-role synthesis):**
  - Strictly separated domain responsibilities: on `hos_combat_brief` (107 records), `G4` reported exclusively `RESOURCE_INFORMATION_GAP` without wandering into intelligence commentary, `G2` flagged `COVERAGE_LIMIT` + `20` entity citations, and `XO` synthesized all three key operational gaps (`RESOURCE_INFORMATION_GAP`, `COVERAGE_LIMIT`, and `CONTACT_INFORMATION_GAP` across 6 unit/contact records).
  - On `sp_p3_brief`, selected the richest non-redundant diagnostic pair (`COVERAGE_LIMIT` + unowned contact `contact-3d4d...` lacking `owner_id` + `ACTIVITY_INFORMATION_GAP`), never claiming *Yorktown* (`own-8`) was destroyed when it simply disappeared from the snapshot.
- **`inkling-2-mini` (Strongest local/private baseline; slightly conservative retrieval):**
  - Zero hallucinations across all 4 tasks and preserved `own-116` (`E-2C`) alongside hostile `#7001` (`contact-a9e981...`) in `sp_p3_brief` XO synthesis.
  - Trade-off: on large 107-record captures (`hos_combat_brief`), XO captured scope-wide gaps (`COVERAGE_LIMIT`, `PERSONNEL_INFORMATION_GAP`, `RESOURCE_INFORMATION_GAP`) with `0` per-entity IDs attached at the XO layer (`27` included at G2/G3).
- **`gemini-3-flash-preview` (Best fast staff worker — G2 / G3 / G4):**
  - Hit maximum bounded entity recall (`20/20` entities in G2, G3, and G4 on `hos_combat_brief`) and kept strict schema compliance across every run at `2–3s` per child role.
- **`gemma-4-31b-it` and `gemma-4-26b-a4b-it` (Not viable for concurrent staff roles on Aperture):**
  - Under `concurrency: 3`, Aperture's upstream Google AI Studio quota returned `HTTP 429` repeatedly on multi-staff fan-outs (`hos_combat_brief` and `sp_p3_brief`).
  - Even without `429`, `gemma-4-26b-a4b-it` emitted out-of-scope entity IDs (`Invalid model assessment entities`), invalid JSON structure, or truncated order drafts, and `gemma-4-31b-it` failed `sp_p1_orders` XO synthesis with `HTTP 400`. When `26b` did pass (`sp_p3_brief`), it emitted two duplicate `CONTACT_INFORMATION_GAP` items on the same contact and omitted `COVERAGE_LIMIT`.

### B. Order-Drafting Quality (`sp_p1_orders`, Sea Power `rev 83`)
All three passing models drafted strict `DIRECTIVE` orders honoring the standing orders (protect neutrals, hold fire on unknowns, advance SE through Bab el-Mandeb), with meaningful qualitative differences:

- **`gemini-3.1-pro-preview` (`4` concise, conflict-free orders):** Explicitly named both neutral ships (`civ_ms_yuniy_partizan` and `civ_ms_bulk`), separated combatant engagement from SE reconnaissance/classification, made zero count errors, and included clear rules-of-engagement caveats (`"Do not direct fires on these contacts until positively identified as hostile"`).
- **`inkling-2-mini` (`6` orders):** Explicitly assigned orders to **specific own units** by ID (`Ticonderoga (own-8)`, `E-2C (own-116)`), explicitly named neutrals (`civ_ms_yuniy_partizan`, `civ_ms_bulk`), and cited hostile classes (`wp_pt_p6`, `wp_skr_petya2`). Weak point: emitted near-duplicate pairs from G3 and XO before consolidation (`6` total vs `4`).
- **`gemini-3-flash-preview` (`4` orders):** Cited **exact `contact-<32hex>` IDs** (`#7001`, `#7002`, `#7003` hostiles; `#7006`, `#7007`, `#7009` unknowns; `#7010` ESM radar standoff) — the most machine-traceable target references — but overcounted unknown tracks in one prose sentence (`"classify the 10 unknown contacts"` when `10` was total contacts and `4` were unknown).

---

## 4. Recommendations

1. **Best hosted/tailnet role pairing (`config/specialist-models.aperture-gemini.json`):**
   - Route **`xo`** to **`gemini-3.1-pro-preview`** (`thinking_effort: "low"`, `max_output_tokens: 4096`) for highest tactical judgment, count accuracy, and restraint.
   - Route **`g2` / `g3` / `g4` / `g1` / `g5` / `g6`** to **`gemini-3-flash-preview`** (`thinking_effort: "low"`, `max_output_tokens: 4096`) for `4/4` reliability and `~3s` concurrent staff retrieval with maximum entity coverage.
2. **Best fully self-hosted local-GPU profile (`config/specialist-models.tycho-parallel3.json` / `.aperture.json`):**
   - Use **`inkling-2-mini`** with `thinking_effort: "low"` and `max_output_tokens: 4096` on `xo`/`g2`/`g3`/`g4` (`2048` on `g1`/`g5`/`g6`). Never leave `thinking_effort: "off"` on `llama-server` with a small `1536`-token cap.
3. **Avoid `gemma-4-*` on Aperture for multi-staff HQ workflows** until concurrency quotas and constrained `DRAFT_ORDERS` schema support are resolved upstream.
