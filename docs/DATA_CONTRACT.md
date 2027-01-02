# WoW Market Engine: Data Contract (v0.1.0, classifier v1.0)

This is the reference for what goes into the engine, what comes out, and what each number does and does not mean.
Retail commodities are the test bed. Forever plugs in through the same `Snapshot` contract.

**Read section 7 first if you only read one thing.** Every accuracy number in this repo comes from a simulator whose
market behaviour I invented. None of it is validated against real sales yet.

---

## 1. Layers

| Layer | What it holds | Where it lives | Rebuildable? |
|---|---|---|---|
| **Bronze** | Raw auction snapshots exactly as fetched (fetch.py v2, with `snapshot_ts` from `Last-Modified`) | B2 + HF mirror (Parquet) | No. This is the only irreplaceable layer. |
| **Events / intervals** | Per consecutive snapshot pair, per item: sold bounds, flags, event labels | derived | Yes, from bronze |
| **Item-hour metrics** | Rates, depth VWAP, sell-side clearing price, expected sales | derived | Yes |
| **Signals** | Strategy output, alerts, ROI/sizing | derived | Yes |

Rule: never store a derived number without the classifier version and parameters that produced it.
`CLASSIFIER_VERSION = "v1.0"`.

## 2. Canonical snapshot contract (`engine/schema.py`)

A `Snapshot` is one complete observation of one source at one moment.

| Field | Type | Meaning |
|---|---|---|
| `source` | str | e.g. `commodities` (retail, region-wide). One source = one market. Never mix. |
| `ts` | naive UTC `Timestamp` | The time Blizzard published the data (`Last-Modified`), **not** when we fetched it. |
| `book` | DataFrame | Canonical columns below |
| `kind` | `"commodity"` or `"auction"` | `auction` (per-listing items) is **not implemented in the classifier** and raises `NotImplementedError`. |
| `covered_items` | set or None | Items this snapshot actually covers. `None` means the whole market. Needed for partial addon scans. |
| `meta` | dict | e.g. `ts_source` when we had to fall back to `scan_timestamp` |

Book columns (`CANONICAL_COLUMNS`):

| Column | Type | Notes |
|---|---|---|
| `auction_id` | int | Unique per listing within a snapshot. Used as the tie-break for queue order. |
| `item_id` | int | |
| `variant_key` | str | Reserved for non-commodity variants (context, bonus lists). Empty for commodities. |
| `quantity` | int > 0 | Units in the listing |
| `unit_price` | int > 0, **copper** | 1 gold = 10,000 copper (`COPPER_PER_GOLD`) |
| `time_left` | `SHORT` / `MEDIUM` / `LONG` / `VERY_LONG` | |

`coerce_book` rejects duplicate ids, non-positive quantity or price, and unknown `time_left` values with `SchemaError`.
Failing loudly is deliberate: a silent bad row corrupts every later number.

### fetch.py v2 → Snapshot (`snapshots_from_blizzard_v2`)

- Groups by `(source, snapshot_ts)`. Falls back to `scan_timestamp` if `snapshot_ts` is missing and records `meta["ts_source"]`.
- Commodities: `id`→`auction_id`, `item.id`→`item_id`, `unit_price` as is.
- Realm auctions: `unit_price = buyout / quantity`; rows with only a bid (no buyout) are dropped.
- Covered by `tests/test_pipeline.py`: simulator → v2-shaped frame → adapter → classifier gives identical output to the direct path.

### `time_left` buckets: UNVERIFIED

`TimeLeftBuckets` defaults: SHORT 0–30 min, MEDIUM 30 min–2 h, LONG 2–12 h, VERY_LONG 12–48 h.
These are from memory of the Blizzard docs and have not been checked. They only affect the expiry-feasibility part of
the **low** bound. Verify them before trusting low bounds. Everything is parameterised so correcting them is one edit.


## 2b. Loader (`engine/loader.py`) and item picker (`engine/picker.py`)

- **Where it reads from:** Hugging Face by default. `fetch.py` mirrors every hourly file there and compaction only
  deletes from B2, so HF keeps the hourly files and has no daily download cap. B2 is supported but metered: a byte
  budget (default 0.8 GB per UTC day, remembered between runs) stops the load *before* it would go over.
- **Never downloads twice:** each file is cached (already trimmed) in `.lake_cache`. The cache is disposable.
- **Plan first:** `plan_load` / `tools/lake.py plan` reports files, MB, cached files and missing days without downloading.
- **Layouts handled:** v2 hourly, v1 hourly (no `snapshot_ts`; falls back to fetch time and is flagged
  `meta["ts_source"]="scan_timestamp"`), and compacted `daily.parquet` (`clean_item_id`, `item_json`). Hourly files are
  preferred when both exist. Duplicate snapshots are dropped. A file with the wrong columns is an error, never a guess.
- **Item filter:** `item_ids=[...]` loads only those items and marks snapshots `covered_items`; classifier output for
  those items is identical to a full load (tested).
- **Not yet tested against real files:** reading actual Parquet (needs `pyarrow`), the real Hugging Face and B2
  responses. Tests use stand-in files. First live run is the real test: use `plan_only`, then the full run.
- **Picker:** chooses a spread of slow/medium/fast items with steady prices, deep books and small cost, and sizes the
  purchase at about two "normal hourly sales" so it stands out in the data. See `docs/EXPERIMENT_PROTOCOL.md`.


## 2c. Item report and flip finder (`engine/itemview.py`)

- `tools/lake.py item --ids ...`: hourly lowest price, units at the floor / within 10% of it / listed, new units, and the
  sold_low / sold_est / sold_high bounds for one or more items.
- `tools/lake.py flips`: three layers, each stricter than the last (v0.4.2; the first real run showed layer 2 alone is far too loose):
  1. **Jump:** the item's lowest price rose by 30% or more AND at least 80% of the units below the new lowest price are gone.
  2. **Buyout:** those units could not have expired (LONG / VERY_LONG time left). First real run: 4,538 of these in 3 days
     across 10,066 items, about 75 an hour, 44% on items under 1 gold. That is ordinary buyers eating a thin cheap level,
     not flippers, so layer 2 is NOT a flip count.
  3. **Likely flip:** also at least 3x the item's normal hour (75th percentile of its estimated hourly sales) AND at least
     half of the removed units reappear as NEW listings within 25% of the new lowest price in the same interval.
     Heuristic and not yet validated: the one known real flip (Mystic Sapphire, Thu 10-29 22:33 ET, 1.49 -> 197.00 gold) is
     the first thing to check against it.
  - **Follow-up only counts observed time.** `ended_by` is `reverted` (price came back within 10% of the old level),
    `hole` (our data stopped for over 2 hours first: return time UNKNOWN, left blank), or `end_of_data` (still up at the
    last snapshot). v0.4.1 ignored holes: 1,319 of 4,538 events had follow-up across the 21-hour hole, which inflated the
    revert times and gave nonsense volumes (median "units sold while elevated" 493 for those vs 37 for the rest).
  - Revert statistics use `revert_share_within(events, hours)`: only events watched at least that long (or reverted
    sooner) are counted, so a hole or the end of the data is never counted as "still up" or as "came back".
- **This describes past flips. It is not a recommendation to flip.** Before any flip recommendation is trustworthy we need:
  (1) how often and how fast elevated prices get undercut or sit unsold, measured from many past flips; (2) the true cost of
  the buyout sweep (exact partial-tier VWAP, already built); (3) the effect of newest-first ordering: a rival who lists at
  your exact price sells BEFORE your units, so an elevated price is easier to attack than under oldest-first; (4) real
  sell-through from your own experiment. Outputs would be a range (low / est / high), never one profit number.

### Holes in our own data

**CONFIRMED CAUSE of the "21-hour hole" (v0.4.5).** `inspect` on the real files showed the Oct 29 daily file holds all its
hours (continuous hourly fetch times from Wed 10-28 21:01 ET to Thu 10-29 16:01 ET, then publish times from 16:33). It mixes
layouts: 5,255,352 of its 6,046,896 rows (the fetch-time hours) have an empty `item_id`, `snapshot_ts`, `source` and
`variant_key` but a full `clean_item_id`. Two loader bugs removed them: (1) `clean_item_id` was ignored because an
`item_id` column existed; (2) even with the id recovered, rows with an EMPTY `source` were silently dropped by the grouping
step. Real gaps are only the short ones (Tue 10-27 09:31-12:01 ET, Wed 10-28 17:01-19:50 ET). Also: the first 23 snapshots
of the Oct 26 file (Sun 10-25 20:31 to Mon 10-26 18:31 ET) hold 13-31k listings where a full book has ~265k (partial
fetches); the loader now treats any snapshot under 50% of the typical listing count as missing and says so.

**Mixed-layout days (v0.4.4):** a compacted daily file can mix older hours (item id in `clean_item_id`, no `snapshot_ts`)
with newer hours (`item_id`, `snapshot_ts`). v0.4.3 and earlier read `clean_item_id` only when the file had NO `item_id`
column, so on a mixed day every older row was dropped without a warning. The loader now takes the item id row by row from
`item_id`, then `clean_item_id`, then the `item` struct, and prints a warning if any rows still have none. Cached files
from older versions are ignored (cache names now end in `.v2.pkl`). `tools/lake.py inspect` (workflow mode "inspect")
downloads each daily file and prints its columns, empty cells and one line per snapshot time. Status: the bug is proven in
a test; that it caused the Oct 28-29 hole in the real data is NOT yet confirmed.

**Loader rule (v0.4.3):** per UTC day the loader uses the hourly files, and ALSO that day's daily file when the hourly files
cover fewer than 22 of the 24 hours. v0.4.2 and earlier used the daily file only when the day had NO hourly files, so
hourly files that were partly deleted hid hours the daily file still held. Snapshots stored twice are merged when they are
within 10 minutes of each other. `tools/lake.py files` (workflow mode "files") lists what exists per day, downloading nothing.

`pick` and `flips` print the holes (over 2 hours with no snapshot). First real data had one of about 21 hours (Wed 10-28
~17:00 ET to Thu 10-29 ~13:00 ET) plus two shorter ones. The classifier leaves hole intervals out of every rate
(`flag_long_gap`), so the picker looks back 72 h (was 48) and needs 50% coverage (was 60%); with the hole the 48 h window
had 0.52 coverage, which rejected every item as "too little data".

## 2d. Market rate, price walls and profiles (`engine/market.py`, v0.5.0)

Built on LISTINGS only, so it should carry over to any market whose auction house publishes its book. Sales rates come
from the classifier as low / best / high units per hour, are a floor, and are poor for very fast items (see section 7).

- **Price bands** (`lake.py market`): percentiles of the hourly lowest price with short spikes and dips left out
  (`flag_spikes`: 1.5x the centred 25-hour median, episodes up to 10 hours; longer moves are a new level, not a spike).
  Reports where the current price sits in its own range. The first real example of why: Sorrowmoss on TSM shows one ~99 gold
  spike that makes a single Friday 4-5 PM slot look like a weekly peak.
- **TSM-style market value** (baseline, from our own book): cheapest 30% of auctions, cut at the first 20%+ jump after the
  first 15%, drop prices 1.5 SD from the mean, average. TSM then smooths over 14 days (half-life ~2 days); we do not. TSM's
  public CSV (`public-data.tradeskillmaster.com/retail/us/commodities.csv`) has marketValue, minBuyout, recent, historical
  and NO sales fields, so it can validate prices, not sales.
- **Price wall:** walk up the book until `sales rate x horizon` units are added; that price is the wall. Reported at the
  low / best / high rate. A listing at the wall waits `units at LOWER prices / (sales rate - new cheaper listings per hour)`
  under newest-first selling (same-price units are behind you). New cheaper listings keep joining the queue ahead of you,
  so the no-inflow wait is a best case. Measured net drain is not affected by the blind spot (a listing posted and sold
  inside one hour adds and removes the same units), which is why `reach_stats` (history of how often and how fast the lowest
  price reached a level, refills included) is the better tool for very deep markets.
- **Two flags per item:** `deep_market` (units at or below the wall >= 20x your trade size) and `velocity_matters` (False
  when `trade_units` listed at the wall would FULLY sell within 12 h even at our LOW rate, so a precise rate would not
  change the decision). v0.5.1: the time to sell counts your own units too (`sell_hours_*`); before, only the units ahead
  of you were counted (`wait_*`, the time to reach the front of the line), which made most items look velocity-insensitive.
  Real examples: Linen Cloth (about 18,800 units below a 9 silver wall) and Eternal Crystal (about 1,960 below 2.29 g)
  are both velocity-insensitive although our rates for them are 14-26x below TSM's.
- **Hour-of-week profile** (`lake.py profile`): medians of price, listed quantity and estimated sales by hour of day, plus a
  day-of-week x 4-hour grid. Every profile states how many weeks it rests on and is a DRAFT until there are 3 or more;
  with one week each day-of-week slot has one observation. Quantity shows a stable weekly shape faster than price does.
- **Flip shelf** (`find_shelf`): the units below a 30%+ price gap, total cost under a cap, net margin (relist price x 0.95 /
  average paid - 1) of 25%+. Relist at the next tier (newest-first puts you first there). A snapshot is up to an hour old
  and fast items lose shelves in minutes (the real Eternal Crystal shelf of 90 units at 0.99-1.00 was gone within the hour),
  so this is a candidate list to check live, not a signal to act on.

## 3. What the API can and cannot tell us

The Auction House API publishes **listings, not sales**. There is no receipt. Everything below is inference from how the
book changes between two snapshots.

Facts the classifier relies on (commodities):

1. A listing whose quantity **dropped** was partially bought. That is a certain sale (`sold_cert`).
2. Buyers take cheapest-first, so bought units form a **prefix of the previous book** ordered by `(unit_price, auction_id)`.
3. A listing that vanished **beyond the first untouched survivor** in that order cannot have been bought. It expired or was cancelled.
4. A listing that vanished **inside** the sweep was probably bought, but could have been cancelled, or expired if its `time_left` allowed.
5. Within one price tier the real fill order is unknown. The default (`fifo_within_tier=False`) treats the tier as unordered, which protects the high bound if the market is not FIFO. Costs almost nothing if it is.

### The blind spot

A listing **created and sold between two snapshots** never appears in either. Observed sales are therefore a **floor**
on true volume. In the simulator this is the dominant error on hot items (see section 7).


### Verified: newest listing at a price is bought first (LIFO), retail commodities

- **Test:** `tools/lake.py order` (`engine/ordercheck.py`). For each price tier where one listing was *partly* bought (a
  certain sale), did the newer or the older listings at that price disappear? Listings that could have expired are ignored.
- **Result on the real retail data (Oct 27-29, 2026):** 40,608 usable cases: 31,228 LIFO pattern (77%), 374 FIFO pattern
  (0.9%), 9,006 mixed (22%; cancels and relists muddy some tiers). Verdict: LIFO.
- **Outside corroboration (player reports, not official Blizzard statements):** The Lazy Goldmaker (Sep 30, 2026, from the
  Forever beta) says Forever uses the retail AH and that at the same price "he will get the 50 that were posted most
  recently"; a 2024 forum post says retail needs no undercutting because of "last one in = first one out".
- **Forever itself is NOT verified from data.** Re-run the same check on the first days of Forever data before relying on it.
- **What it changes:** `sell_clearing_price(..., tier_order="lifo")` and `BacktestConfig(tier_order="lifo")`: joining a
  price puts you ahead of everything at that price, so only strictly cheaper listings are ahead of you and no undercut is
  needed. **What it does not change:** the classifier stays on `tier_order="unknown"` (see `tools/lifo_check.py`: knowing
  the rule changes coverage by about 0.002 in a newest-first market, while a wrong guess pushes 2-4% of intervals above the high bound).

## 4. Classifier output (`engine/classifier.py`)

`classify_transitions(prev, curr, params)` → `TransitionResult(source, t0, t1, gap_minutes, events, items)`.

Per item row (`ITEM_COLUMNS`), the ordering invariant is always:

```
sold_cert <= sold_low <= sold_est <= sold_high
```

| Column | Meaning |
|---|---|
| `sold_cert` | Units from partial fills. Certain. |
| `sold_low` | `cert + max(0, infeasible_units − relist_attribution × relist_units)`. "Vanished inside the sweep and cannot have expired." Minus an allowance for undercut-cancel-relist. Conservative. |
| `sold_est` | `cert + Σ sweep × (1−λ) × (1−cancel_share)`, where λ is the uniform-remaining-time expiry fraction. Clipped into [low, high]. A best guess, not a bound. |
| `sold_high` | `cert + sweep + tie`. Everything that plausibly could have been bought. |
| flags | `flag_wipe` (>= `wipe_threshold` of units gone, >= `wipe_min_units`), `flag_long_gap` (gap > `max_gap_minutes`), `prefix_violations`, `anomaly_increases` |

Event labels: `PARTIAL_FILL`, `VANISHED_IN_SWEEP`, `VANISHED_TIE`, `VANISHED_BEYOND_SWEEP`, `QUANTITY_INCREASED`.

`aggregate_rates(intervals, now, window_hours)` → per item daily low/est/high scaled by **observed** hours, plus `coverage`
(observed fraction of the window) and `n_intervals`. Flagged intervals are the caller's choice to exclude.

### Parameters

| Parameter | Default | Calibrated? |
|---|---|---|
| `buckets` | see section 2 | **No, unverified** |
| `fifo_within_tier` | False | Chosen from simulator tests |
| `cancel_share` | 0.10 | **No. Invented.** Estimate from your own buy/list experiment. |
| `relist_attribution` | 1.0 | **No. Invented.** |
| `wipe_threshold` / `wipe_min_units` | 0.9 / 50 | Heuristic |
| `max_gap_minutes` | 240 | Heuristic |

## 5. Metrics (`engine/metrics.py`)

Buying and selling need different assumptions, on purpose:

- **Buy side: be conservative about liquidity.** Use the HIGH sales end, plus `blind_spot_correction`, with a `safety_buffer`
  via `target_depth(expected_units, blind_spot_correction, safety_buffer)`. Overestimating what will sell makes you size too large.
- **Sell side: be conservative about your fill.** Use LOW/EST sales and your queue position via
  `sell_clearing_price(item_book, expected_sales_units, my_units)`. It joins the deepest price tier that still leaves room
  for the expected sales ahead of you, undercuts when the floor tier is too deep, and reports a partial fill when the
  market will not absorb your whole stack. It never quotes above the highest ask.
- **Depth VWAP** is exact, with partial tiers (`depth_vwap`), not snapped to price walls. `snap_to_tier=True` exists only for comparison; it makes VWAP jump at tier boundaries.
- `AH_CUT = 0.05`. `round_trip_roi(buy, sell)` = `(list_price × 0.95 − buy_vwap) / buy_vwap`.
- `expected_sales(...)`: trailing-window rate, optional same-hour-of-week seasonal component, blend by `seasonal_weight`.
- `daily_volume_quantile(...)`: distribution of daily volumes over a lookback.

**Not a TSM clone.** There is no "sold per day" number from a public source we could validate against; TSM's method is unpublished.

## 6. Backtest rules (`engine/backtest.py`)

- **No look-ahead.** At snapshot k the strategy sees snapshots[0..k] and intervals ending at or before k. `tests/test_backtest.py` perturbs future data and checks earlier decisions do not change.
- **Entry** sweeps the observed ask book at the decision snapshot (you pay real tiers). Optimistic about latency: someone else may buy first.
- **Exit** lists at the queue-position price given expected absorption over `exit_horizon_hours`, net of the 5% cut. Units not expected to sell are valued at `unfilled_haircut` × floor × 0.95.
- **One open position per item.** Cash is tracked; entries fit the cash on hand. Profits are reinvested.
- **P&L is a range.** `run_backtest_range` runs low/est/high absorption and reports all three. Report the range, never one number.
- `DipBuyer` is a reference baseline to beat, not a recommendation.

A simulated P&L says the **machinery** works. It says nothing about whether real markets pay.

## 7. Validation status and honest limits

Method: the simulator (`engine/simulator.py`) runs a market with a ledger of true sales, cancels and expiries. We classify its
snapshots and compare to the ledger (`engine/validation.py`, `tools/validate_classifier.py`).
3 seeds x 96 h, default classifier:

| Item (profile) | coverage | high_viol | est/true | low/true | true/observable (blind spot) |
|---|---|---|---|---|---|
| 1001 staple | 0.965-0.993 | 0 | 0.947 | 0.699 | 2.9x |
| 1002 mid | 0.965-0.993 | 0 | 0.981 | 0.774 | 2.4x |
| 1003 thin | 0.965-0.993 | 0 | 1.107 | 0.986 | 1.14x |
| 1004 very liquid | 0.965-0.993 | 0 | 0.943 | 0.690 | 3.75x |

(`est/true` and `low/true` are measured against sales that were observable in principle, i.e. excluding the blind spot.)

What this does show:
- The bound logic is internally consistent. `high` was never below true observable sales in these runs, and is robust to a non-FIFO market once tier-aware.
- **The blind spot dominates.** On liquid items true volume is roughly 2.4-3.75x what snapshots can see. Classifier cleverness matters less than snapshot frequency and the blind-spot correction.
- Under heavy cancel/relist churn (6x cancel rate, 90% relist), the conservative bound degrades: low-bound violations rose from about 2-3.5% to 3-7%, and the estimate overshot up to 2.2x on the thin item.
- Missed snapshots and shifted `time_left` buckets barely moved results. A demand spike was handled.

What this does **not** show:
- That real players behave like the simulator. Cancel rates, undercut habits, whale behaviour and bot activity are my guesses.
- Anything about Forever.
- That any strategy is profitable.

### Untested in this sandbox
Real Parquet read/write, DuckDB, boto3 against B2, Hugging Face commits. The sandbox blocks PyPI, so those were stubbed.

## 8. Forever adapter checklist

When Forever data exists:
1. Confirm there is an AH API at all, and whether it is commodity-style (per-unit price tiers) as the beta suggested. Unconfirmed.
2. Confirm what `Last-Modified` / snapshot time means. If data comes from addon scans, populate `covered_items`; a partial scan must never be read as "listings vanished".
3. Re-verify `time_left` buckets for the new game.
4. Realmless: decide what `source` is. One market per source. (Nov 12: the fetcher names sources `forever_us_r<ruleset>_h<house>[_commodities]`; which houses are which ruleset's market is still to be established, see 2u.)
5. If listings are per-auction rather than per-unit, implement `kind="auction"` in the classifier first.
6. Re-run the buy/list experiment to recalibrate `cancel_share` and the blind-spot correction. Do not carry retail values over.
7. Non-commodity (gear, weapons, transmog) is a deferred analysis, but the RECORD must be complete from the first Forever hour. Today `fetch.py` stores, per
   realm auction per hour: Blizzard's auction `id` (the key for following one listing across hours), the whole `item` struct untouched (id, context, bonus_lists,
   modifiers, pet fields), `bid`, `buyout`, `quantity`, `time_left`, `snapshot_ts` and `scan_timestamp`; compaction keeps all of it (`item` becomes `item_json`).
   On launch day confirm for Forever: the realm/connected-realm ids and namespace to fetch, that each of those fields exists, and the size of one hourly realm
   file (check it against the B2 cap and the compaction memory before adding realms). Missing fields cannot be recovered later.
8. Forever has NO realms (per AHledger's explainer, citing Blizzard): 18 markets = 3 rulesets (Normal, PvP, RP) x 2 factions x 3 regions (US, EU, CN), plus neutral
   auctioneers (Gadgetzan, Booty Bay, Everlook; 15% cut, faction houses 5%); listings run 2 / 8 / 24 hours (player-observed in game on Nov 13, as in vanilla WoW; the 12 / 24 / 48 hours first written here came from a third-party explainer and is wrong). `source` should be the market id (for example
   `forever.normal.alliance.us`). Unverified: whether Forever has commodity-style stacks at all.
9. NO-API FALLBACK. UPDATE Nov 1, 2026: our own `api_probe` found `dynamic-forever-us` (see 2m): Blizzard knows the namespace and lists 51 realms; static data, the connected-realm index, commodities and the auction-house index were not reachable. As of Oct 26-28 independent probes found no Forever namespace on the Battle.net API (403 for every guess), and the Classic Era / Anniversary auction
   endpoints return 404 (index only, no listings), so Forever may never expose listings. Backup sources, in order: (a) the free AHledger API (api.ahledger.com, no key,
   300 requests/min, aggregates per market: lowest price, median, quantity, auction count; per-scan points for 24 h, hourly buckets for 7 d, daily for 30 / 90 d; terms:
   credit AHledger with a link wherever its data is shown, do not present it as our own scan or resell it as a feed); (b) our own scans through an addon + SavedVariables
   reader (the game allows one full scan per 15 minutes, only with the auction window open; the file is written at logout / reload, so a few updates a day per player);
   (c) pooling scans from friends or guildmates. Sales cannot be inferred from totals alone (see the Undermine check), so listing-level scans matter most for calibration.
10. LAUNCH-DAY PROBES (Market tools, no files saved): `api_probe` asks Battle.net whether a Forever namespace exists (guesses include camelot, forever, classicplus; add
   more as words in item_ids) and, if one answers, which of the realm / auction / commodity paths work and what fields they return; `ahledger_check` lists AHledger's
   endpoints and the shape of their answers. Run `api_probe` before launch and again on Nov 4 and on the days after; run `ahledger_check` once now. Details in 2m.
11. FOREVER LAUNCH PLAYBOOK (what the engine does with the first days, details in 2o). (a) Get ANY data source running from hour 0 (API if `api_probe` finds a namespace;
   otherwise AHledger and/or our own addon scans) and run `daily` every day from launch, so item ages count from launch. (b) From day 1 run `launch_now`: a settled-price and
   settled-stock RANGE per young item from the retail launch prior (`launch_backtest`, stored in engine/launch_prior). (c) Around day 60, when Forever items have their own
   settled level (median over days 28-56), score the retail prior against Forever's own items exactly as `launch_backtest` scores held-out launches; the hit rates say how far
   the ranges can be trusted and whether to widen them. (d) Until then the ranges are a retail prior on an economy that starts empty: treat the SHAPE (steep first week, flat
   by week 5-6) as likely and the LEVELS as unproven.

## 9. Next steps (in order)

1. Loader: Parquet lake (B2/HF via DuckDB) → `Snapshot` list.
2. Choose experiment items from your own v2 data (liquid enough to sell, cheap enough to risk).
3. Buy/list experiment protocol and log template. Real sales are the ground truth we lack.
4. Fit `cancel_share` and the blind-spot correction from that log; re-run validation on real data.
5. Verify `time_left` buckets.
6. Crafting margins, nightly derived job, Discord alerts.

## 2e. v0.5.2: profile guards, feed blips, reconcile

- **Feed blips** (`market.flag_blips`): a snapshot where an item's units listed fall to 30% of normal or less for at most two
  snapshots and are back above 70% right after. Real buyouts last hours. Known example: Eternal Crystal Thu 10-29 18:33 ET
  (about 685k units -> 63,361 -> 685k); Undermine's chart shows the same drop, so it comes from the feed, not from our loader.
  An episode still open at the end of the data is not flagged. Blip hours are left out of the profile (price, quantity, sales).
- **Profile columns:** `price_vs_level` (each hour against that day's own centred 25-hour median, so a week-long trend is not
  read as an hourly effect) and `sold_share` (the slot's share of the day's estimated sales, sums to 1 within a day; hourly
  sales are lumpy and the mean of a few days is dominated by one big hour). `price_median` stays as the raw price.
- **Spike rule:** a move smaller than 5 silver (`min_move_gold`) is never a spike; on a 4-8 silver item one price step is
  25-100%, and Linen Cloth lost 34 of 91 hours to this before.
- **Reconcile** (`engine/reconcile.py`, `tools/lake.py reconcile --log experiment_log.csv`), v0.5.5. Per log row: the snapshot
  before and the first snapshot after posting. Findings from the first real run (47 listings) shaped it:
  - Detection and the blind spot are only measured for listings with NOTHING else at their price (`alone`). Otherwise other
    sellers' units arriving and leaving at the same price swamp the signal (first run: negative "seen" shares, and a blind
    spot of 25% that is really 1 of 6). For `alone` listings the next snapshot showed 100-113% of the units posted.
  - Timing (`still_h` / `gone_h`, a window because snapshots are hourly) is only measured for listings that were also the
    CHEAPEST in the book (`cheapest_at_posting`); it is compared with the hours the classifier's recent rate predicts.
  - `at_front_%` is the share of the next snapshots in which nothing was cheaper than the listing. An unsold listing that
    stayed at the front all 12 hours and was predicted to sell is evidence our rate is overstated; one that was pushed back
    by cheaper listings says nothing about the rate.
  - Queue order (newest-first or not) is NOT read from the log: SAME listings share a price with older units, which
    snapshots cannot tell apart. The `order` check on the book history does that.
  Rows posted with a stale "before" snapshot are marked unusable beyond 90 minutes. Rows whose notes say "abnormal" are kept
  out of the rate check. The log reader accepts tab or comma separated files, "Note 1", item names when item_id is #N/A,
  below/above lane words, and flags batches whose prices disagree by more than 10% (a likely typo).

## 2f. Flip shelves (engine/shelves.py, `shelves` table from `derive`)

One row per item at most: the best shelf of cheap units below a price gap (gap >= 15%), bought cheapest-first up to the unit
and gold limits (`--max-units`, `--max-position-gold`; defaults 300 units, 150 gold), relisted at the tier above the gap
(newest-first puts you at the front of that tier). Columns: units, shelf_units, cost_gold, avg_price_gold, target_gold,
breakeven_gold (= avg / 0.95), net_margin (at target), net_margin_stress (selling 10% under), profit_gold, profit_stress_gold,
sell_hours_low/est/high (units ahead of you after a partial buy + your own units, divided by the sales rate seen while the
price was at the target; falls back to the overall rate, `rate_from_level` = False), cheap_units_ahead, book_share, six
tests (test_price, test_speed, test_size, test_margin, test_regime, test_book = pass / warn / fail) and `verdict` (candidate: no fail and at
most one warn; weak: no fail; no). The tests describe prices and rates; they cannot see other players' intentions.

test_regime compares the cost and the target with the item's longer history (median of all hourly floors we hold, up to 8 days;
long_median_gold, long_p10_gold, long_p90_gold, long_days): fail if avg cost > 1.25x the median, or the last 48 h median is
>= 1.3x the median and the price is now below 0.85x the last 48 h p90 (a market reset in progress), or the target > 1.5x the
median; warn if the target > 1.25x the median or under 3 days of history. cost_vs_long and target_vs_long are the ratios.
The `shelves` table also carries daily_low / daily_est / daily_high (units sold per day) of the item.

## 2g. Real results from Journalator (engine/journalator.py, `tools/lake.py ledger`)

Reads the add-on's saved file `WTF/Account/<ACCOUNT>/SavedVariables/Journalator.lua` (type /reload in game first; the add-on archives
its logs then). The logs sit in `JOURNALATOR_ARCHIVE` as LibSerialize -> raw DEFLATE -> LibDeflate "EncodeForPrint" text; the decoder
is checked against a real file (counts equal the CSV exports). Times are Unix seconds (UTC). A sale's time is when the mail was
collected: an upper bound on when it sold. Sale invoices carry no item link, only the name, so sales are matched to listings by
name and price.
- invoice (buyer): value = total paid. invoice (seller): value = gross, consignment = the 5% cut, deposit = deposit returned;
  money received = value - consignment + deposit (verified on 20 sales).
- an expired listing forfeits its deposit; a sold unit returns it.
- Tables: purchases, sales, postings, failures; `match_listings` (units sold / expired / open per posting, hours to collect, deposit
  lost); `flip_ledger` (per item bought: profit on sold units after the cut, unsold stock at cost, deposits).

## 2h. Item groups (engine/groups.py, `tools/lake.py groups`, table `engine/item_groups.parquet`)

Built from Blizzard's item endpoint (`/data/wow/item/{id}`, namespace static-us), the same call the dictionary job makes. One row
per item: item_class / item_subclass (plain words and ids), quality, item_level, vendor_sell_gold, vendor_buy_gold, and our tags:
`group` ("Crafting materials: Cloth"), `family` (coarse parent), `use` (finer label guessed from the NAME where Blizzard lumps items,
for example Healing potion, Feast / cauldron, Ore or bar; a guess), `siblings` / `tier_guess` (items sharing a name are quality tiers;
tier_guess ranks them by item id and is a guess). Only ids not yet in the table are fetched, so later runs are short. The summary the
command prints gives, per group, items, median price, median sales per day and `spread` (p75 / p25 of sales per day): a group is only
useful for extrapolation if its items behave alike, so spread near 1 is good and a large spread means the group is too coarse.
Community groups (TSM public groups) are not used: they are partial and personal.

### 2i. Group test (engine/grouptest.py, `tools/lake.py grouptest`; reads engine/items + engine/item_groups, writes nothing back)

Leave-one-out: every item is guessed from the OTHER items in its group (median in log space, at least 3 peers), and the same item is
guessed from its family and from all items. The miss is reported as a multiple (x2.0 = about double or half) for sales per day and for
price, scored on every item and again on Medium/High-confidence items only. Verdict per group: "too few to judge" (< 6 scored),
"no better than guessing" (miss not at least 15% smaller than guessing from all items), "helps, family is as good", or "adds to its
family". Also printed: how higher quality tiers compare with the lowest tier of the same name; whether a same-name sibling guesses
better than the group; and, for big groups with spread >= 10, which extra split (item-id band as a stand-in for expansion, quality,
has-tiers, name use) lowers the miss most. Splits tried on the coarse groups: `era` (item-id range, old < 120k, mid 120-200k, previous 200-240k, current 240k+; a rough guess at
the expansion, not Blizzard data), `id_band` (blocks of 20,000), `quality`, `era_quality`, `tiered`, `use`; each slice is printed with its
median sales per day and median price. A rhythm test follows: each item's pattern (share of sales by hour of day and price by hour from
engine/item_hourly, US Eastern, spike/blip/wipe/gap hours left out, items with 96+ usable hours; share of sales by day of week from
engine/item_daily, items with 14+ complete days and every weekday seen twice) is
guessed from the average of the other items in its group, family and all items and from a flat day; verdicts are "group-specific rhythm",
"same rhythm as every item" or "no better than a flat day".
Part 3, lifting together (reads engine/item_daily.parquet, see 2j): quantities drop out because each item's day is compared with ITS OWN
typical day (sales_lift = log10((units that day + 1) / (median day + 1)); price_lift likewise; days need 18+ usable hours, items 14+ days
and a median day of 3+ units). For each item the lift series is correlated with the average of the other items in its group (corr_group)
and with the average of every item OUTSIDE its group (corr_market, so a strong group cannot inflate its own control); extra = the
difference. Under 14 days of history the results are labelled PROVISIONAL (items need only 6 complete days; the median over many items averages
the noise down, so only big groups and families can be read). The day-of-week pattern waits for 14 days. Spike days (sales >= 2x the item's normal): how many times more likely its peers are to lift the same day than on a random
day, in the group (spike_group) and outside it (spike_market). Verdicts: "moves together beyond the market" (extra >= 0.10 and
corr_group >= 0.25), "moves with the whole market", "no shared movement"; "spikes together beyond the market" needs 10+ spike days.
Parts 2 and 3 are the ones that ask whether items MOVE alike; part 1 only asks whether they sell similar quantities.
Nothing here feeds a forecast; it decides which groups are safe to lean on. Planned next:
a model group per item (separate from the official group, which never changes), set only on strong, repeated evidence, every move logged.

## 2j. Daily history per item (engine/daily.py, `tools/lake.py daily`, table `engine/item_daily.parquet`)

`derive` keeps only 8 days of hourly rows (`history_hours`), too short to see whether items move together from day to day. `daily` turns
the hourly series into ONE ROW PER ITEM PER US-EASTERN DAY and merges it into what is stored, so the history only grows:
`item_id, day (YYYY-MM-DD), hours` (usable hours that day: no price spike, listing blip, wipe or long gap, and a sales estimate exists),
`sold_day` (units sold in a 24 hour day, scaled up from the usable hours), `price_day` (median lowest price, gold), `units_day` (median
units listed), `flagged_hours`, `engine_version`. For a day present twice the row with more usable hours wins (the new one on a tie), so
a partial first run is repaired by a later one. A day with under 18 usable hours is stored but not scored. Items covered: those in
engine/items (plus --ids). Run with upload ticked; run again with an earlier `end_date` to backfill. The group test's lifting-together part
needs 14+ complete days per item.

## 2k. Undermine Exchange history (engine/undermine.py, `tools/lake.py undermine` and `undermine_check`; v0.7.16)

Source: https://undermine.exchange/api.html (retail only; regions us/eu/tw/kr; no Forever data). Key in the `UNDERMINE_API_KEY` secret, sent as
`Authorization: ApiKey <key>` with `Accept-Encoding: gzip`. Budget: 3,000 points per sliding hour; a history request costs 3 points compressed.
The client keeps a local count under 2,700 per hour, stops cleanly on HTTP 429 (progress is kept), aborts on 401/403, and never prints the key.

What they give for a commodity: DAILY rows (`day, price, quantity`: price and units listed at the snapshot with the most units that day; back to
2022-09-04 for the items checked, no gaps) and HOURLY rows (`snapshot, price, quantity`: lowest price and total units listed; about 14 days).
They do NOT give sales, listing-by-listing books or Forever. Prices are presumed copper (`undermine_check` measures the ratio to ours).
What it is for: transferable SHAPES (weekday rhythm, how groups move together, how fresh items settle after a patch or launch, holiday and
patch response) as weak priors with wide error bars. Not levels, not sales. Survivorship bias (only items still traded today) and only a few
real launches limit what it can say.

* `undermine` (resumable; tick upload): a balanced sample, at most 30 items per group, spread over era and quality, ordered so any prefix is
  balanced. Default `--batch 800` (2,400 points); run again about an hour later until it prints "All sampled items are done." Writes
  `engine/market_history.parquet` (`item_id, day, price, quantity`) and `engine/market_history_meta.parquet` (`item_id, status ok/empty/not_found,
  fetched_at, first_day, last_day, n_days`) to the PRIVATE dataset only. Items already answered are skipped; network failures are not recorded, so
  they are retried. Prints summary counts only.
* `undermine_check` (about 120 points): about 40 well-measured items (Medium/High confidence, 20+ sold a day, in item_hourly), Undermine hourly rows
  lined up with ours (nearest snapshot within 30 minutes). Reports price ratio (UNITS CHECK, 1.0000 = copper and same feed), units ratio (FEED
  CHECK), and the rank correlation between "units that disappeared from their total this hour" and our sold_est, overall and by how deep the
  stock is compared with hourly sales (tracks well >= 0.6, moderately 0.3-0.6, weakly < 0.3). Summary numbers only.
* Privacy: both modes are excluded from the "Save results" artifact in the workflow; uploads go through a temporary folder, never `out/`.
* Nothing here feeds a forecast yet. Next: a Part 4 of the group test on this long history (weekday rhythm, long-run co-movement, age-aligned
  fresh-item curves).

### 2l. Part 4 of the group test (engine/history.py, `tools/lake.py undermine_test`; v0.7.17)

Reads `engine/market_history` (2k) and `engine/item_groups`; uses no API points; writes no files and prints group-level numbers only (Undermine data stays in the
private dataset). Price and stock are not sales: price = lowest price and stock = units listed at the day's busiest snapshot. Each day is compared with the item's
OWN typical level (the centred 29-day median, lift = log10(value / typical), clipped to +-1), so quantities and slow trends drop out. Only items still traded today are
in the history, so read shapes, not levels.
* 4A weekday rhythm (items with a year of days, 26+ of each weekday): each item's median lift per weekday, re-centred to average 0. An item's pattern is guessed from the
  median pattern of the OTHER items in its group (never itself); vs_flat / vs_all as in part 2; verdict needs 6+ items and a 15% smaller miss, and a swing (best vs worst
  weekday) of at least 3% or it reads "too small to use". stable_r compares the group's pattern in the first and second half of the history; under 0.5 the verdict says
  "(but not stable across years)". Days are as Undermine dates them (probably UTC, so the realm reset may sit a day off).
* 4B moving together: the part 3 test (`comove_by`) on price and stock lifts over years, plus same-day doubling ("spikes"). CONTROL CHANGE (also applies to part 3): the
  "rest of the market" for corr_market is now the MEDIAN over the other groups of each group's mean lift that day (groups with 3+ items, at least 3 other groups), not the
  plain average of every outside item. A few groups with loud shocks of their own used to drag the plain average and make quiet groups look like they "move on their
  own". With fewer than 3 other groups it falls back to the plain outside average.
* 4C fresh items: items that first appear 30+ days after tracking began and have 70+ days of history after that. Price and stock as multiples of the item's own settled
  level (median over days 28-56 of age), median and middle half per age; settle = first age from which the median stays within 15% for 7 days. A week in which 6+
  sampled items (and 2.5x a typical week) first appear is a launch burst; its items are kept apart from the trickle of single new items; the burst weeks are listed so they
  can be checked against real patch / expansion dates, and families with 8+ burst items get their own row. This is the closest retail analogue to Forever's launch.
* Verdicts are screens, not proof: with many small groups a few will look "group-specific" by chance; trust the large groups and the ones that are stable across years.

### 2m. Launch-readiness probes (engine/probe.py, `tools/lake.py api_probe` and `ahledger_check`; v0.7.18)

Neither mode stores anything or writes a file; both print status codes and the SHAPE of answers (field names, types, list lengths, never values), so a job log holds nothing
identifying. They are meant to be run now and again around the Forever launch (Nov 4, 2026).
* `api_probe` (needs the Blizzard credentials the workflow already passes). Builds namespaces as `<static|dynamic>-<name>-us` and asks two cheap paths of each:
  `/data/wow/item-class/index` (static) and `/data/wow/connected-realm/index` (dynamic). Controls: retail, `classic`, `classic1x`, `classicann` must answer 200 (if retail does
  not, the credentials or network are at fault and the report says so). A made-up namespace is the baseline for "Blizzard does not know this" (403 on Oct 26-28). A guess is
  FLAGGED when either status differs from that baseline (a 404 on realms but a 200 on item classes, for example, would mean the namespace exists but has no realms, which is
  what a realmless game might look like). Flagged names, and the known ones for comparison, then get: auctions/commodities, auctions/index, realm/index, market/index, a static
  realm index and item 2589, plus the first connected realm's `auctions` and `auctions/index` when a realm list exists. About 80 requests in all. Candidates are in
  `probe.CANDIDATES` (camelot is in because it is the datamined internal codename; no namespace is called that, but see the Nov 1 note below: the realm names INSIDE the forever namespace start with CAMWOW). Typing words into
  item_ids adds guesses; digits are ignored. This only tests the namespace pattern Blizzard has used for Classic; a Forever API could also arrive as new paths. If a flagged
  namespace answers on auctions, the printed shape is the first look at Forever's listing format and should be checked against checklist items 1, 5 and 8.
* `ahledger_check` asks api.ahledger.com for its own description (`/openapi.json`, `/swagger.json`, `/docs`, `/`, `/v1`, `/api`, `/api/v1`, `/health`), lists every endpoint with its
  parameters and allowed values, then fetches up to 10 GET endpoints that need no parameters and prints their shape. At most 30 requests, one per second, with an honest
  User-Agent. The endpoint paths were NOT known when this was written (the docs could not be opened from the build sandbox), so the mode discovers them; the real puller (markets,
  hourly and daily rows, estimated units sold) is written after its first log is read. Their terms: credit AHledger with a link, do not present their data as our own scan or
  resell it as a feed. Archiving history is not addressed, so ask them before keeping any.


### 2n. First real Part 4 run (Nov 1, 2026; 1,153 sampled items, 1,258,485 item-days, 2022-09-04 to 2026-11-01) and the v0.7.19 changes

What the run said (price and units listed, not sales; survivors only):
* 4C fresh items is the strong result. For the 510 items of the launch-burst weeks, the multiple of the item's own settled price (middle half in brackets): day 0 14.9x (4.0-41.6),
  day 1 6.9x, day 2 5.2x, day 7 2.5x (1.3-4.4), day 14 1.7x (1.1-2.9), day 28 1.5x (1.2-1.8), day 42 0.95x, day 56 0.81x (still drifting down). Units listed, as a share of the
  settled amount: day 0 2%, day 1 9%, day 7 41%, day 14 63%, day 28 91%, day 42 107%. Price settles by about day 38, stock by about day 24. Families differ: gear and gems keep
  a premium longer (day-7 price 3.9x and 3.5x) than materials (1.9x) and consumables (1.7x). The 47 single new items spike less (day 0 5.7x) and settle sooner.
  The burst weeks were Dragonflight launch (2022-11-28), The War Within early access (week of 2024-08-19; early access Aug 22, launch Aug 26) and Midnight early access
  (week of 2026-02-23; early access Feb 26, launch Mar 2), plus smaller patch weeks (2023-05-01 is Patch 10.1). The first day an item exists is its early-access day.
* 4A weekday rhythm: stock peaks Tuesday and is lowest Thursday or Sunday in almost every group, stable across years (stable_r 0.92 overall) but only about 1% overall; gear
  slots show 5-11% (Cloak 5.0%, Feet 10.9%, error cut by about 30%). The PRICE rows were unmeasurable (swing 0.00, vs_flat NaN): for most items the median day's price sits exactly
  at the item's normal level, so a median-based weekday profile is zero everywhere. Not evidence of "no rhythm".
* 4B moving together (day by day): price correlation inside a group is about 0.06, no higher than against the market. Shared moves exist in a few small groups (class glyphs, gear
  Neck, Miscellaneous Reagent: stock correlation 0.46 vs 0.09) and glyph / gear groups spike together (2-3x as likely as normal); with ~40 groups tested, expect some by chance.

Changes in v0.7.19 (`engine/history.py`, `undermine_test`): (1) PRICE is shown twice, median day and average of all days (`price_mean` in `rhythm`), plus `flat` = how often each
family's price is within 0.5% of its normal level; (2) `comove_weekly` repeats the moving-together test on weekly averages (a week needs 4 days; no spikes); (3) fresh-item curves run
to 112 days (ages 70, 84, 112 added) to see where the price finally lands; (4) headings no longer start with "==" (a spreadsheet turns such a line into #ERROR!).

### 2o. Launch forecaster (engine/launch.py, `tools/lake.py launch_backtest` and `launch_now`; v0.7.19)

Turns 4C into a forecast. For an item seen on day k at price P (and P0 on its first day), the settled price (median over days 28-56 of age) is P / m, where m is the multiple items
had on day k. Ranges come from the spread of m among other items. Four guesses are scored on launches that were HIDDEN from the fit (leave one launch out; a launch = burst weeks
within 14 days of each other, 15+ items to test on, 30+ in the others): naive (settled = today's price), age (all other launches' items), family (same family, 15+ items) and path
(age plus the item's own fall since day 0: a + b * log10(P_k / P_0)). Reported per day 1, 2, 3, 5, 7, 10, 14, 21: the typical miss as a multiple, how often the middle-50% and
middle-80% ranges held the truth (should be near 0.5 and 0.8), and the width of the 80% range. `best_model` per metric and day is the smallest miss (the plain age guess unless another
is 3% better). `launch_backtest` with upload stores `engine/launch_prior` (scope all + families with 15+ items; metric price / stock; model age / path; log10 quantiles l10..l90, line a, b).
`settled_estimate()` turns a prior row and an observed price into mid, 50% and 80% ranges (None past 24 days). `launch_now` applies the prior to items young in `engine/item_daily`
(from `daily`; ages count from each item's first day in that table, so the table must start at the launch).
Limits: retail launches add items to an economy that already has gold and stock; Forever starts empty, so levels may differ. The ranges are a prior; checklist item 11 says how they are
scored on Forever's own data. Tested on synthetic launches only (hit rates near 0.5 / 0.8 on hidden launches); the first real result is the `launch_backtest` log.


### 2p. Forecast bake-off (engine/forecast.py, `tools/lake.py forecast_test`; v0.7.22)

Question: for SETTLED items (56+ days past first appearing; the launch forecaster owns the weeks before), which simple method beats "tomorrow equals today", by how much, and are its
error bars honest? Daily price (gold, lowest price) and units listed from `market_history`, in log10, items with 120+ observed days. Horizons 1, 3, 7 days. Walk-forward: the dated span
after its first 56 days is cut so testing starts 40% of the way in and runs in 3 stretches; for each stretch the last 30% of the days before it calibrate the ranges and the days before
that tune the pooled models; every origin is scored (every 3rd day) with only days up to the origin. All methods are scored on exactly the same cases.
Methods: naive; week_ago (same weekday last week); median7; ema50 / ema25 / ema10 (alpha .5 / .25 / .1); weekday (level + learned weekday pattern, the plain-arithmetic cousin of SARIMA); sarima (engine/sarima.py: SARIMA(p,d,q)(P,D,Q)7 per item, parameters
fitted on the days before the calibration stretch and then held fixed while it is filtered forward, best of four specs by AIC: (1,0,1)(1,0,1) around a fixed level, (0,1,1)(0,0,1) local level,
(0,1,1)(0,1,1) airline, (1,1,1)(1,0,1) damped trend; short gaps interpolated, a failed fit falls back to ema25 and is counted; needs scipy, added to the workflow's `pip install` line, nothing in
requirements.txt touched); pooled (one Huber regression across all items: deviation of today from the item's EMA25, EMA50-EMA10, median7-EMA25, weekday of
the target); kinked (pooled with separate slopes for ordinary moves and for spikes beyond 26% from the EMA25, so it can stay put for small moves yet pull back after a spike); pooled_grp (pooled + how far the item's group peers sit from their own EMA25 today: the cheap ablation of whether neighbours help, standing in for a graph model).
Ranges: the method's own signed misses from the calibration days, quantiles q10 / q25 / q75 / q90, kept apart for five levels of recent jumpiness (14-day spread of daily changes), so calm
items get narrower ranges. Measures per method and horizon: miss_pct (median miss as % of price), avg_pct, vs_naive (mean |miss| / naive's, below 1 beats it; this is the "MASE" of the
notes without the in-sample scaling), wape (pooled, pricey items weigh most) and wape_med, bias_pct and track (signed; positive = real price above the guess), rmse_pct, p95_pct, big_pct
(share over 25%), dir_hit (only when the guess moves 3%+ from today) and dir_n, hit50 / hit80 / width80_pct. `best_models`: naive unless another is 3%+ better on average |miss|. Also printed: best guess by family, results by item jumpiness (five levels set on each fold's
calibration days: daily swing, naive's typical and average miss, best method, vs_naive, hit80, width80), and a SARIMA CHECK that rescored every method only on the item-fits where SARIMA
really fitted (an item needs 120 days before the stretch; the rest fall back to ema25).
Limits: retail survivors only (items still traded today), daily data not hourly, price is the lowest price (undercut noise), no sales; tested on synthetic worlds (finds a planted weekday
rhythm, finds a planted shared shock, loses to naive on a random walk, ranges near 0.5 / 0.8 on stationary noise); the first real result is the `forecast_test` log. SARIMA is our own
conditional-least-squares implementation, not statsmodels (the build sandbox cannot install it, so code calling it could not be tested): it recovers planted AR / seasonal / MA parameters,
matches the textbook AR(1) and MA(1) forecasts, reproduces an exponential average with (0,1,1), and never reads days after the origin. If SARIMA wins on the real log, an exact-likelihood
statsmodels fit can be added as one more candidate and compared on the same cases. AIC is used only to pick among the four SARIMA specs; Ljung-Box is not computed: the hidden-days test is the stricter check. Next (after reading the log): a daily forecast LEDGER that stores each day's forecasts with ranges and grades them when the
actual day arrives (prices from our own scans, sales from Journalator), so ranges are re-calibrated on Forever's own misses.

First real `forecast_test` log (Nov 2, 2026; 1,137 items, tests 2024-06-07 to 2026-11-01), read before v0.7.24:
* The target is jumpy: naive's 1-day typical miss is 6% but its average is 28% and 28% of days miss by over 25% (prices sit, then jump). Average miss against naive (vs_naive): price 1 day
  best 1.00 (naive's typical miss still wins), 3 days 0.92 (pooled), 7 days 0.88 (pooled; EMA / weekday 0.89); stock 0.97 / 0.87 / 0.87 (pooled). Crafting materials gain most (0.86-0.87 at 3-7 days).
* SARIMA (our CSS fit) lost: 1.15 / 1.00 / 0.96 against a plain EMA's 1.20 / 0.94 / 0.89 (price). 1,108 of 3,411 item-folds (32%) fell back to ema25 (under 120 days of history before the
  stretch). weekday == ema25 (0.95 vs 0.94 at 3 days; 0.89 vs 0.89 at 7), so the weekly rhythm SARIMA exists to catch is not in daily lowest-price series. pooled_grp == pooled to two decimals:
  group peers add nothing at daily resolution (recipe edges not tested). Ranges honest: hit50 ~0.50, hit80 0.79-0.80 (SARIMA 0.77-0.78); wide: 7-day 80% width 180-240% of price.
* Open: robust price target (the lowest price is dominated by single cheap listings; our own hourly data can define a depth-based price), pooled models work from day 56 while per-item
  models cannot (a Forever point for the first weeks), and v0.7.24 adds the kinked model and the by-jumpiness / SARIMA-fitted-only tables to see where forecasts are tight enough to trade on.

Second `forecast_test` log (v0.7.24, Nov 2, 2026) and v0.7.25:
* SARIMA is out as a default: on the clean subset where it actually fitted (216,749 one-day cases) it scored 1.15 / 1.01 / 0.97 against naive at 1 / 3 / 7 days, plain EMAs 0.88-0.89 at 7 days,
  and its 80% ranges ran narrow (0.75-0.78). `forecast_test` now leaves it out unless the word `sarima` is in item_ids (it was 2.5 of about 3 minutes of run time).
* kinked is only marginally better than pooled (0.91 / 0.87 at 3 / 7 days vs 0.92 / 0.88) and does not recover naive's 1-day typical miss (9.2% vs 6.0%). pooled_grp == pooled again.
* By jumpiness (price): calmest fifth (typical daily swing 7%): naive best at 1, 3, 7 days; average miss 8.6% / 16% / 24%, 80% range 21% / 57% / 93% wide. Jumpiest fifth (daily swing 137%):
  average miss 60% / 104% / 135% for naive, 80% range 375% / 532% / 674% wide; models reach 0.85 / 0.80 of naive at 3 / 7 days. Models help only the jumpier three fifths at 3-7 days. hit80 is
  0.78-0.81 at every level. About 40% of cases are in levels 4-5 (daily swings of 60%+): the lowest-price target itself is the main limit. Stock improves at every level (0.84-0.93 at 3-7 days).
* v0.7.25 adds `target_test` (engine/target.py): our `item_daily.price_day` (median of the day's usable hourly lowest prices, spike hours dropped, 18+ usable hours) against Undermine's
  (lowest price at the busiest snapshot) on shared items and consecutive days: size of daily moves, share over 25%, correlation, and how many of Undermine's 25%+ moves ours also makes
  (confirmed) versus barely registers (blip). Day labels are matched as written (ours US Eastern, theirs probably UTC). Needs item_daily (mode daily, upload ticked) and market_history.

First real `target_test` log (v0.7.25, Nov 2, 2026; only 3 shared days, 2,867 paired changes, 1,042 items) and v0.7.26:
* Our `item_daily.price_day` (median of 18+ hourly lowest prices, spike hours dropped) is NOT much calmer than Undermine's single-snapshot lowest price: average daily move 21.8% vs 24.2%
  (1.1x), share of moves over 25% 21% vs 25%, corr of daily changes 0.49, 77% of item-days within 10% on level (median gap 0.0), of Undermine's 25%+ moves 48% confirmed by ours and 25%
  barely registered. So the day-to-day volatility of the lowest price is mostly real (thin books, undercut cycles), and the forecast limits found in `forecast_test` apply to our own table
  too unless the price definition changes. Caveats: 3 days (about 2 changes per item), different hours (a busiest snapshot vs the whole day) and day labels (ours US Eastern, theirs probably UTC).
* v0.7.26: `item_daily` gains `price_p15` / `price_p30` = the median over the day's usable hours of the price at which the cheapest 15% / 30% of the UNITS listed have been reached (walk up the
  book; engine/daily.py `depth_prices`; vectorised, no per-item loop). One cheap listing sets the floor but cannot set these. Rows stored before v0.7.26 have them empty; rerunning `daily` over
  a day fills them (a tie on usable hours goes to the new row). `target_test` now first compares our own definitions on the same item-days (changes, avg / typ move, share over 25%, jump,
  calmer_x against the floor, how far above the floor each sits), then the Undermine comparison. If a depth price is clearly calmer it becomes the forecast target (TSM's AuctionDB market value is
  the same idea; the addon export's MarketPrice column is the Forever-side equivalent when only scans are available).

### 2q. Hourly forecast bake-off (engine/forecast.py `Cfg` / `HOURLY`, `tools/lake.py forecast_hourly`; v0.7.27)
Same test as 2p, run on OUR OWN hourly snapshots instead of Undermine's daily history. Reads the cached snapshots like mode `daily` (items = engine/items plus item_ids; set `days` to about 14),
writes nothing, prints group-level numbers only. Why: the daily test could not see a 24-hour cycle, and trades happen on an hours horizon.
* Data: `hourly_frame` takes the LAST snapshot in each US Eastern clock hour (the same clock the daily table uses; the repeated hour when clocks go back is merged into one slot, so the cycle
  position stays continuous). Price = lowest unit price (gold), stock = units listed. A snapshot with under half the median number of listings is a partial capture (Oct 26 had 13K-31K against
  262K) and counts as missing; they are listed in the output. An hour with no snapshot is a NaN gap; items with under 72 readings are left out (so the sample leans to items that are almost always listed).
* Settings (`Cfg`, defaults = the daily test, so daily results are unchanged): season 24, horizons 1 / 4 / 12 / 24 hours, 48 hours of burn-in before an item is scored, rolling median of 6,
  jumpiness = spread of hourly changes over 24 hours, every hour is an origin (step 1), 3 folds starting 40% in. Thresholds: a big miss is over 10% and a direction call counts at 1%+.
  Candidates: naive, day_ago (same clock hour yesterday), median6, ema50 / ema25 / ema10 / ema04 (ema04 remembers about a day), hour_of_day (level plus a learned 24-slot pattern, the Holt-Winters
  analogue), pooled / kinked / pooled_grp (as before, with 23 target-hour dummies and one extra feature: the fast average against the ema04 level, so the fit can learn a pull back to the daily level).
  Display names replace the weekly ones (week_ago -> day_ago, median7 -> median6, weekday -> hour_of_day); the engine keeps the internal keys. At 24 hours day_ago equals naive exactly.
  SARIMA is not run: it needs several cycles per item and only days of hours exist (the 24-hour version can be added when weeks have accumulated).
* New guard (also protects the daily test): if a pooled model has too few rows (under 2,000) to fit in a stretch, that stretch is skipped for EVERY method, so all methods stay scored on identical cases.
* "IS THERE A DAILY CYCLE?" (`hour_profile`): per clock hour, how far the typical item sits from its own centred 24-hour average (median over items and days) and the share of items leaning the same
  way (about 0.50 at every hour = no shared cycle, near 1.00 = items move together). Independent of any model.
* Honest limits: about a week of usable hourly history (first snapshots Oct 25 19:31 ET, Oct 26 missing), so the pooled fit's first stretch is thin at 24 hours and every figure is PRELIMINARY;
  retail is the test bed, and Forever's own hourly track record has to be earned the same way.

First real `forecast_hourly` log (v0.7.27, Nov 2, 2026; 2,998 items, 187 clock hours Oct 25 19:00 to Nov 2 13:00 ET, of which the loader had dropped Oct 25 20:00 to Oct 26 18:00 as partial captures, so about 6.75 continuous days):
* Price: "it stays put" is unbeaten at 1 and 4 hours (best rival: pooled 1.08 and 1.01 of naive's average miss). Typical 1-hour miss of naive is 0.00% (more than half of item-hours do not change), average 8.5%, 12.8% of
  cases miss by over 10%; WAPE 11.7%. At 12 and 24 hours kinked / pooled are 0.96 and 0.93 of naive; gains sit in crafting materials (0.91, 0.89), enhancements and the jumpiest fifth of cases (0.91 at 12h, 0.84 at 24h);
  consumables and gems get nothing. Same shape as the daily test: pullback after a spike, nothing else.
* No shared daily price rhythm: the typical item sits 0.00-0.03% from its 24-hour average at every hour, items leaning the same way 0.52-0.58; hour_of_day loses at 1-12 hours (1.65, 1.14, 1.00) and ties at 24 (0.96).
* Stock (units listed) has a small shared daily cycle: lowest 6-9 AM ET, highest 8-10 PM ET, about 5 points peak to trough, 72% of items leaning the same way at 10 PM. Too small to forecast alone (1-hour naive
  miss 12.5%); pooled / kinked are 0.94 / 0.93 of naive at 12 / 24 hours, nothing at 1-4 hours.
* Ranges hold: hit80 0.79-0.82 for every method and horizon (hit50 0.69 for naive at 1 hour because the median change is exactly zero). The calmest fifth of cases has a 1-hour 80% range under 1% wide and holds 83-89%.
  "Calm over the last day" does not carry over a day: the calmest fifth at 24 hours still missed 44% on average (hit80 0.77).
* Caveats found in the log: (1) the 48-hour burn-in was counted in clock hours, so the Oct 26 hole ate half of it and hour_of_day / ema04 had about one day to learn; (2) day_ago's median miss is exactly 10.00% and its 95th
  percentile exactly 400.00%, which points at price steps in the cheapest items (copper granularity), not yet confirmed.
* v0.7.28: burn-in for hourly is now counted in real readings an item has had (`Cfg.age_by_obs`; testing starts once half of the items are burned in); both bake-offs print a BEST GUESS BY PRICE LEVEL table (under 1g /
  1g to 10g / 10g to 100g / 100g and up, by each item's median price) so the result can be checked on items worth trading.

First real `forecast_hourly` price-level split (v0.7.28 log, Nov 2, 2026; same 2,998 items): the average miss of "stays put" falls steeply with price: 1 hour 20.2% (under 1g) / 11.8% (1-10g) / 7.1% (10-100g) /
3.7% (100g and up); 4 hours 43 / 26 / 17 / 8.8%; 12 hours 73 / 45 / 30 / 17%; 24 hours 95 / 62 / 41 / 25%. Nothing beats it at any horizon for 100g and up; 10-100g gains 5% only at 24 hours; the 4-11% pullback gains
at 12-24 hours sit in items under 10g (so the earlier crafting-materials gain is mostly a cheap-item story). Stock gains 4-8% at 12-24 hours in every price tier. The burn-in fix changed nothing (hour_of_day 1.65 / 1.14 /
1.00 / 0.96 again), so there is no daily price rhythm in the floors. hit80 stays 0.79-0.82. The "exactly 10.00%" worry was a coincidence (10.29% now). Reading: for items worth trading the forecast is today's price
plus an honest range; the edge is in range width and sell speed, not in predicting direction.

### 2r. Forecast ledger (engine/ledger.py, `tools/lake.py forecast_ledger`; v0.7.29)
The live record the bake-off cannot give: guesses are written down with ranges BEFORE the day happens and graded against our own daily price (`item_daily.price_day`, complete days only) when it arrives. Run it
after mode `daily`, once a day, with upload ticked. Reads item_daily, market_history (Undermine) and forecast_ledger; writes only engine/forecast_ledger.parquet in the private dataset; prints group-level numbers only.
* Table `forecast_ledger` (one row per origin day x item x horizon x method; never rewritten except `actual` being filled in): made_day (the origin: latest day on which at least half as many items are complete as
  on the best-covered day), item_id, horizon (1, 3 or 7 days), method, guess (gold), lo50 / hi50 / lo80 / hi80 (gold), origin (price on the origin day), jump_bin (1 calmest to 5 jumpiest at the time), target_day,
  actual (gold, empty until the target day has 18+ usable hours), made_at (UTC), engine_version.
* Methods side by side: naive (stays put), ema25 (exponential average, weight 0.25), kinked (the bake-off's pooled regression with separate slopes for small moves and spikes, fitted on the Undermine history before its last
  180 days and applied to OUR series: the test of whether retail-trained coefficients transfer). Eligibility: observed days in the last 14: naive 5, ema25 7, kinked 12 (and 4 day-to-day changes for the jumpiness level).
* Ranges: for each (method, horizon) the q10 / q25 / q75 / q90 of that method's misses over the last 180 days of the Undermine history, kept apart for five jumpiness levels (edges from the same window). A PRIOR: Undermine's
  price is not exactly our price (ours is a median of hourly floors and was about 1.1x calmer), so the scoreboard's hit50 / hit80 on our own series are the check. Recalibrating from our own graded misses is the next step once
  a few weeks of grades exist.
* Honesty rules (all tested): only days up to the origin are used (later days are cut off before any model sees them); a row is not written when the item's target day is already complete; a graded row is never changed;
  a second run on the same origin day writes nothing; the target day must be complete (18+ usable hours) to grade.
* Output: a status line, the prior 80% range widths for naive, rows written, a SCOREBOARD per horizon and method (cases, items, miss_pct, avg_pct, vs_naive on exactly the same cases, bias_pct, hit50, hit80, width80_pct), the
  same by price level (under 1g / 1g-10g / 10g-100g / 100g and up, from the origin price), and what is still waiting for its day.
* Timeline on retail: first guesses today (naive for items with 5+ observed days), ema25 from about Nov 3, kinked from about Nov 7; +1 day grades the next day, +3 after three, +7 after a week. On Forever the same table starts
  at launch: items younger than 24 days belong to the launch forecaster (engine/launch.py), and this ledger takes over per item once it has the days.

### 2s. Daily schedule (v0.7.30)
* `.github/workflows/daily_chain.yml` (identical copy in `tools/`) runs mode `daily` (default `--days 4`, so a run also repairs up to three missed ones) and then mode `forecast_ledger`, both with `--upload --store hf`.
  Manual start only (`workflow_dispatch`, inputs `days` and `end_date`); concurrency group `daily-chain`, never two at once; step 2 does not run if step 1 fails. Needs only the `HF_TOKEN` secret.
* Start time: 06:17 UTC every day. The US Eastern day ends at 05:00 UTC (04:00 UTC in summer time), its last snapshot is published about :31 past the hour and fetched about :01 after, so the day is on the
  Hugging Face mirror by about 05:05 UTC; 06:17 leaves an hour of slack and avoids the top of the hour, when scheduled jobs queue up. 06:17 UTC is 1:17 AM Eastern now and 2:17 AM after the March change.
* The trigger is the owner's existing Cloudflare Worker (the one that starts `compact.yml`; code lives in the Cloudflare dashboard, not in this repo). It reads `event.cron`: the cron "17 6 * * *" starts
  `daily_chain.yml`, any other cron starts `compact.yml` as before. Both calls are `POST /repos/{owner}/{repo}/actions/workflows/{file}/dispatches` with `{"ref": "main"}` (answer 204), using
  the Worker's existing secret `GITHUB_PAT` (no second token). The second cron time is added under the Worker's Settings > Triggers > Cron Triggers.
  If "Daily chain" does not appear in Actions at 06:17 UTC but compaction runs then, the cron text entered in the dashboard does not match the text in the Worker exactly.

### 2t. Forecasts in the front end (v0.7.31; `app.py`, `lib.py`)
* Reads `engine/forecast_ledger.parquet` like the other tables (private dataset, `HF_TOKEN` secret). A missing or empty ledger is fine: the Forecasts tab says none are recorded yet and the item view shows nothing extra.
* Item view (Market / Flips tabs, or the search box): a selector "Forecast drawn on the chart" (methods that have forecasts for the item; default "Stays put", the bar everything must clear) adds to the hourly price chart
  (a) diamonds for the item's daily prices known to the ledger (`origin` on each guess day, `actual` on each graded target day, actual wins), (b) a fan from the latest guess day's price through the
  1 / 3 / 7 day guesses with the 80% (light) and 50% (dark) ranges, and a dotted guess line. A daily price is drawn at midday US Eastern of its day (`lib.day_to_utc`). Below the chart, an expander lists every forecast
  for the item with the real price and "inside 50% range / inside 80% range / outside: higher / outside: lower / waiting". An item with no forecast yet gets a one-line reason (days of own prices needed per method).
* Forecasts tab: counts (recorded, items, graded, waiting); the scoreboard per horizon and method (typical and average miss, "closer than staying put?" = vs_naive, share inside the 50% / 80% ranges, typical real-vs-guess
  lean, typical 80% width, and "first look" below `lib.MIN_TRUST_CASES` = 100 cases); bar charts of the inside-50 / inside-80 shares against their targets; running totals by target day for a chosen horizon (inside 80% and
  vs_naive); an expander with the same scoreboard by price level. Before anything is graded it shows what is waiting and when the first grades arrive.
* `lib.ledger_scoreboard` repeats `engine.ledger.scoreboard` so the front end needs no engine import; a test compares the two on a made-up ledger. Plain pandas only, as the rest of `lib.py`.
* Size: the app downloads the whole ledger (cached 10 minutes). Rows grow by about (items forecast x 9) per day; if that ever becomes slow, the ledger gets split by year or the page reads only recent rows.

### 2u. Forever fetcher (v0.7.32, ruleset layout v0.7.34; `fetch_forever.py`, `.github/workflows/forever_fetch.yml`, copy in `tools/`)
* **v0.7.34 (Nov 12): the primary design is now RULESETS and AUCTION HOUSES, not realms (see "Community post" below). The realm / connected-realm bullets that follow describe the original v0.7.32 design, which stays in the script only as a fallback for when Blizzard serves no ruleset list.**
* A separate script; the retail `fetch.py` is not changed and not imported. Its frame code is a copy of the retail `build_frame` / `variant_key` (a test compares the two when `fetch.py` can be imported; checked by hand against the live
  file on Nov 3: identical frames and variant keys), so the Forever lake reads like the retail lake: `forever_<connected realm id>/year=/month=/day=/hour_HH_MM.parquet`, one row per auction, whole `item` struct kept.
* Each run: realm list (`dynamic-forever-us`) -> for each wanted realm id its realm record -> `connected_realm.href` -> connected realm id -> `.../connected-realm/{cid}/auctions` with If-Modified-Since. Default realms: the eight US PvP
  game realms of the Nov 3 probe (ids 6798, 6922, 6924, 6926 = US1 Realm 2/4/6/8; 6800, 6930, 6932, 6934 = US2 Realm 2/4/6/8). Override with the workflow input `realm_ids`, the repository variable `FOREVER_REALM_IDS` (v0.7.33; input wins) or env `FOREVER_REALM_IDS`; if the realm list is live and none of the wanted ids is in it the run alerts and prints the list; the auction path with `FOREVER_AUCTION_URL`
  (use it if Blizzard serves listings somewhere else). Realms are shards of one ruleset if the Nov 3 probe's one-connected-realm-per-realm reading is wrong, otherwise eight separate markets: the first week of data says which.
* Storage: Hugging Face only, a separate private dataset (default `wow-forever-data-lake`, constant `HF_REPO_ID`; created on the first commit if the token may create repositories). No Backblaze, so no new cap pressure and no new key. Each live run is ONE
  commit holding the new snapshots plus `system/forever_markers.json` (last Last-Modified per source) and `system/forever_sources.json` (source -> realm id, name, connected realm id). Markers travel with the data, so a failed commit advances nothing.
* Dark is not a failure: 403 / 404 from Blizzard (realm list, realm record, auctions) means "not served yet" and the run ends green with a one-line summary. The first time a source returns auctions, one Discord message says Forever is live
  (needs the `DISCORD_WEBHOOK_URL` secret). A 200 with an empty auction list is logged and kept out. 429 / 5xx are retried three times, then count as failures (red run + alert); a realm that fails does not stop the others.
* Switch: the job runs after every run of "Hourly Auction Extractor" (`workflow_run`) only while the repository variable `FOREVER_ENABLED` is `true`; a hand-started run always goes. Secrets: BLIZZARD_CLIENT_ID / SECRET, HF_TOKEN (write access to the
  Forever dataset), optional DISCORD_WEBHOOK_URL. Error text has the dataset name blanked out (`clean()`), so no account name reaches a job log.
* v0.7.34 ruleset design. Each run: `GET /data/wow/ruleset/{rs}/auctions/index` for each ruleset in `FOREVER_RULESETS` (default `1` = PvP) -> house ids and names -> for every house that has listings (or only `FOREVER_HOUSE_IDS`)
  `/ruleset/{rs}/auctions/{house}` (regular auctions, price field `buyout`) and `/ruleset/{rs}/auctions/{house}/commodities` (price field `unit_price`), each with If-Modified-Since (a 200 whose Last-Modified equals the stored marker also counts as unchanged).
  Sources: `forever_us_r<ruleset>_h<house>` (regular) and `forever_us_r<ruleset>_h<house>_commodities`; region comes from the namespace's last word, so a later EU record cannot collide. Lake path `<source>/year=/month=/day=/hour_HH_MM.parquet`, one commit per run with
  `system/forever_markers.json` and `system/forever_sources.json` (source -> region, ruleset, house id, house name, kind). A house whose answer has no `auctions` array is 'empty' (kept out, marker not advanced). Frame code unchanged (regular and commodity rows keep their own price column).
  Every run logs one line per house (listings, regular and commodities), notes any sources that came back with IDENTICAL content, and logs the MB written. Workflow inputs / variables: `rulesets` / `FOREVER_RULESETS`, `house_ids` / `FOREVER_HOUSE_IDS` (input wins).
  House-list route: `/ruleset/{rs}/auctions/` is tried first, then `/ruleset/{rs}/auctions/index` (the spelling changed between Nov 5 and Nov 6; see the forum thread note). Dark on both = not served.
  RULESET CHECK, once: the community post says every house id appears under all four ruleset indexes and that house 116 returned identical content through rulesets 1 and 2; the forum thread says the same for house 113 through rulesets 1, 2, 3. The script re-reads the biggest regular-auctions snapshot of its first live run through the other rulesets (2, 3, 15) and compares content
  (only trusted when the Last-Modified times match, otherwise it retries next hour). Answer stored in the markers file under `_ruleset_check` and logged; Discord is told if the data DIFFERS (then every ruleset is its own market and `FOREVER_RULESETS` must list them all).
  Volume to watch: up to two files per non-empty house per hour. About twelve non-empty US houses is about 24 files and a few MB per hour; the log's MB figure is the number to extrapolate against the 100 GB free Hugging Face storage and the 100k-file guideline. Forever compaction is not built yet.
* Finding the player's market (v0.7.35; `forever_find.py`, workflow "Forever Find Listing", copy in `tools/`): hand-started only, reads Blizzard's LIVE data (no Hugging Face, no Discord, nothing written), and prints for every house the count of listings of one item and the exact-price match
  (regular auctions on `buyout`, commodities on `unit_price`, copper), with each house's Last-Modified so a not-yet-refreshed snapshot is recognisable. Inputs default to the Nov 13 test: 1 Linen Cloth (item 2589, a commodity in Forever per the community post) at 54321 copper (5g 43s 21c). Method: post ONE
  distinctive listing on your faction's auction house, wait for the refresh (not confirmed for Forever, assume up to an hour), run it; the house(s) it names are the market of that ruleset and faction. Then `FOREVER_HOUSE_IDS` can be cut down (see the Nov 13 sizing: 12.2 MB and 24 files per hourly run for all 12 houses).
* RESULT of the Nov 13 finder test (US PvP ruleset player, listed 1 Linen Cloth for 54321 copper at about 8:27 AM ET on the player's faction auction house): the live data at 14:22 GMT (9:22 AM ET) held it in HOUSE 110 (an Alliance house), as a COMMODITY (auction id 62875253, quantity 1, unit_price 54321),
  and in no other house. So the PvP market in the US is the set {110 Alliance, 113 Horde, 116 Blackwater} (the grouping of 113 and 116 with 110 comes from the community post's table and is not yet verified by a listing in the Blackwater house), and the player is on the Alliance side.
  Other facts from that run: all 15 houses carried Last-Modified times within 5 seconds of each other (14:22:32 to 14:22:37 GMT), so Blizzard appears to refresh every house together once an hour at about :22; the first refresh after the listing (55 minutes later) already contained it; and `time_left` read MEDIUM
  55 minutes after posting. The player chose the 2-HOUR duration (Forever offers 2 / 8 / 24 hours, as vanilla did; TBC changed it to 12 / 24 / 48), so about 65 minutes were left at that read, which fits Classic's labels (SHORT under 30 minutes, MEDIUM 30 minutes to 2 hours, LONG 2 to 12 hours, VERY_LONG over 12 hours). One point only. Prediction to test with the hourly lake: auction 62875253 reads SHORT at the ~10:22 AM ET refresh and is gone at ~11:22 AM (it expires about 10:27). Implications once confirmed: a first-seen label gives the duration class (VERY_LONG = the 24 h duration; LONG = 8 h, or a 24 h listing past 12 h; MEDIUM or SHORT = 2 h or an older one), and a 2 h listing is visible in at most two hourly snapshots, so listings that appear and vanish between refreshes are a much larger blind spot than in retail (checklist item 6: recalibrate `cancel_share` and the blind-spot correction from Forever data, do not carry retail values over).
* Hugging Face trouble (v0.7.36): on Nov 16 one hourly run fetched all 24 snapshots from Blizzard and then failed because Hugging Face answered the commit with HTTP 500 for longer than the 3 tries over 6 seconds the script allowed; nothing advanced (by design), a Discord alert went out, and the next trigger 30 minutes later
  committed normally. Now: the commit is tried 5 times over about four minutes (15 s, 30 s, 60 s, 120 s) and reading the markers / sources files 4 times (5 s, 10 s, 20 s); only 5xx, 429 and network errors are retried (a wrong token or missing permission fails at once). A gap is unlikely after such a failure, because Blizzard refreshes hourly
  at about :22 and the retry comes within 30 minutes, so it sees the same snapshot; the planned Forever health check will confirm the hours are all present.
* Not yet Forever-aware: the engine (`tools/lake.py` reads source `commodities`; per-auction `kind="auction"` classification is checklist item 5) and the front end. They wait for the first real files; the lake name will become a setting then.

Community post (Nov 12, 2026, Reddit r/wowforever, supplied by the user; unofficial, written with AI help and checked by its author; every claim below is UNVERIFIED until the v0.7.34 fetcher's first run confirms it).
Claims: Forever auctions are exposed under a RULESET, not a connected realm (so every `connected-realm/{id}/auctions` path 404s, as our probes saw); namespaces `dynamic-forever-us` / `dynamic-forever-eu`; routes (all need `?namespace=`, keep the `/index` suffix, the bare `/ruleset/{id}/auctions` is 404):
`/data/wow/region/index`, `/region/{id}` (91 = NA, 93 = EU, patch 1.60.1), `/ruleset/index`, `/ruleset/{id}` (1 PvP, 2 Normal, 3 Roleplay, 15 Roleplay PvP, all UP), `/ruleset/{id}/auctions/index`, `/ruleset/{id}/auctions/{house}`, `/ruleset/{id}/auctions/{house}/commodities`.
Houses (the same 15 ids in every ruleset index and in both regions): Alliance 110 111 112 119 123, Horde 113 114 115 120 124, Blackwater (neutral) 116 117 118 121 125, i.e. five sets of three; houses 112 / 115 / 118 had metadata only. Launch-day US listing counts:
110 43,137, 111 48,070, 113 59,781, 114 53,918, 116 259, 117 288, 119 6,541, 120 5,257, 121 14, 123 5,827, 124 7,578, 125 6; commodities 110 25,971, 113 24,624, 116 883. Regular auction rows `{id, item{id[, bonus_lists]}, quantity, buyout, time_left}`; commodity rows `{id, item{id}, quantity, unit_price, time_left}`.
Caveat from the author: the ruleset-to-house mapping is not clean (house 116 returned identical content through rulesets 1 and 2); treat house id plus returned data as authoritative. Corroboration that the layout is plausible: Blizzard's own Forever material says rulesets replace the realm-selection screen
(icy-veins, 'Rulesets Replace Realms in WoW Forever'). Consequence: the 'realms' we preloaded (CAMWOW US2 Realm 6 PvP = id 6932, which is also the realm name the user's addon read from the mailbox in game) are internal shards of one ruleset; a market is a (ruleset, faction) house, and which house set belongs to which ruleset is
NOT known yet (to find out: list a distinctive auction in game and look for it in the data; or the ruleset check above). Cost of the miss: the API answered from launch day (Nov 5) but our probes and the fetcher only knew connected-realm paths, so about a week of hourly Forever snapshots was not collected and cannot be recovered from the API.

Blizzard-forum thread ("WoW: Forever API: what works so far, plus a TS client", API Discussion, posted Nov 5 and updated Nov 6 by a community developer; no Blizzard staff replies; also unofficial). It agrees with the Reddit post on the layout and CORRECTS or adds:
* Route spelling changed between launch day and Nov 6. Nov 5: `/data/wow/ruleset/{id}/auctions` was 404 (the ruleset record's own `auctions` link ends in a slash that matched no route). Nov 6, 8:41 am: the house list answers at the TRAILING-SLASH form `/data/wow/ruleset/{id}/auctions/` and the author says the slash behaviour 'has reversed'. The Reddit post (tested Nov 5) says `/auctions/index` works. v0.7.34 tries `/auctions/` first, then `/auctions/index`.
* House answers: `/ruleset/{id}/auctions/{house}` -> `{id, name, auctions, commodities, ruleset}`; `/ruleset/{id}/auctions/{house}/commodities` -> `{auctions: [{id, item, quantity, unit_price, time_left}]}`; the old `/data/wow/auctions/commodities` still 404. 15 houses per ruleset in every region: ids 110-121 and 123-125, five each of Alliance, Horde and Blackwater Auction House; 112, 115, 118 have no `auctions` field (optional).
* DUPLICATE DATA: every ruleset lists the same houses with identical auctions (house 113 returns the same ~68k auction ids through rulesets 1, 2 and 3; ruleset 999 answers 404 but 'does not filter results'); the author says it may be a bug and warns not to sum totals across rulesets. So the URL's ruleset does not select a market; the house id does. v0.7.34 reads through one ruleset (default 1) and its one-time ruleset check should answer 'same'.
* Auction rows are retail-like: `id`, `item` (`id`, `context`, `bonus_lists`, `modifiers`), `buyout`, optional `bid`, `quantity`, `time_left`; SOME ARE BID-ONLY with no `buyout` (the engine must not treat a missing buyout as zero). Commodity rows use `unit_price`. The busiest houses hold 50-68k auctions, about 9 MB per response, no pagination mentioned. Rate limits, Last-Modified behaviour: not covered (the Reddit post says Last-Modified is present).
* Static item gaps: in one EU Alliance house 652 of 1,515 distinct item ids (43%) returned 404 from `/data/wow/item/{id}` in `static-forever` (example: item 720, Brawler Gloves). A Forever items table built only from the static namespace would miss names; fall back to the retail / classic item data for those ids. Static version at the time: `1.60.1_70399` (pin with `static-1.60.1_70399-forever-{region}`).
* Namespaces `static-`, `dynamic-`, `profile-forever-{region}` exist for US, EU, KR, TW (CN needs its own client); rulesets 1, 2, 3, 15 in EU and US, only 1 and 2 in KR and TW. Realm index 404 and realm search 0 results (rulesets replace realms).
* CHARACTERS (answers the Nov 5 question 'can we look up a character by name'): a Forever character is a first name plus a surname, unique per region, slug `{name}-{surname}` in lowercase. `/profile/wow/character/{name}-{surname}?namespace=profile-forever-{region}` (no realm in the path); the profile has `surname` and `ruleset` instead of `realm`. Only visible from level 10 and only after the character has logged out (earlier requests 404); `character-media` can lag by 12+ hours. So a lookup would reveal the character's RULESET, not a realm or a house; passing the name through a GitHub secret would keep it out of logs. Not built.

Fourth `api_probe` log (Nov 4, 2026, about 5 PM ET, an hour before the expected go-live): CHANGES. Forever STATIC data is now served: `static /data/wow/item/2589` and the item classes went 403 -> 200 (the first flip on the launch-day
watch list). The DYNAMIC realm index went backwards: 404 in US, EU and TW (it was 200 with 51 CAMWOW test realms on Nov 3), connected realms 404, commodities / auction-house index / listings unreachable. Reading (a guess, unverified): Blizzard cleared the
staging realm list while setting up the real launch realms, so the preloaded realm ids (6798 ...) may not exist after launch. Consequences: (1) v0.7.33 makes the realm ids settable without a push (repository variable `FOREVER_REALM_IDS`, or the workflow
input) and alerts, with the realm list in the message, when the list is live but none of the wanted ids is in it; (2) Forever item names / classes can now be read from the static namespace (an items table for Forever is possible before listings exist).

First real `api_probe` log (Nov 1, 2026, 21:4x ET), and what v0.7.20 adds to the mode:
* Known namespaces behaved as expected (retail, classic, classic1x, classicann all 200); the made-up namespace answered 403 on both paths. Of 30 guesses exactly one differed: `forever`
  (`static-forever-us` item classes 403, `dynamic-forever-us` connected-realm index 404). `camelot` and every other guess matched the made-up one.
* Followed up, `dynamic-forever-us` `/data/wow/realm/index` answered 200 with 51 realm entries (fields key, name, id, slug). Commodities, `auctions/index` and `market/index` answered 404;
  static realm index and item 2589 under `static-forever-us` answered 403 (static data not published). Compare: classic 50 realms and full listings, classic1x 66 realms with an auction-house
  index of 3 houses but no listing path, classicann 5 realms, same. So Blizzard has created a Forever dynamic namespace with a realm list; whether auction data will be served, and under
  which path, is not yet visible. Era-style (index only, no listings) is a live possibility and is what the fallbacks in checklist item 9 are for.
* 51 realm entries sits oddly with "no realms, 18 markets" (6 US markets would be expected); the entry names will say what they are.
* v0.7.20: for any flagged namespace the probe now (1) prints the realm names and ids, (2) follows the first three realms through `/data/wow/realm/{slug}`, the connected realm it names,
  `auctions/index`, `auctions` and the first auction house's listing, (3) asks the eu, kr and tw hosts the same realm-index question, (4) prints a plain VERDICT (namespace known, realms,
  static data, auction index reachable, auction LISTINGS reachable). `classic` and `classic1x` get the same follow-up for comparison. Realm names are game data, not account data, so they are printed.

Second `api_probe` log (Nov 1, 2026, ~21:55 ET) and v0.7.21:
* Same statuses as the first run (still only `forever` flagged; realm index 200, connected-realm records 404, no auction path reachable). New: the 51 realm names, all starting "CAMWOW" (almost
  certainly Camelot WoW; the earlier "no Camelot in the API" answer had only looked at namespace names). 25 look like game servers ("US1 Realm 1 PvE" .. "Realm 10 RP": clusters US1 10, US2 11,
  AU1 4; rulesets PvE 9, PvP 9, RP PvP 4, RP 3); 26 look like internal infrastructure (US2 CSI 80-88 and 180-188 = 18, Web x3, GMSS x3, Account, Log). That looks like a staging / test realm list, not the
  launch market list. EU answers with 26 realms, Taiwan 5, Korea 403.
* Hypothesis (from beta play: one US PvP server, but a friend showed on "PvP 2" and the user on "PvP"): the realms are SHARDS of one logical server per ruleset, all sharing one market. Test:
  each realm record names its connected realm (`connected_realm.href`); in Classic a connected realm is what shares one auction house. v0.7.21 reads every realm record and prints how many
  different connected realms the realms point to, with the ruleset mix of each. Few connected realms for many realms supports the shard idea and tells us how many separate markets (sources) to
  expect; one connected realm per realm says the list is not grouped (yet). The connected-realm records themselves (`/data/wow/connected-realm/{id}`) still answered 404 on Nov 1.
* Also printed since v0.7.21: the realm names of the EU / KR / TW namespaces that answer.

Third `api_probe` log (Nov 3, 2026, afternoon ET): no change in what Blizzard serves for Forever. `forever` is still the only flagged namespace (item classes 403, connected realms 404); realm index 200 with the same 51 CAMWOW entries
(Normal 35, PvP 9, PvP RP 4, Roleplaying 3); static item 2589 403; commodities, auction-house index and every connected-realm path 404; realm records for the first three realms answer 200 but their connected-realm records 404.
* New: the realm map (first run with v0.7.21's mapping): 51 realm records point to 51 DIFFERENT connected realms, so nothing in the list says realms share an auction house. That is no support for the shard idea (one market
  per ruleset), but weak evidence either way: the connected-realm records themselves are still 404 and the list looks like a staging list, so the mapping may be placeholders.
* New: Korea answers 404 on the realm index where it answered 403 on Nov 1 (403 = Blizzard does not know the namespace, 404 = it does and finds nothing there): the Korea namespace appears to have been created since. EU 26 realms, TW 5, unchanged.
* To watch on launch day (Nov 4): static `item/2589` going 403 -> 200 (item data published), then `connected-realm/{id}` and `connected-realm/{id}/auctions` going 404 -> 200 (listings). Run `api_probe` at launch and a few times through the day.

### 2v. Permanent hourly history and the buy-window test (v0.7.37; `engine/daily.py` `hourly_long`, `engine/windows.py`, `tools/buy_windows.py`, `.github/workflows/buy_windows.yml`, copy in `tools/`)
* Why: `item_hourly` (derive) keeps 8 days, too short to test whether a time of day or a weekday is cheaper to buy on. The daily run (mode `daily`, part of the Daily chain) now also writes the HOURLY rows it already builds to
  `engine/hourly/h_YYYY-MM-DD.parquet` in the private dataset, one file per US Eastern day, in the same commit as `item_daily`. Columns: `item_id, ts (naive UTC), floor_gold, units_listed, u5, u10, p15, p30, spike, blip, flag_wipe, flag_long_gap`.
  `u5` / `u10` are the units listed at or below 1.05 / 1.10 times the floor (how many a plan could buy near the floor); `p15` / `p30` are the depth prices. A day file is merged with the stored one row by row (same item and hour: the newer row wins;
  rows only the old file has are kept), so a partial recompute never shrinks a day. Rows within 12 hours of either end of the loaded window are NOT written (the spike and blip flags look 12 hours either side, so edge rows have half the evidence);
  the next run writes them from the middle of its window. Consequence: a day is complete after the following day's run; to backfill, run the Daily chain with `days` 7 and `end_date` set so windows overlap by at least a day.
* Size: a few MB a day (items x 24 hours x 12 columns), 365 files a year, one folder: far inside Hugging Face's guideline of under 10,000 files per folder.
* The test (`tools/buy_windows.py`, manual workflow "Buy windows", reads only): WALK-FORWARD. For each test day it learns the cheapest `window` hours (default 3, US Eastern, no wrap past midnight) only from earlier days, then looks up what that
  window cost on the test day against the mean over all hours of the same day (a random-hour buy). Prices are the log ratio of an hour's price to the item's median that day (clipped at +-1), averaged over the items of a pool: all items,
  three price tiers (under 1g, 1g to 100g, 100g and up), and each item group (`engine/item_groups`). Savings are shown with a 90% range from a block bootstrap over days (blocks of 3, because neighbouring days resemble each other).
  Verdicts: "holds on later days" (range above zero and saving at least 0.5%), "no pattern visible", "worse than random", "too few test days" (under 10). The first 10 days of history are learning only (retail hourly data starts Oct 25, so on Nov 16 about 12 test days exist: a thin first answer that firms up daily).
  The "oracle" column is the best window of each day, which nobody can know in advance; in pure noise it is always positive, which is why it is shown as an upper limit and never as a result.
* Day of week: each day's low price (10th percentile of its usable hourly prices, about the 3 cheapest hours) against the centred 7-day geometric mean of the same item's lows; averaged per weekday; the walk-forward version learns the cheapest
  two weekdays from days at least 4 earlier (a day's 7-day level reaches 3 days ahead) and grades every test day that falls on them against the average of all test days (v0.7.38; v0.7.37 counted only days landing on ONE weekday and needed about three times as long). It needs 28 days of learning and 3 observations per weekday, grades nothing before 32 days of hourly history and needs about 53 days (8 weeks) for a verdict (6 chosen days). Earlier tests on years of
  daily retail data (4A) found no usable weekday rhythm in the median price; this tests the LOW price, which a buyer actually gets.
* Resale check: buy at the item's mean price inside the learned window on a test day, sell at that item's median price k = 1, 2, 3 days later after the AH cut (`--cut`, default 0.05; retail has no deposit in this arithmetic). Reported: the share of
  item-days leaving at least 5% (the rule chosen on Nov 16: the buy price must leave 5% profit AFTER the cut, which at a 5% cut means buying at 90.5% of the later market price or lower) for the learned window and for a random hour, plus the average margin.
  If the learned window is not clearly better than a random hour, time of day alone does not make a resale profit and a price dip against the item's own range has to do the work (the buy-plan ledger, next step).
* Excluded hours: `blip` (the feed itself looked wrong), `flag_wipe`, `flag_long_gap`. Short dips and spikes stay IN: a dip is what a buyer is looking for.
* Forever: the same code runs on Forever hourly data once there is enough of it (data starts about Nov 13: a first look at the hour of day about Nov 27, a graded verdict about Dec 3; weekday numbers about Dec 15 and a verdict about Jan 5). Forever's snapshots are hourly like retail, but its listings last 2 / 8 / 24 hours, so a cheap dump can
  be gone between two snapshots; recalibrate on Forever data rather than trusting retail's answer. Forever's AH cut (5% or 15% in the notes) is unverified: use the cut seen in a sale mail.

* v0.7.38 changes, after the first real report (Nov 16, 20 stored days Oct 27 to Nov 15, 3,000 items, 1.39M hourly rows):
  - The clock test now compares each hour with the item's median over the 25 hours AROUND it (`WindowConfig.reference = "rolling"`), not with the median of the same US Eastern day. Against the day's median a steady price slide across days makes evenings
    look cheap (a synthetic market sliding 4% a day shows a spurious 1.5%+ evening saving in the old mode, about 0 in the new one). `reference = "day"` keeps the first version for comparison.
  - The resale check also reports the MEDIAN margin and the share of buys that LOSE the profit bar (5% or more lost), because the mean margin is dominated by a few items that spiked and a hit rate means nothing without the loss rate beside it.
  - Group rows are capped (top 12, best-first) with a note: with 100+ pools some look good by luck. Judge the broad rows first.
  - DIP TEST (`engine/dips.py`, printed in the same report): the trigger line is the bottom fifth of the item's usable hourly prices over its PREVIOUS 7 days (`--lookback`), and a dip is a price at or under that line and at least 3% under the same
    days' median (the second condition stops a flat item with tied prices from dipping all day). The buy is the first dip hour of a US Eastern day, so the rule is causal and needs no hold-out. Each buy is compared, with the same sale price k days
    later (the item's median price that day, minus the cut), with buying at the average hour of the SAME item-day and with the average hour of every item-day. Reported: dip-days, share of item-days with a dip, units listed within 5% of the floor at the
    dip hour (what a plan could take), median discount, gain share (5% or more left), loss share (5% or more lost), median margin, the EDGE over the random hour (average per day, 90% block-bootstrap range) and a resale verdict ("resale clears 5%"
    needs the median buy to clear the bar and gains to outnumber losses). A split by dip depth (3-6%, 6-10%, 10-20%, 20%+ under the median) shows which dips can pay: a resale needs about a 10.5% rise from the buy price.
    The edge by itself is NOT a resale result: in pure noise any low hour is below the average hour, so the edge is large and the median margin is about +1%. For a crafting input (copper ore now, tin later) the edge IS the saving over buying
    at a random time. Dips that are really lasting level drops do not come back; the median margin shows them (synthetic test: a 20% step down gives a negative median margin). If an intraday cycle exists the dip rule fires in its cheap hours, so part
    of the edge is the clock effect.
  - First report findings (preview, every row "too few test days" because pools had 8-9 graded days against the 10 needed): the all-items profile runs about +0.5% to +0.7% above the day's median at 06-09h ET and about -2% from 16h to midnight; 22 of the
    25 listed pools chose a window starting between 15h and 21h; the all-items learned window saved 1.5% (1.1% to 1.8%) against a random hour; the resale check showed no gain from the learned window (next-day share clearing 5%: 13.1% vs 14.7% random; two days
    21.0% vs 20.2%; three days 25.7% vs 24.2%). Weekday profile: 2 days per weekday, meaningless. These were measured against the day's median (the first reference), so the drift-proof rerun may move them.
  - Memory: the tool reads only the eight columns it uses; about 2.4 GB at 3,000 items x 45 days (3.2M rows), run time about 40 seconds. Use `--days` to cap if the run ever runs out of memory (a runner has 7 GB).
* First real report with the drift-proof reference and the dip test (Nov 16, 1:41 PM ET, same 20 days, 3,000 items; pools had 8-9 graded days against the 10 needed, so every clock row still said "too few test days"):
  - Clock: with the rolling reference the all-items profile is flat (about -1.1% at 00h to +0.5% at 08h; the earlier -2% evening dip was the price slide). The learned window saves +0.2% (-0.1% to +0.4%) for all items, +0.2% for items over
    100g, +0.5% for 1g-100g and +2.1% (+1.3% to +3.3%, window 00-03h) for items under 1g; item groups' windows scatter across the clock instead of clustering in the evening. The resale check shows no benefit from the learned window
    (next-day gain 14.8% vs 14.8% for a random hour; median margin -5.0% vs -5.6%). Conclusion for planning: there is no reliable time of day to buy at; the clock is worth 0-2% at most, so a plan is a PRICE trigger, not a clock time.
  - Dips (median margins after the 5% cut, sale at the item's median price k days later; sale k = 1 / 2 / 3 days): all items, dips 3-10% under the 7-day median about -5% (just the cut); 10-20% under -2.6% / +1.3% / +4.4%;
    20%+ under +27.0% / +36.2% / +42.3% with gain 62.7% / 67.6% / 70.7% and loss 32.6% / 28.4% / 25.4% (loss as then defined, see below), median 28 units near the floor, about a third of item-days had one. Items under 1g, 20%+ under: +52.0% / +59.8% / +67.2%,
    74 units. Items over 100g, 20%+ under: -5.0% / +15.7% / +25.5% with 13 units (a 100g+ dip does not pay after one day). Typical dip hour: 20.5% under the median, 60% of item-days had a dip of 3% or more.
    The "edge" figure (+43%) was a mean dominated by outliers; v0.7.39 reports the median instead.
  - Not yet known, and decisive: whether the dip is still there when a person can act (the data are hourly snapshots published about :31 past the hour), whether the units near the floor can be sold at the later median price, and whether 12 graded days
    in one market regime generalise. Events overlap (an item that stays down is an event on several days), so the printed ranges are too narrow.
* v0.7.39 changes: (1) resale "loss" now means the price fell by `min_profit` or more, a margin of -(cut + min_profit) = -10% or worse. v0.7.38 counted a margin of -5% or worse, which includes every flat price (a flat price loses exactly the cut), so loss shares looked
    high everywhere; a flat price is now neither a gain nor a loss and the dip depth table shows gain / even / loss. (2) The dip edge is the median of each day's paired differences, averaged over days. (3) CAN YOU STILL BUY IT: for each dip, the
    price and the units near the floor 1, 2 and 3 hours after the first dip hour (`DipConfig.lags`); "still there" = within 5% (`arrive_tol`) of the dip price; the margin is buying at that hour's price, selling k days later. If "still there" falls fast, only an
    instant alert helps; if it stays high, a check once or twice a day catches it. (4) Sell-through: units near the floor against the item's normal sales (`sold_baseline`: median `sold_day` of the previous 7 days from item_daily): days to sell, and a typical plan
    (at most 2 days of normal sales and never more than the units near the floor) with its cost and expected profit in gold; items without a sales history have empty plan columns. (5) Events per day. The tool reads engine/item_daily.parquet for (4).
* v0.7.39, second half: BUY-BELOW PRICES for gathering inventory (`engine/targets.py`, printed in the same report, shopping list written to `out/buy_targets.csv`). Asked on Nov 16, 1:46 PM ET after the first dip report: "step back from reselling and
    focus on gathering inventory at the best price... establish the minimum reasonable price for items... if there are daily or hourly trends, guidance on when that best price might be seen; in-game scanning then determines if that price is on the market."
  - Targets, per item, from its own previous 7 days of usable hourly prices (floor, or p15 with `--price p15`): good = the 25th percentile, great = the 10th, steal = the 3rd (about the lowest price it touches in a week without trusting one freak hour).
  - Calibration, walk-forward: at the US Eastern midnight of every day the targets are set from the hours BEFORE it (a test checks that changing the day's own prices moves nothing), then the next 1, 3 and 7 days are checked: reached (any hourly snapshot at or under the
    target), hours to the first hit, units listed within 5% of the floor at that hit, and the saving of that first hit against the average price over the window. Results are pooled by price tier (everything, under 1g, 1g-100g, 100g+), target tier and the DEPTH
    of the target under the item's 7-day median (under 3%, 3-10%, 10-20%, 20%+), because a depth behaves alike across items and 7 days of one item is too little to judge it. A shallow target is reached almost always and saves almost nothing.
    A steadily rising market never returns to its old lows, and the calibration shows that (synthetic test: 0% reached) instead of promising them.
  - When: for each hourly snapshot, was the price at or under that day's target, by US Eastern hour, counting only items whose target is at least 3% under their median (a flat item cannot hit all day). Shown as a multiple of the average hit rate
    (1.0 = no pattern). The best 3-hour window is learned on the FIRST half of the days and graded on the SECOND half; "replication" is the correlation of the 24 hourly multiples between the halves. In pure noise the later-half multiple is about 1.0 and the
    replication about 0 (seeds 1-3: 0.97 / 1.05 / 1.02 and -0.28 / -0.14 / +0.09); a planted cheap 3-hour window shows about 2.9 and +0.9. The weekday split appears once there are 42 days.
  - The shopping list (`buy_targets.csv`, one row per item with at least 75% of the last 7 days of hours): item_id, name and group (from engine/item_groups), price tier, 7-day median, last price, and for good / great / steal: the target in gold and copper, its depth under the
    median, the calibrated chance of reaching it within 1 / 3 / 7 days (for that price tier and depth), and the units usually near the floor when the price was that low; `score_g` = units at the great target x (7-day median - great target), the gold saved against paying
    the median for those units, and the list is sorted by it. The list says what is worth looking for; the in-game scan says whether it is there.
  - Cost: about 11 seconds and 1.4 GB for 3,000 items x 45 days. The workflow now uploads both files; neither contains any account or character information.
* v0.7.40: the buy-below prices run by themselves and show up in the front end (asked Nov 16, 2:04 PM ET: "build that output into the frontend on Streamlit... a fully automated tool... a handsoff approach to finding and viewing these potential deals").
  - Daily chain, third step "Buy targets" (after the forecast ledger, same `HF_TOKEN`, same stop-on-failure rule): `python tools/buy_windows.py --only targets --days 60 --upload`. `--only targets` skips the clock test, the weekday test and the dip test (those stay in the
    manual Buy windows workflow) and does only the buy-below prices; `--days 60` caps the history so the step stays inside a runner's memory (3,000 items x 45 days measured 1.4 GB, 11 s). `--upload` writes four small tables to engine/ in the PRIVATE dataset in one commit
    (`tools/buy_windows.py upload_tables` -> `tools/lake.py _upload_folder_to_engine`). If no item has enough history, nothing is uploaded and the tables from the last good day stay in place.
  - The four tables (`engine/targets.py export_tables`; every column is a plain number, text or timestamp so parquet can hold it):
    - `buy_targets`: the shopping list exactly as in `buy_targets.csv` (columns above).
    - `buy_calibration`: pool, tier, depth, H (1/3/7 days), n (item-days graded), reached, wait_med (hours to the first hit), units_med, saving_med, depth_med.
    - `buy_when`: pool, tier, days, window_start (US Eastern hour), lift_later (best window graded on the later half of the days), lift_all, replication, and `lift_00`..`lift_23` (hit-rate multiple by hour, 1.0 = no pattern).
    - `buy_meta`: one row: built_at (UTC), first_day, last_day, last_hour (newest hourly snapshot used, UTC), days, items, listed, lookback_days, window_hours.
  - Front end: new "Buy targets" tab (`frontend/app.py`, helpers in `frontend/lib.py`: `buy_names`, `buy_view`, `buy_copy_text`, `buy_calibration_view`, `buy_when_row`, `buy_when_lifts`, `buy_when_verdict`, `buy_meta_caption`). Pick a tier (good / great / steal), filter by price level, group,
    name, minimum chance within 3 days (default 50%), minimum depth under the median (default 3%) and minimum units near the floor; the table is sorted by "Worth (g)" = units near the floor x (7-day median - target); a clicked row opens the item's charts when the item is in the Market table.
    A copy box lists "Item: buy below 12g 34s 56c" for the in-game notes, with a CSV download. Two folded sections show the calibration (how often each depth was reached on days the tool had not seen) and the hour-of-day chart with a plain verdict: "a repeating rhythm"
    needs a later-half multiple of at least 1.3 and replication of at least 0.5, "a weak hint" 1.15 and 0.3, otherwise "no reliable best hour". The top caption says which data the prices came from and when they were built, and turns into a warning after 36 hours (a missed daily run).
  - What the tab does NOT claim: it never says a price is available now (the item tables the Market tab reads are refreshed by a separate, still manual, derive job, and the shopping list only knows hourly prices up to the last completed day); it says nothing about what the items will be used for;
    the targets lag a real regime change (a patch, a new season) by about a week.
  - Privacy: the tables are written only to the private dataset; the workflow log prints the report (item ids, names from engine/item_groups, prices) and no account or character names. Anyone who can sign in to GitHub can download the Buy windows artifact of a public repo, which carries the same item data.
* v0.7.41: the "Tavern Mug" fix (Nov 16, 3:38 PM ET). The first real Buy targets screen listed an item with a 7-day median of 11,695g and a Steal target of 48.39g (99.6% under) at the top, with a 53.7% "chance in 3 days" and a Worth of 687k that dominated the 5.6M-gold headline.
  Two causes, both fixed:
  - The deepest band was one open-ended "20%+" bucket, so a target 99% under the median borrowed the hit rate of targets 21% under. The deep end is now split: depth bands are under 3%, 3-10%, 10-20%, 20-35%, 35-50%, 50%+ (`DEPTH_EDGES` / `DEPTH_NAMES`), and each band is calibrated on its own. A synthetic test
    (a price that drops to 2% of itself for 8 hours, once, then returns) gives a 50%+ target a 3-day hit rate of 8% against 79% for ordinary 3-10% targets. A calibrated chance now also needs at least `min_cal_n` = 30 graded item-days behind its cell; a thinner cell shows no chance instead of a shaky one.
    The calibration table, `buy_calibration` and every chance in `buy_targets` change with the next Daily chain run; the old tables keep their old bands until then (the app skips a band it does not know).
  - A price that far under an item's own week is usually a one-off cheap listing or a price that swings between two levels, and the 7-day median alone cannot tell which. The tab now leaves targets 50% or more under the median out of the list by default (`lib.BUY_EXTREME` = the engine's top band edge), shows
    "N more items would pass these filters but have a target more than 50% under their median", and has a checkbox "Include extreme discounts" to see them. Every target 35% or more under the median carries a note in a new `Note` column ("Very deep: unusual for this item; check in game first" /
    "Extreme: over half under its median. Usually a one-off listing or a price that swings; confirm in game before relying on it"). The note says what to do, not that the price is wrong: some deep prices are real.
  - The headline "Gold you would save" is renamed "Combined worth of the list" and its help text now says it assumes you bought every item's whole usual pile, so it is a size gauge, not a total you could realistically save. The Worth formula (units near the floor x (7-day median - target)) is unchanged.
  - Not changed: the targets themselves (still the 25th / 10th / 3rd percentile of the previous 7 days) and the hour-of-day test, which still counts items whose target is at least 3% under their median, extreme ones included. If extreme items turn out to distort the "best hours", exclude them there next.
* v0.7.42: Forever health check (Nov 25, 12:08 PM ET). The question: what is actually being collected (all realms and regions?), is it complete, how is it stored (same columns as retail? a lift and shift? commodities are not one shared global market), and which houses are worth keeping. `tools/forever_health.py` +
  manual workflow "Forever health check" (`.github/workflows/forever_health.yml`, copy `tools/forever_health.yml`; secret HF_TOKEN with read access to the Forever dataset; inputs compare_hours = 48, days = 0). Read-only; writes one report, `out/forever_health.txt` (artifact `forever-health`, also in the run summary).
  Nothing in it names an account: the dataset name is blanked out of every message (`scrub`, whole name before owner).
  - Read from the code before it was built (the build environment cannot reach Hugging Face, so no Forever data had been seen): the fetcher's defaults collect US only (`dynamic-forever-us`), ruleset 1, every house that has listings, a regular-auction source and a commodity source each. There are no realms and no EU unless the repository variables say so.
    File path is `<source>/year=/month=/day=/hour_HH_MM.parquet` where HH_MM is OUR fetch time (UTC); Blizzard's Last-Modified is inside the file as `snapshot_ts`. All sources of one run share one file time, so the union of file times is the list of runs.
  - Storage versus retail: `fetch_forever.build_frame` is a copy of retail's, so the columns are the same: the raw Blizzard fields (`id`, `item` struct, `quantity`, `time_left`, plus `buyout` and optional `bid` on regular auctions or `unit_price` on commodities) and `item_id`, `variant_key`, `source`, `snapshot_ts`, `scan_timestamp`, `schema_version` = 2.
    `engine/loader.normalize_frame` takes either price column; `engine/schema.snapshots_from_blizzard_v2` prices commodities by `unit_price`, regular auctions by `buyout // quantity`, and DROPS bid-only auctions (counted as `dropped_unpriced`).
  - THE CATCH for the lift and shift: that function marks a snapshot `kind="commodity"` only when `str(source) == "commodities"`. Forever's commodity sources are named `forever_us_r1_h<house>_commodities`, so they would be read as `kind="auction"`, which changes how sales are inferred (the classifier treats commodity stacks and auctions differently).
    The adapter must set the kind from the `_commodities` suffix. `tests/test_forever_health.py` pins today's behaviour as a tripwire (`test_a_commodity_file_reads_but_the_engine_calls_it_an_auction`): change it when the adapter fixes the rule.
  - MARKETS: a Forever commodity file belongs to one auction house, i.e. one faction's auction house inside one ruleset set, not a region-wide pool as in retail. Every engine table is keyed by item only, so a Forever run needs a market key (or one set of tables per house, which is the simpler first step).
    The report compares the houses: shared auction ids (1.00 = a copy), and for items with at least 20 units in both houses the price ratio and the correlation of the hourly floors, so "one market or separate" is read from data.
  - What the report holds: (1) the sources, houses and the stored ruleset check; (2) run times, gaps of more than 90 minutes, complete US Eastern days, freshness per source; (3) MB and files per day and the days left to the free dataset's 100 GB and the 100,000-file guideline, overall and for the PvP set (houses 110, 113, 116);
    (4) the newest file of every source: columns against the retail layout, null rates, bid-only share, and the engine's own reader's verdict including the kind; (5) shared ids and price comparison; (6) Last-Modified against fetch time and snapshots stored twice. A short read-out of OK / WATCH / PROBLEM lines is at the top.
    Download cap: the newest file of each source plus `compare_hours` of commodity files, never more than 800 MB (`--max-mb`); the window is shortened to fit.
  - Not changed: the fetcher, its settings, the engine and the front end. Which houses to keep, whether to add the EU, and compaction wait for the report.
* v0.7.43: Forever adapter (Nov 25). `engine/forever.py` reads the stored Forever files into house-keyed Snapshots through the retail loader's own hooks; `engine/loader.py`, `engine/schema.py`, `fetch_forever.py` and the retail path are NOT changed.
  `tools/forever_adapter.py` + manual workflow "Forever adapter check" (`.github/workflows/forever_adapter.yml`, copy `tools/forever_adapter.yml`; secret HF_TOKEN with read access; inputs houses = 110,113,116, days = 2, tables = no) report what it found. Read-only: nothing is written to any dataset.
  - Kind from the name: a source ending `_commodities` becomes `kind="commodity"`, anything else `"auction"` (set after loading; the retail reader still calls every Forever source an auction, and `tests/test_forever_adapter.py` pins that as a tripwire, as `tests/test_forever_health.py` does).
  - Repeated auction ids: the reader handed to the loader drops a repeated id within one snapshot (the first copy stays) and counts the rows dropped and the ids whose copies disagreed (item, price, quantity or time left). Without this one repeated id rejects the whole snapshot
    (`SchemaError: duplicate auction_id within one snapshot`), which the health check saw once in house 114's regular auctions. Files served from the loader's cache are not read again, so they are not recounted; the report says how many came from the cache.
  - Markets never mix: every snapshot carries `meta["house"]` and `meta["market"]` ("h110"); a snapshot whose source name disagrees with the house or kind asked for stops the load. Houses are loaded one at a time. `hourly_for_house` / `hourly_by_house` give the same hourly table as the retail history
    (`engine/daily.py` `hourly_long`, edges trimmed the same way, classifier on by default so the wipe and long-gap flags are real) with a `house` column in front; the same test compares them with the retail functions row for row.
  - `RetryStore` retries transient Hugging Face trouble (connection errors, 429, 5xx) with growing pauses and treats a missing folder as empty. Because a wrong dataset name or a token without access also answers 404, the check tool first looks for the sources file and says so plainly if the dataset looks empty or unreachable.
  - The check asks first: it counts files and megabytes before downloading and stops (exit code 2) above 1,500 files or 800 MB. Houses 112, 115 and 118 appear in the sources file but have never returned data; they show as "no files".
  - Not built yet: storing the house-keyed tables in the Forever dataset (a daily step), the Retail / Forever switch in the app, compaction of the Forever files, and the health-check fixes (house count, value-filtered price comparison, id-overlap summary).

* v0.7.44: Forever probe (Nov 25). One manual, read-only workflow "Forever probe" (`.github/workflows/forever_probe.yml`, copy `tools/forever_probe.yml`; script `tools/forever_probe.py`; secrets HF_TOKEN, BLIZZARD_CLIENT_ID, BLIZZARD_CLIENT_SECRET; inputs sections = all, hours = 40, all_rulesets = no) answers three questions in one report, `out/forever_probe.txt`.
  Nothing is written to any dataset; the fetcher, the retail path, `engine/loader.py` and `engine/schema.py` are not changed. New modules: `engine/foreveritems.py`, `engine/housemap.py`; new data file `tools/fwc_fingerprint.json`.
  - 1 structure: the region, ruleset and auction-house answers of `dynamic-forever-us`, the status of the realm / connected-realm / search routes, and, for every house, the `ruleset` field of its own record read through rulesets 1 and 2 (all four with all_rulesets = yes) plus a fingerprint of its auction ids.
    If the field follows the URL it says nothing about the house; if it is the same whichever URL is used, it IS the house's own ruleset. (The first real run, on Nov 25, took only a few minutes: the biggest house holds about 149,000 regular auctions and most houses far fewer.)
  - 2 items: every item id in the newest snapshot of every house is looked up in this order: `static-forever-us`, `static-classic1x-us`, `static-classic-us`, `static-us`; the first source that names an id is recorded as that row's source. The report counts ids per source, the ids nobody names ranked by gold in play, and whether each source serves professions and recipes (reagent lists).
    Gold in play prices commodities by `unit_price` and regular auctions by `buyout / quantity`. Nothing is stored yet: the `forever_items` table is the next step.
  - 3 fingerprint: eight pages of foreverwowcraft.com (US PvE / PvP / RP / RP PvP x Alliance / Horde) show about 15 items each with a quantity and the average price of buying it. The same purchase is priced from each house's commodity book (walk up the cheapest listings, average) at every snapshot of the last `hours` hours;
    a page's score for a house is the median |ln(our price / page price)| over its items, the best snapshot taken. A match is called clear when the best score is at most 0.35, the runner-up is at least 1.5 times as far and at least 0.05 further in absolute terms. The method check comes first: the US PvP Alliance page must line up with house 110 (the one confirmed house).
    The fixture prices were read off the site through a page summary, so they are approximate (see the `note` in `tools/fwc_fingerprint.json`), and the site does not say when its page was scanned, hence the search over snapshots. Neutral houses are not on the site: their columns are controls, not answers.
  - Limits: a page is a capture from Nov 25; it will not match books from weeks later, so run the probe soon. The pairing of Horde and neutral houses stays unverified until a listing test or this fingerprint says so.
* v0.7.45: Forever recipe, reagent and item tables, and the house map (Nov 25). WoW Forever only: retail data and retail item tables are not read. Manual workflow "Forever tables" (`.github/workflows/forever_tables.yml`, copy `tools/forever_tables.yml`; script `tools/forever_tables.py`; engine `engine/forevertables.py`;
  secrets BLIZZARD_CLIENT_ID, BLIZZARD_CLIENT_SECRET, HF_TOKEN with write access; inputs parts = all, save = no, retry_days = 3). With save = no it only reports; with save = yes it writes the tables that are new or changed to the Forever dataset in ONE commit. A table whose content did not change is not written again (the gzip has no timestamp, so equal tables are equal bytes).
  Stored in the dataset (gzip CSV, small): `tables/forever_recipes.csv.gz`, `tables/forever_reagents.csv.gz`, `tables/forever_items.csv.gz`, `tables/forever_house_map.json`. Read them with `engine.forevertables.from_csv_gz(bytes, "recipes" | "reagents" | "items")`; integer columns are nullable ints (a blank stays blank).
  - Recipes: Forever's own static data (`static-forever-us`): profession index -> profession -> skill tiers -> tier recipes -> each recipe. Classic Era does not serve professions (Nov 25 probe), so there is no fallback. `forever_recipes`: recipe_id, recipe, profession_id, profession, skill_tier_id, skill_tier, category, crafted_item_id, crafted_item, crafted_qty_min, crafted_qty_max, n_reagents
    (enchants and similar have no crafted item; a recipe with no crafted quantity is NOT assumed to make one, a crafting tool must decide). `forever_reagents`: recipe_id, reagent_item_id, reagent, quantity. A recipe id listed under two tiers is kept once (first listing). The recipe table is rebuilt in full each run; it is not saved when more than 1% of lookups failed or when it holds under 80% of the stored recipes; a recipe that failed this time keeps its stored rows.
  - Items: every id on the auction houses (newest snapshot of every house) plus every id a recipe uses or makes. Names come from Forever's own data, then Classic Era (`static-classic1x-us`); retail and Classic named nothing in the Nov 25 probe and are not asked. Columns: item_id, name, item_class_id, item_class, item_subclass_id, item_subclass, quality, item_level, required_level, inventory_type, is_stackable, max_count, sell_price_copper, purchase_price_copper, source (forever | classic_era | none), checked_at.
    Append-only: a named id is never asked again; an id nobody names (source `none`) is asked again after retry_days; an id whose lookups got no real answer (network trouble, 429, 5xx) is not recorded, so the next run tries it. Forever's data names about 58% of the ids on the houses and Classic Era most of the rest; 96.4% were named on Nov 25, the unnamed 0.1% of the gold in play.
    A name from Classic Era is Classic Era's item for that id; `source` says so, in case an item differs in Forever.
  - House map (`forever_house_map.json`): written from evidence, not fetched. Alliance 110 / 111 / 119 / 123 and Horde 113 / 114 / 120 / 124 for PvP / PvE / RP / RP PvP, from the Nov 25 price match against foreveritems' pages (110 also by the Nov 13 listing test); 111 is `likely` (the match is unclear on its own, clear by elimination).
    Neutral houses 116 / 117 / 121 / 125 are `assumed` (slot order and size only; not on the site; not verified). 112, 115 and 118 are `empty`; 122 is not listed by the API. Ruleset ids 1 (PvP) and 2 (Normal) were read from the API; 3 (RP) and 15 (RP PvP) come from a community post. `as_of` is the date of the evidence, not of the run.
  - Blizzard's allowance is 36,000 calls an hour per client. The first full run asks about 17,000 (recipes plus about 14,000 item ids over two sources); later runs ask about the recipes (a few thousand) and only new item ids. Do not run it in the same hour as another large Blizzard run.
  - Not built yet (v0.7.46 adds the daily step; see below): the house-keyed daily tables, the Retail / Forever switch in the app, crafting-cost and profit tables (these tables are their inputs).
* v0.7.46: daily refresh of the Forever tables (Nov 25). The Nov 25 first run read 13 professions, 2,495 recipes (every one lists reagents with quantities; 2,312 name the item they make, the other 183 are nearly all enchants) and named 95.9% of the 8,680 item ids (Forever 5,138, Classic Era 3,185; the 357 unnamed hold 0.1% of the gold in play, 79 of them are in recipes).
  - Blizzard's static namespace is versioned: answers link to `static-1.60.1_70399-forever-us`. The tool reads that version (one call, from a recipe it holds) and stores it in `tables/forever_tables_meta.json` (`schema`, `static_version`, `forever_recheck`). A changed version, or `full`, reads every recipe and every item id again (a Forever patch can change either); the report says so.
  - Normal daily run (same version): the recipe LISTS (index, professions, tiers: about 27 calls) and only recipes not yet stored; only item ids not yet stored (and unnamed ones after retry_days = 3); a recipe no longer listed drops out. A day with no news costs about 30 calls. Once a week (`--recheck-days`, default 7) the rows Classic Era named are asked of Forever ONLY, and any Forever now names switch to source `forever`
    (Forever's own data is the game; Classic Era is a stand-in while Forever's data is incomplete). Rows Forever still does not name are left untouched.
  - Meta missing or `schema` below 2 (what v0.7.45 stored): recipes are read in full once and the Forever re-check runs, then the meta is written. A recipe save that is blocked (too many failed lookups, far fewer recipes than stored) does not move `schema` or `static_version`.
  - The recipe table gains `rank` (Blizzard's `rank`, 210 of the 2,495 recipes carry one). The placeholder "Test Profession [DNT]" is left out. A recipe with no crafted quantity is still not assumed to make one (all 2,495 carried `crafted_quantity` on Nov 25).
  - Schedule: `.github/workflows/forever_tables.yml` has a daily trigger (09:47 UTC) that is OFF until the repository variable FOREVER_TABLES_DAILY is set to yes; a scheduled run saves, a manual run saves only with save = yes. Manual runs never depend on the variable. The report ends with "Blizzard calls this run: N".
  - Not built yet: the house-keyed daily tables, the Retail / Forever switch in the app, crafting-cost and profit tables.

* v0.7.47: Forever DAILY tables, house-keyed (Nov 25). WoW Forever only: retail tables and retail code paths are not read or changed (one optional argument was added to `engine.daily.daily_table`, default off). Workflow "Forever daily tables" (`.github/workflows/forever_daily.yml`, copy `tools/forever_daily.yml`; script `tools/forever_daily.py`; engine `engine/foreverdaily.py`;
  tests `tests/test_forever_daily.py`, 51). Reads only the Forever dataset (HF_TOKEN; no Blizzard calls). Inputs days = 4, end_date = blank (today, UTC), houses = all, save = no, sales = yes, rebuild = no. With save = no it only reports.
  - One row per HOUSE, ITEM and US EASTERN DAY (`kind` = commodity; regular auctions are a later step and will use the same table with kind = auction). Columns, in order: house, kind, item_id, day, hours, flagged_hours, price_day, price_min, price_p15, price_p30, buy20, buy200, units_day, listings_day, gold_day, sold_cert_day, sold_low_day, sold_day, sold_high_day, turnover_day, active_share, engine_version. Prices are gold per unit.
    hours = usable hours (no price spike, no listing blip, not a wipe or long gap, and a sales estimate exists; with --no-sales every hour with a price counts); a day under 18 is partial. price_day = median of the usable hours' lowest price; price_min = the lowest of them; price_p15 / p30 = the retail depth prices (price at which the cheapest 15% / 30% of the units are reached);
    buy20 / buy200 = median over usable hours of the AVERAGE price per unit to buy 20 / 200 units by walking up the listings from the cheapest (blank when fewer units were for sale); units_day, listings_day, gold_day (price x quantity over all listings) = medians over usable hours. Rounded to 4 decimals (prices), 1 (units, listings), 2 (gold, sales).
    The retail columns keep their retail meaning, so a house's slice can be read by retail tools unchanged (engine.daily.daily_table builds both; the hourly input is trimmed the same way).
  - SALES / VELOCITY COLUMNS (added before the first save, after the player pointed out that Forever sales happen within minutes and an hourly record cannot see them). From the sales classifier (`engine/classifier.py`), per hourly interval, averaged over the usable hours and scaled to 24 hours (the same way as the retail `sold_day`): sold_cert_day = units that CERTAINLY sold (a listing still standing with fewer units: only a purchase does that);
    sold_low_day = conservative (certain + disappearances that could not have been expiries, less an allowance for cancel-and-relist); sold_day = the point estimate (cancel share 10%, uncalibrated); sold_high_day = every disappearance consistent with a purchase. Per interval cert <= low <= est <= high. turnover_day = sold_low_day / units_day (share of the standing stock seen selling per day);
    active_share = share of usable hours with sold_low above 0 (how often the market visibly moves; independent of stack sizes). ALL OF THEM ARE LOWER BOUNDS ON TRUE VOLUME. Blizzard refreshes every house once an hour (about :22; Nov 13 check) and nothing faster is published, so a listing posted and sold inside one hour is in no snapshot, for us or for anyone using the API.
    If most Forever sales happen within minutes of posting (the player's report; NOT yet measured), most of the volume is invisible; what is visible is a sample: a listing posted shortly before a snapshot and bought shortly after it, and everything that stands for a while. If every fast sale happened D minutes after posting and posting times were spread evenly, a snapshot would catch about D/60 of them (D = 3 would be 1 in 20); real posting times are not even, so this is an idea to test, not a correction.
    So the columns are for COMPARING items and days and for spotting a market speeding up or slowing down, not for the true number. Scaling them needs ground truth: the player's own sales and posting times (Journalator or the app ledger) compared with what the snapshots showed (a capture ratio, per kind of item). Not built.
    The classifier is the retail one. Its expiry logic uses the Classic time-left buckets (SHORT under 30 minutes, MEDIUM 30 minutes to 2 hours, LONG 2 to 12 hours, VERY_LONG over 12 hours), which fit the Nov 13 listing test; its cancel share (10%) and blind-spot allowance are not calibrated on Forever (checklist item 6). `--no-sales` / sales = no skips it: the sales columns are blank and `hours` can be higher; use `rebuild` when switching, because the merge rule below would otherwise keep the stored row.
    Cost: about 0.07 s per hourly step on a synthetic 48,000-listing house (25 snapshots in 1.8 s), so about 7 s per house for 4 days and about a minute for 12 houses. A synthetic book, not real data: the first real run reports the true time.
  - Stored in the Forever dataset as ONE FILE PER DAY, all houses in it: `daily/d_YYYY-MM-DD.csv.gz` (gzip CSV, no timestamp in the gzip header, so an unchanged day is byte-identical and is not committed again). One commit per run holds only new or changed days. Not measured yet on real data: the first save reports the file sizes (guess: 1 to 3 MB a day for about 12 houses, under 1 GB a year).
    Merge rule: same house, kind, item and day: the row with MORE usable hours wins and a tie goes to the new row; rebuild = yes lets the new row win outright; rows only one side has are kept (a run for one house leaves the others alone). Read a day with `engine.foreverdaily.from_csv_gz(bytes)`.
  - Houses: every house in the fetcher's sources file except the empty ones (112, 115, 118); houses = 110,116 limits it. Each house is loaded and computed on its own and never pooled (a snapshot that says it belongs to another house stops the build). A house that fails is reported and the others are still stored (the run then ends red); a corrupt hourly file is skipped, listed in the report, and also ends the run red.
  - Edges: the first and last 12 hours of the files read are left out of every row (the spike and blip flags look 12 hours either side of an hour). A run therefore completes the days before the newest ones and the next run finishes the rest; 4 days of files also repairs up to two missed runs. For a backfill run it with an earlier end_date, in chunks of about 10 days (days is limited to 60), and step the end date back by days minus 2 (for example days 10, end dates Nov 25, Nov 17, Nov 9): neighbouring windows must overlap by at least 2 UTC days or the seam keeps Eastern days with fewer than 18 usable hours (tested on a 14-day pretend dataset: windows that only touch left two partial days).
  - No derived HOURLY table is stored: the raw hourly files already hold it, and it would add 10+ MB a day. It will be built together with the buy-below prices, which are its consumer. Compaction of the raw files is still not built. CORRECTION (Nov 26): an earlier version of this note said these daily files make compaction safe. They do not: sales velocity can only be recomputed later from per-listing data (unique auction ids), and the daily columns are computed by today's classifier, so they are a REBUILDABLE VIEW, never a replacement for the listings. RETENTION RULE: nothing raw is deleted until a lossless replacement that keeps every unique auction id has been proven by a round trip (rebuild every hourly book from the packed form and compare exactly, then run the classifier on both and get identical sales figures), and the raw files stay for a margin of days after that. The 'about March' date came from an earlier health report and has not been re-measured.
  - The report: 1 reading (files, snapshots, first and last time US Eastern, gaps over 90 minutes, repeated ids dropped, skipped files, rows built, days with fewer than 20 snapshots), 2 days built, 3 storing, 4 a look at the data (the 8 items with the most gold in play in the first PvP house, with names when the items table exists), 5 crafting coverage.
    Crafting coverage counts, per house, the recipes that name a product and list reagents and how many have every reagent priced, the product priced, and both. A reagent only a vendor sells has no auction price, so "all reagents priced" is a floor; a product that is gear trades as a regular auction, so the gap between "all reagents priced" and "both" is the size of the regular-auction work still to do.
  - Schedule: `.github/workflows/forever_daily.yml` has a daily trigger (18:47 UTC = 1:47 PM EST / 2:47 PM EDT, so the previous US Eastern day is complete) that is OFF until the repository variable FOREVER_DAILY_BUILD is set to yes; a scheduled run saves, a manual run saves only with save = yes. Manual runs never depend on the variable.
  - Checked: tests on a pretend dataset (51), the whole suite, every price and depth value of an unflagged item-day recomputed by plain loops over the raw listings (64 values, 0 differences), and the certain sales per day recomputed the same way (8 item-days, 0 differences). A hand-made market bought down by exactly 10 units an hour gives exactly 240 certain sales a day and an active share of 1. NOT checked on real data until the first run: speed (one house at a time; unknown for about 12 houses over 4 days), file sizes, and whether the flags (calibrated on retail) behave on Forever.
  - House map: house 116 is now `confirmed` (the Nov 25 Thick Leather listing on the neutral house of the PvP ruleset was found in house 116 and nowhere else, as a commodity listing). 117, 121 and 125 stay `assumed`. The stored `tables/forever_house_map.json` changes, so the next Forever tables run stores it again.
  - Not built yet: the capture check (scale the sales lower bounds with the player's own sales and posting times), a floor-clearing indicator (the share of the cheapest listings gone by the next snapshot), the Retail / Forever switch in the app, buy-below prices on Forever, the derived hourly table, regular-auction (gear) daily rows, crafting-cost and profit tables, compaction.
* v0.7.48: a separate WoW Forever page, then the app switched to it ONLY (Nov 27). A MISTAKE, undone in v0.7.49: the player asked for the app's DATA to change from retail to
  Forever with every tab kept ("We were testing a front end on retail to build out the front end we would eventually use in Forever... I wanted the data changed from Retail to Forever,
  but all of the functionality to stay the same"). v0.7.48 instead replaced app.py with a new, smaller Forever page and removed the Market, Buy targets, Flips, Forecasts,
  Experiment and Confidence tabs. Nothing was lost (git history, and the v0.7.41 app.py is restored byte for byte in v0.7.49). What v0.7.48 left that is still good: the buy200 fix,
  the corrected backfill text, and forever_page.py / forever_lib.py as an unused module whose readers and house helpers the port reuses.
  - Forever view (`forever_page.py`, helpers without Streamlit in `forever_lib.py`; all three files sit next to `lib.py` in the main folder). Reads ONLY the Forever dataset: the newest 60
    `daily/d_YYYY-MM-DD.csv.gz` files (listed with `HfApi.list_repo_tree(path_in_repo="daily")`, so the raw hourly folders are never listed), `tables/forever_items.csv.gz` (names, classes) and
    `tables/forever_house_map.json`. Secrets: HF_TOKEN must be able to READ the Forever dataset; optional FOREVER_HF_REPO. A failure shows one message with the dataset's name blanked out.
    Cached for 15 minutes. For a local run FOREVER_LOCAL_DIR points at a folder with the same layout.
  - Screens: house picker (labels "110 · PvP · Alliance", "(unverified)" for houses the map only assumes) and day picker (US Eastern days; default = the newest day where at least half the
    rows are complete, because the newest stored day is still filling in). Market tab: headline numbers (items, gold in play, gold seen traded per day, share of items seen selling, complete
    rows only), item search, class filter, minimum gold in play, "complete days only" (default on); the table is ranked by gold seen traded per day (sold_low_day x price_day) and shows price,
    lowest, cheapest 30%, buy 20 / 200 average, units, gold in play, seen and certain sales per day, turnover, hours selling, hours. Gold shows 4 decimals (Forever prices are small).
    A clicked row opens the item: price by day (typical lowest, lowest seen, cheapest 30%; open markers = partial days), sales bars (seen and certain) with units listed, the same item in every
    house on that day, and every stored day as a table. Compare houses tab: the Alliance, Horde and Neutral houses of the chosen house's ruleset side by side on the day (an item counts in a house
    only with a complete row and at least 20 units, adjustable), cheapest and dearest house and the gap in gold and percent, biggest gap first. NO fees are included (the neutral house's cut and
    deposit on Forever are not checked); the page says so. This is the first piece of the cross-market sniper below, on daily prices, not live listings. About tab: what every column means,
    the lower-bound warning, the houses.
  - Freshness: a caption with the stored range; a warning when the newest stored day is more than 2 days old (the daily job stopped; it names FOREVER_DAILY_BUILD).
  - buy200 fix (`engine/foreverdaily.py`): the first real report showed Cured Rugged Hide (stock hovering around 200 units) with buy200 25.45 under buy20 25.60. Cause: buy200 was a median over
    only the hours with 200 units, which were the deeper and cheaper hours. Now buy200 = buy20 x the median, over the hours that had 200 units, of that hour's buy200 / buy20 (the extra cost of
    going deeper), so it can never be under buy20; and it is blank unless 200 units were for sale in at least half of the usable hours. Columns and file layout are unchanged. Days stored before
    this keep the old buy200 until a run re-builds them (a tie in usable hours goes to the new row, so re-running the same windows with rebuild = no refreshes them). Tests: a hand-made market
    that reproduces the inversion under the old rule (deep hours 100.1g for 200 units, buy20 101g) and a depth seen in a third of the hours (blank).
  - Backfill instructions corrected (also in the tool and workflow text): neighbouring windows must overlap by at least 2 days (end date steps back by days minus 2); two tests show a seam of
    partial days when windows only touch and none when they overlap by 2. The Forever lake starts Nov 12, 11:22 PM ET (first stored file), so Nov 13 can never be a complete day.
  - Checked: tests for the helpers on hand-made tables and the whole page against stand-ins for Streamlit and Plotly on a pretend dataset whose day files are built by the real daily code
    (houses 110, 113 x2 prices, 116 x1.5): it renders, the tables hold numbers, a click opens the item, the compare tab puts every item cheapest in 110 and dearest in 113, no retail table
    is read, a house in the address is used, missing names and missing days are explained. NOT checked: how it looks in a real browser and the
    first load against the real dataset (Streamlit is not installed where the tests run, and the dataset cannot be reached from there).
  - Not built yet: buy-below prices on Forever, regular-auction (gear) rows, crafting margins, the capture check, live-listing sniping.
* v0.7.49: the app restored (Nov 27, 11:08 AM ET). `app.py` and `tests/test_app_smoke.py` are the v0.7.41 files exactly (all six tabs, retail data, as before v0.7.48). forever_page.py and
  forever_lib.py stay in the repo, NOT used by app.py; their tests run the page on its own (tests/test_forever_frontend.py). Lesson recorded: a change to what the app shows keeps every tab
  unless the player says to remove one.
  - Agreed direction (not built): PORT the app to Forever data with every tab kept. Each retail tab reads engine/*.parquet tables written by engine.derive (items, item_hourly, profile,
    flips, calibration), the Daily chain (item_daily, hourly history, forecast_ledger, buy_targets, buy_calibration, buy_when, buy_meta) and the experiment. All of them take snapshots;
    engine.forever.load_house gives one house's snapshots in that form. So: run the same jobs per Forever house into the Forever dataset (engine/h<house>/<table>.parquet), then point
    the app at them with a house picker. Tab code stays; retail-only pieces (realm names, prices shown with 2 decimals) are adjusted.
* v0.7.50: THE APP ON WOW FOREVER DATA, every tab kept (Nov 27; player's spec 11:21-11:28 AM ET). Phase 1 of the port.
  - Forever derive job (`tools/forever_derive.py`, workflow "Forever derive"): for each house with data (empty houses left out), loads the last 96 hours of that house's commodity
    snapshots (never pooled), runs the SAME engine.derive the retail app was built on, and adds `book_now` (the latest order book by price level, every listed item). Stored in the
    Forever dataset: `engine/h<house>/{items, item_hourly, profile, flips, shelves, calibration, calibration_history, book_now}.parquet` and `engine/houses.json` (houses built, time of
    their last snapshot, labels ruleset / faction / confidence taken from the CODE's house map, so 116 shows confirmed even while the stored tables/forever_house_map.json is old).
    One commit; report only unless save = yes; never deletes. calibration_history keeps 60 days.
    Forever settings (NOT calibrated, printed in the report): tracked if it could have sold 2+ a day (retail: 20), "slow" under 50 a day (retail: 500), rates over 72 h, charts 96 h.
    Flip shelves use each house's own ASSUMED cut (Alliance / Horde 5%, neutral 15%; `AH_CUTS`). Schedule every 6 hours at :40, OFF until FOREVER_DERIVE_BUILD = yes (Actions minutes).
  - App (`app.py`): the same tabs, data from the chosen house's folder. Picker: Ruleset (PvP, PvE, RP, RP-PvP; only rulesets with data) then Auction house ("110 · Alliance",
    "113 · Horde", "116 · Blackwater (neutral)", "(unverified)" for houses the map only assumes); kept in the address (?ruleset=pvp&house=110); default PvP / 110. Gold shows 4 decimals.
    Tabs: Market, Buy targets, Flips, House flips (new), Forecasts, Confidence. The Experiment tab is REMOVED (player: "Experiment is unnecessary"). Buy targets and Forecasts are kept
    and say they are not built for Forever yet (Phase 2: per-house hourly history + buy-window job; Phase 3: forecasts with ranges from our own Forever history). The retail dataset is not read.
  - House flips (`houseflip.py`; player's spec): choose ruleset, then your Alliance or Horde house; the neutral house of that ruleset is the other side. Direction "buy on Blackwater, resell on
    <faction>" (default) or the reverse. Resell price = the lower of the resell house's lowest price now and its typical (p50, 72 h) price; after the cut = x (1 - that house's cut);
    pay at most = after-cut / (1 + margin); units = every unit on the buy house's latest book at or under that, cheapest first, capped at the resell house's best-estimate sales per day x
    the chosen days (default 2); profit = after-cut x units - cost. Defaults: 15% margin; reverse 30%, or 15% for items seen selling in 75%+ of the neutral house's hours. All adjustable.
    The ASSUMED cuts (5% faction, 15% neutral; deposits not subtracted, refunded on sale on Classic-era rules) are subtracted in the backend and listed in a footnote under the page,
    not as table columns (player: "That doesn't have to be represented in the table. Maybe make a footnote at the bottom of the page"). A test keeps the app's and the derive job's cuts equal.
  - Checked: derive job tests on a pretend dataset (houses 110, 113 x2, 116 x1.5; never pooled, book_now = latest snapshot, 116 confirmed in houses.json, history grows, a failing house
    does not stop the others, neutral shelves at 15%); House flips and picker unit tests on hand-made numbers; app tests (address picks the folder and ruleset, defaults, House flips
    numbers worked by hand, footnote, neutral house message, no Experiment tab); END TO END: the derive job's real output read by the app with no error, and on the Horde house House flips
    finds neutral items at 15%+ margin. NOT checked: real data (speed of a 12-house run, how many items pass the Forever cut-offs, the cuts themselves in game).
* v0.7.51: measuring before compacting (Nov 27, agreed 1:36 PM ET: "yes let's launch that"). REPORT ONLY; nothing is stored or deleted.
  - First real derive run (Nov 27, report only): 12 houses, 23 minutes, 97 files / 18 MB. The app's schedule is ONCE A DAY, started by a separate Cloudflare Worker
    (cron 40 12 * * * = 7:40 AM ET in winter; dispatch with inputs save = yes); FOREVER_DERIVE_BUILD stays unset so the workflow's own schedule never fires.
  - FIRST SAVE FAILED (Nov 27, 32 min): "Uploading files as a binary IO buffer is not supported by Xet Storage. Falling back to HTTP upload", then five tries of the 97-file
    commit (96, 78, 72, 62, 56 files left) and "Error while uploading 'engine/h117/calibration_history.parquet' to the Hub". Fixes: (1) `forever_tables.hf_commit` (shared by the
    tables, daily and derive jobs) writes the files to a temporary folder and uploads from paths, so Xet storage is used; (2) derive stores each house in its own commit as soon as it
    is built, then engine/houses.json, which lists the houses stored now plus those stored earlier (one failed upload no longer drops a house from the app or loses the run);
    (3) errors show their cause chain (the Hub's own message hid it). The hourly fetcher's upload is unchanged (small files, working).
  - Derive report now splits each house's time into "load s" (downloading and reading the hourly files) and "calc s" (the derive itself). Compaction can only cut the first.
  - Pack probe (`engine/foreverpack.py`, `tools/forever_pack_probe.py`, workflow "Forever pack probe"): one UTC day of chosen houses' hourly commodity files with EVERY column (the
    loader reads only the columns it needs; the probe reads all), packed three ways: concat (retail compaction), sorted by auction id, listing ledger (one row per run of unchanged
    values in consecutive files; per-file columns once per file; original column types kept). Lossless = (1) every hourly file rebuilt equals the original in every row and column, every
    auction id (row order inside a file is not kept: it carries no information), AND (2) the sales classifier on the rebuilt day gives the same per-item, per-hour sales. (1) is the
    strict test: a test shows one missing listing-hour can leave the day's sales totals unchanged, so (2) alone would not catch it. Prints sizes (parquet zstd) and a year for 12 houses.
  - Agreed order after the probe: the player picks the format from its numbers; copy-only compaction (one packed file per house per completed day, round trip re-checked every run,
    NO hourly file deleted); derive and the daily tables read packed days plus today's hourly files; derive's schedule set from the measured speed (possibly hourly; the player's idea);
    a light hourly latest-listings job for House flips; deleting hourly files only later, by the player's decision, after clean round trips and a safety margin.
  - Pretend data (one day, one house, 25 files): ledger 16% of the stored rows, 4.3x smaller than stored; concat and sorted no smaller there because the pretend files are pickles,
    not parquet. Real sizes come from the probe.
* v0.7.52: Auctionator export (Nov 27, 4:52 PM ET): under the Flips and House flips tables, "Export to Auctionator (shopping list)" gives one line in Auctionator's own format,
  `<list name>^"item"^"item"...` (the player's example `Bronze^"bronze bar"^"tin bar"...` is rebuilt exactly by a test), items in table order, each once, unnamed items left out,
  ^ and " removed from names; the list name carries tab, house(s) and time. lib.py and tests/test_frontend_lib.py restored (deleted after the wrong v0.7.48 note; lib.py holds every tab's logic).
* First real derive save and pack probe (Nov 27): derive saved 12 houses one commit each; load 304 s in all, calc 748 s (compaction can save at most the load part, about 5 of
  17.5 minutes; running derive often needs an incremental derive, not only packed files). Probe on Nov 26, houses 110 / 116 / 121, commodity files: all three forms lossless and sales
  identical; vs stored: concat 1.9 / 2.2 / 3.6x, sorted 1.8 / 2.0 / 4.1x (sorting scatters the per-file columns), ledger 3.0 / 3.1 / 6.2x; a year for 12 houses: stored 39.6 GB and
  105,120 commodity files (over the 100k-file guideline in under a year, about twice that with regular-auction files), concat 20.4 GB, ledger 12.9 GB, 4,380 files. Player chose the LEDGER.
* v0.7.53: COPY-ONLY LEDGER COMPACTION (Nov 27, "move along with building the ledger process"). `tools/forever_compact.py`, workflow "Forever compact".
  - For each house (empty houses left out) and kind (commodity listings AND regular auctions; the probe only measured commodity, the per-pack check covers auctions), each UTC day that is
    complete (next day 2+ hours old) and not packed yet, oldest first: read every hourly file (every column), pack (engine/foreverpack.pack), write the bytes that would be stored,
    READ THOSE BYTES BACK and rebuild every hourly file; kept only if every rebuilt file equals the original exactly. With save: one commit per day; then every stored file is read back
    and must be byte for byte identical (sha256). Limits per run: --days (60) and --minutes (90, no new day started after it).
  - Stored file: packed/<source>/year=YYYY/month=MM/day=DD/ledger.parquet (outside every raw source folder: the retail loader treats a day folder's daily.parquet as compacted data, so
    nothing may be written there). One parquet (zstd): the runs as the table; in its key-value metadata "forever_pack": version, the hourly file names, column order and types, the
    per-file columns and the per-file table (itself parquet, base64). Rebuild = engine/foreverpack.unpack.
  - NOTHING IS DELETED: the job has no delete operation (a test checks the source). Deleting hourly files is a separate decision, not built. Nothing reads packed files yet (step 4: derive
    and the daily tables read packed days plus today's hourly files).
  - Schedule: 06:43 UTC daily, OFF until FOREVER_COMPACT_BUILD = yes (or a Cloudflare Worker with save = yes).
  - Checked (pickle stands in for parquet here; the real parquet write and read-back are checked by the job itself on every pack): report only stores nothing; save makes one commit per day
    outside the raw folders and leaves every hourly file; a stored pack rebuilds its day exactly and lists the hourly file names; the next run skips packed days and picks up the newly complete
    day; a day is not complete until 2 hours after midnight; a pack that does not rebuild exactly is not stored; a stored file that reads back different is reported; limits; options.
* v0.7.54: first real compaction run (Nov 28 00:16 UTC, report only, oldest day Nov 13, 19 hourly files per source): 23 of 24 packs lossless through REAL parquet bytes;
  189.2 MB of hourly files -> 54.0 MB (3.5x; commodity 2.9-5.4x, regular auctions 3.7-6.9x); about 10 minutes per day for all 12 houses and both kinds. The one refusal: house 125,
  regular auctions, "file 4: column buyout: type int64 vs float64": a bid-only auction (no buyout) makes pandas read that hour's buyout column as float64, other hours read int64, and
  the pack restored every hour with the FIRST hour's types. Values were equal; the strict check refused it, as designed. Fix: column types are kept PER HOURLY FILE (PACK_VERSION 2);
  a test reproduces the case and shows the old rule failing. No pack had been stored.
  Second report-only run (Nov 28): all 24 packs lossless; 7.75 minutes for one day. Storing started (one run per batch of days, oldest first).
* v0.7.55: HOURLY LATEST LISTINGS (Nov 27, player chose it first: "start with step 1"). `tools/forever_latest.py`, workflow "Forever latest listings".
  - For each house: only the NEWEST hourly commodity file (today's folder, else yesterday's), read the way the loader reads it. Writes engine/h<house>/book_now.parquet (order book by
    price level) and engine/h<house>/now.parquet (item_id, floor_gold, units_listed, n_listings, now_percentile, now_ts). now_percentile = share of the item's hourly lowest prices in the
    last 72 hours of the daily build's item_hourly (spike hours left out) at or under the current lowest price (the same definition as engine.market.price_bands), blank if no build yet.
    One commit for all houses; nothing deleted.
  - It NEVER rewrites the daily build's tables (a race could otherwise put an old items table back over a new one). The app lays now.parquet over items (floor_gold, units_listed,
    n_listings, now_percentile) when it is newer than the build (forever_lib.apply_now), for the chosen house and for the neutral house House flips resells on; items not listed now keep
    the build's numbers; rates, ranges, confidence and charts stay the build's. A caption gives the time of the hourly numbers.
  - Schedule: every hour at :45, OFF until FOREVER_LATEST_BUILD = yes (or an hourly Cloudflare Worker, workflow forever_latest.yml, inputs save = yes).
  - Checked: newest snapshot's lowest prices and units per item exactly; a newer half-price hour shows nearly every item as cheap now while other houses keep their own time;
    yesterday's file just after midnight; blank rank without a build; only now / book_now files written; overlay newer / older / empty; the app shows the hourly price and the caption.
* v0.7.56: first SAVING compaction run (Nov 28 ~02:00 UTC, days 5, 45 min): Nov 13-17 done, 110 packs STORED, each read back byte for byte identical; 1,187 MB of hourly files ->
  333 MB (3.6x). 10 regular-auction packs REFUSED by the check, nothing wrong stored: (a) "columns differ": in some hours the 'bid' column comes after 'time_left' instead of after
  'item'; (b) "['bid'] not in index": an hour in which no auction had a bid has no 'bid' column at all (houses 121 Nov 14 and 17). The pack used the FIRST hour's column list for every
  hour; worse, had the first hour lacked 'bid', later hours' bids would have been dropped, and only the strict check would have stopped it. Fix: the ledger holds every column of every hour
  (order of first appearance) and meta keeps EACH HOUR'S OWN column list (PACK_VERSION 3); a column an hour did not have is not added back. Packs stored by versions 1 and 2 still unpack
  (tested). Refused source-days are not marked packed, so the next run packs them again with the fix.
* Nov 28: backlog packed (Nov 13-27, 12 houses, both kinds: "Days waiting to be packed: 0"); latest listings first run (12 houses, 11 s of work, ~1 MB a run); the derive
  Worker's first scheduled call was refused (Cloudflare log: "Failed to trigger forever_derive.yml: 401 Unauthorized", the Worker had no GITHUB_PAT secret; the old Worker code logs
  a refusal without raising, so the overview showed 0 errors); fixed by the player. The repository is PUBLIC (Actions minutes are free).
* v0.7.57 (Nov 28, "start the next build"): Forever jobs READ PACKED DAYS, plus small fixes.
  - Profiling (pretend market scaled to a real house): derive time is spread out. Estimate for house 110 (~1,350 items): classifier ~35-40 s, hour-of-day profiles ~17 s (top 400
    items), price walls / shelves / ranges / spike flags ~30 s, rest ~5 s; the real run measured 91 s. The classifier grows with the number of items far more than with listings
    (3.6x the listings: 3.9 s -> 5.3 s). So making derive fast needs more than packed files: v0.7.58 keeps classifier results between runs and refreshes profiles and flips once a day.
  - Packed days (engine/forever.py): load_source(use_packs=True, the default) reads each day of the window that has packed/<source>/.../ledger.parquet: one download, every hour
    rebuilt (foreverpack.unpack) and handed to the loader as that hourly file, with exactly the columns the hourly reader reads (NEEDED_COLUMNS), so duplicate handling, snapshot
    building and checks are unchanged. An hour not in its day's pack (a late file) is read from its hourly file; a pack that cannot be read is skipped and that day read from
    hourly files (listed in SourceLoad.packs.unreadable). Used by Forever derive and the Forever daily tables (both through load_house); the compaction job itself reads only hourly
    files; latest listings reads only the newest hourly file. Reports: derive column "from packs" ("72 of 95"), daily tables a line per house.
  - Checked: snapshots from packs identical to snapshots from hourly files (both houses, both kinds, every book row); derive tables identical either way; a late hour comes from its
    hourly file; an unreadable pack falls back; use_packs=False reads only hourly files.
  - now_percentile: ties count half ((share below + share at or below) / 2) in engine.market.price_bands and tools/forever_latest.py. A price that has not moved scored 1.0 and showed
    as "expensive for this item" (27% of items in the first latest-listings report); it now scores about 0.5, "normal". The latest report says "expensive now" (was "dear now").
  - Banner: "Daily build fresh / stale / very stale" with limits 26 h / 36 h (lib.freshness takes the limits; its defaults, 3 h / 12 h, are unchanged).
  - Forever derive workflow: no GitHub schedule (it only made skipped runs); the Cloudflare Worker starts it.
* First derive with packs (Nov 29 02:08 UTC, 34 min, saved): "from packs" 72 of 98 hours for every house (Nov 25-27 packed; Nov 28-29 hourly), as designed. But load s barely
  changed (house 110: 37 s, was 34) and calc s about DOUBLED on every house (110: 196 s, was 91 on Nov 27). Tables are proven identical either way, so results are right; the cost is time.
  Local test (pretend house, 200 items, ~25k listings an hour): column types identical; rows of a rebuilt hour come back in auction id order instead of grouped by item; derive took
  7.0 s from packs vs 7.3 s from hourly files (no slowdown); rebuilding a day takes ~0.5 s, so loading is dominated by turning files into snapshots, not by downloads (packs save
  storage and file count, not load time). A vectorised rebuild was tried and was no faster (0.45 vs 0.46 s); reverted. Cause of the real slowdown NOT known.
* v0.7.58: diagnosis tool. `forever_derive.py --compare-packs` (workflow input compare_packs = yes, report only, never saves): loads the chosen house(s) three ways in ONE run
  (hourly files; packed days; packed days with rows grouped by item like Blizzard's files, load_source(pack_sort_by_item=True)), times load and derive for each, shows each load's
  row order, and checks items / item_hourly / shelves are identical. Same machine, same data: tells apart row order, packs themselves, and runner speed.
* Compare run on real data (Nov 29 03:01 UTC, house 110): hourly files load 26 s calc 203 s; packed days 23 s / 202 s; packed days grouped by item 26 s / 201 s; all tables
  identical. So packs and row order are NOT the cause: the calculation itself takes ~200 s now (91 s on Nov 27 was the odd one: same code apart from a one-line tie rule; a faster
  runner or easier data). Packs are kept (same load time, 3.5x smaller, solve the file count).
* v0.7.59: `forever_derive.py --profile` (workflow input profile = yes, report only): derive for the chosen house under cProfile; prints seconds and share for the named parts
  (classify_series, _floors_and_units, profile, detect_flips, flag_spikes, flag_blips, price_bands, wall_report, shelves_for_item, aggregate_rates, tsm_style_market_value) and the
  15 functions with the most own time. Result awaited when v0.7.60 was built.
* v0.7.60: QUICK DERIVE (Nov 29; player: "I would optimally like to see derive data updated more than once per day"; "It doesn't feel like something has to be lost").
  - engine/derive.py split into derive_inputs(snapshots) -> DeriveInputs(intervals, fu, last_book, now, snap_ts) and derive(inputs=..., reuse_profile=..., reuse_flips=...);
    derive(snapshots) unchanged. extend_inputs(kept, new_snapshots, keep_hours): classifies only the pairs that involve a new snapshot (each pair depends only on its own two
    snapshots, so kept pairs are exactly what a rerun would give), adds the new hours' lowest price / units, trims to the window (pairs with t0, hours with ts, newer than now - hours).
    Tested: a quick derive equals a full derive at the same hour (items, item_hourly, shelves, calibration counts) for 1 new hour, 12 hours one at a time, and 12 at once.
  - tools/forever_derive.py --mode full|quick, --cache-dir. Full (default; the Cloudflare Worker's morning run): as before, and keeps per house in the cache folder: intervals, fu,
    snapshot times, profile, flips, engine version and a settings signature. Quick: loads only the days from the kept last hour to today, takes the snapshots from that hour on
    (the first must BE that hour), extends, derives with the kept profile and flips, stores items, shelves, book_now, calibration, calibration_history every run and item_hourly at
    most every 6 hours (meta hourly_stored_ts); "no new hour" stores nothing. Falls back to a full run (report: "full*" and the reason) when there is no cache, it is unreadable,
    it was made by another engine version or settings, it is over 30 hours old, or its last hour is not in the files. Shelves and flips are now stored even when empty (an old file
    could otherwise keep showing shelves that are gone). Report column "run": full / quick +N / full*.
  - Cache: GitHub Actions cache (actions/cache restore with prefix forever-derive-cache-, save under a key per run), NOT the dataset (the kept work is 3-5 MB per house; hourly in
    the dataset would add over 1 GB a day of file history). A missing cache only costs a full run.
  - Schedule: hourly quick at :50, OFF until FOREVER_DERIVE_HOURLY = yes; full once a day from the Cloudflare Worker (mode not sent = full). Banner: "Tables fresh / stale / very stale".
  - Speed-up 3 (doing the per-item work for all items at once) is not in this build: it waits for the real profile.
* Real profile (Nov 30 01:44 UTC, house 110, 96 snapshots, 93,722 listings an hour, 1,359 items; 384 s under the profiler, ~200 s normally): detect_flips (the past-buyouts
  list) 298 s / 78% because it RUNS THE CLASSIFIER AGAIN itself (classify_series 385 calls: once over the window and again over many sub-windows, engine/itemview.py); hour-of-day
  profiles 24 s; per-item work (walls 20, bands 7, shelves 6, spikes 6, blips 1) ~40 s; pandas string handling (string_arrow) prominent in the slowest functions.
* First quick run (Nov 30 17:52 UTC, save, 12 houses): every house "quick +2"; per house load 3-6 s, calc 3-10 s (a big house ~16 s vs ~230 s full); ~2.5 min of work for 12 houses
  vs ~34 min full; 61 files / 4.3 MB (no item_hourly: within 6 h of the full run). FOREVER_DERIVE_HOURLY = yes set by the player.
* v0.7.61: PHASE 2, BUY TARGETS ON FOREVER (Nov 30; "start phase 2"; AH cuts stay assumed until the player checks them in game).
  - Hourly history per house: engine/foreverdaily.build_house(hourly=True) also returns the hourly table in engine.daily.HOURLY_COLUMNS (engine.daily.hourly_long: lowest price,
    units, u5 / u10 = units within 5% / 10% of the lowest price, p15 / p30 = price of the cheapest 15% / 30% of the units, spike, blip, flag_wipe, flag_long_gap), edges trimmed.
    The Forever daily tables job stores it per house and US Eastern day at hourly/h<house>/h_YYYY-MM-DD.parquet (plan_hourly: merged with the stored day by
    engine.daily.merge_hourly, the new reading wins per item and hour, rows only the stored day has are kept, unchanged days not rewritten), in the same commit as the daily files.
  - tools/forever_buy.py: per house, the last 60 stored days of that house's history -> engine.targets.analyze_targets (the retail engine unchanged) with item groups = item subclass
    (else class) and names from tables/forever_items.csv.gz, and the house's ASSUMED cut for the resale check (AH_CUTS: faction 5%, neutral 15%) -> export_tables ->
    engine/h<house>/buy_targets, buy_calibration, buy_when, buy_meta (what the app's Buy targets tab already reads). One commit; a house with too little history keeps what was stored.
  - Forever daily tables workflow: a second step runs forever_buy --save after a saving run (input buy, default yes), so the targets refresh once a day by themselves.
  - App: the Buy targets tab's empty message now says when targets appear. Tab code unchanged.
  - Note: the targets engine works on clock hours; the real fetcher stores one snapshot an hour (:22), so its history has no gaps beyond missed fetches. The pretend fetcher's timing
    jitter left a quarter of the clock hours empty, so the tests space pretend snapshots exactly an hour apart.
  - Checked: each house gets its own hourly files with every column the targets need (houses never pooled); a shorter second run never shrinks a stored day; report only stores
    nothing; the buy job builds all four tables per house with names, groups and each house's own prices; the neutral house uses the 15% cut; too little history keeps what was
    stored; a house without history is reported and skipped; the workflow runs the buy step after the daily tables.

### Planned, saved for later (NOT started): cross-market sniper (asked for by the user, Nov 25)
* What: a front-end tab for Forever that finds listings on one auction house that could be bought and resold for more on another. A toggle picks the faction, "Alliance" or "Horde" (the user plays Alliance on the PvP ruleset; a Horde character on another ruleset is possible later), and the tab covers
  faction to neutral and neutral to faction for that faction.
* Why neutral to faction is the likely source: sales on the neutral house are slower and fewer players scan it, so a cheap listing there may still be up when the hourly run sees it. If recorded sales rates show the faction house is the slow one for some item, the other direction can pay too, so both directions are computed.
* Needs, none of it built: the house-to-faction map (only 110, 113 and 116 are assumed to be Alliance, Horde and neutral, from a community post, not from a listing); which neutral house pairs with which faction house (15 houses, five per group, pairing unknown); the sell-side cut and deposit on each house
  (Classic had 5% on faction houses and 15% on the neutral one; NOT verified for Forever, check in game); sales rates per house; how a character moves goods between houses (time and travel). Price floors alone are not sale prices: the health check found Blackwater's floors about 1.75 times house 110's, and a price on a house where little sells is not a price anything sells at.
* Scope note: commodities first (per-unit prices and the sales classifier exist). Regular auctions (gear and other single items, quantity 1) need per-listing comparison, which is the non-commodity analysis deferred earlier.
* Depends on: this adapter, the house-keyed tables stored daily, the Retail / Forever switch in the app.
* Fix run (Nov 30 21:25 UTC, days 10, end 2026-11-28, save): 239 of 239 hours per house from packs, the Nov 25-27 hole filled (12 new hourly-history files); buy targets for all
  12 houses over 18 days ending 2026-11-30, medians in line with current prices (Cured Rugged Hide 24.24 median vs 23.93 price_day), 162 graded rows on the big houses.
* v0.7.62: CLEANUPS A (Nov 30; "Build A into the next development phase").
  - Buy targets: engine.targets.ordered_chances caps every chance at the one it cannot exceed (deeper tier <= shallower tier, fewer days <= more days; a blank caps nothing).
    The run showed steal 85% over great 84% on several items: depth bands are graded separately, so small samples can come out a point the wrong way. The cautious number is kept.
  - Buy report: the sample shows the list as the app does by default (great target under 50% of the median, lib.BUY_EXTREME; a test keeps tools/forever_buy.EXTREME_DEPTH equal),
    counts the items left out, and marks targets 'extreme' or 'no chance'. The run's Decoded Twilight Text (median 45.08, targets 14 / 5 / 4) was already hidden in the app by
    the 'Include extreme discounts' box and the 50% chance slider; only the report showed it.
  - Gold in play (engine.foreverdaily.book_stats): listings priced over 10x the item's 30%-of-units price in that snapshot are left out of `gold` (GOLD_OUTLIER_X, GOLD_REF_SHARE).
    buy20 / buy200 still walk the whole book. Stored days are not rewritten: each daily run fixes the days it builds, so the inflated figures age out (a --rebuild run would also
    let the trimmed edge days of its window replace complete rows, so it is not advised for this).
* v0.7.63: CRAFTING, STEP 1 (Dec 1; "go ahead": all recipes priced from history, auction house vs vendor outlet, vendor flips).
  - craft.py (top level, read by the app; no new job, nothing new stored): recipe_book (placeholder professions and recipes without an item or reagents dropped; crafted qty =
    mean of min / max, else 1; a reagent without an amount leaves the recipe unpriced), history (one house's commodity rows, item-days with 12+ usable hours, newest 7 days),
    craft_table, craft_view, breakdown, reagents_of, vendor_flips.
  - Per recipe and day: reagent cost = sum(amount x that day's price_day); a reagent never on this house's auction house in the window but with a vendor buy price
    (purchase_price_copper) takes that price and is listed under 'Check vendor' (the item data prices every item, not only vendor-sold ones). Outlets: auction house =
    product price_day x qty x (1 - cut: 5% faction, 15% neutral, assumed); vendor = sell_price_copper x qty, no cut. Typical = median over the days; the better typical
    outlet is 'best'; pays = share of priced days the best outlet made money; profit now = the same at the lowest prices in engine/h<house>/book_now.parquet (hourly).
    Speed = the product's median sold_low_day. Gear (single auctions, not in the daily tables) is priced through its vendor outlet.
  - Vendor flips: units in book_now listed under the item's vendor sell price; profit = (vendor - price) x units.
  - App: a 'Crafting' tab between House flips and Forecasts (all earlier tabs kept): filters (profession, outlet, typical profit, share of days paid, AH sales, hide
    vendor-reagent recipes, search), metrics, click a recipe for its breakdown, an Auctionator list of the top 30 recipes' reagents (vendor reagents left out), the
    unpriced recipes with the reason, and vendor flips with their own Auctionator list. Loads the recipe tables, item data and the newest 10 daily files (cached 15 min).
  - Not yet: batch size (one craft at the lowest prices), make-or-buy for intermediate reagents, cooldowns. Vendor prices are not yet checked against Forever in game.
* AH cuts CHECKED IN GAME (Dec 1, the player's sale mails): Alliance 8s99c sale -> 44c cut (5%, rounded down to the copper); Blackwater 10s00c -> 1s50c (15%). The deposit
  is returned on a sale (lost only on expiry or cancel), so it stays out of profit. Horde is taken to match Alliance. Wording in houseflip.assumptions, the buy and derive
  reports and the Crafting caption changed from "assumed" to "checked in game Dec 1" (v0.7.64); the numbers did not change.
* v0.7.64: CRAFTING REVISIONS (Dec 1; columns and logic agreed with the player before building).
  - Main table, per craft (you cannot make less than one), 12 columns: Item crafted (item, xN when a craft makes several, recipe name in brackets when it differs),
    Profession, Sell to, Sells for typical, Cost to craft typical, Profit typical (= sells for - cost, so the row adds up), Margin typical, Profitable days ("5 of 7"),
    Profit now, Current Price Conditions (profit now against the craft's own daily profits: above the 85th / below the 15th percentile = better / worse than usual;
    blank with fewer than 3 days), Sold/day, Vendor reagents. Removed: Recipe/Makes/Qty (merged), AH and Vendor profit (in the breakdown), Days priced (in
    Profitable days), Check vendor and Missing (Missing stays in the unpriced section).
  - Prices: reagents at the daily buy20 (average of the cheapest 20 units; blank -> price_day); now = the cheapest 20 units in book_now (fewer listed -> the lowest).
    The crafted item at its lowest listing (price_day; now = lowest in book_now).
  - Vendor reagents: craft.VENDOR_REAGENTS (threads, vials, flux, salt, spring water, milk, spices, dyes, bleach, simple / star wood, copper rod), matched by name in
    Forever's item table, priced at Forever's vendor buy price ALWAYS (even when listed cheaper). The player adds names ('Also bought from a vendor') and removes list
    items ('Not bought from a vendor'); both kept in the page address (vadd, vdrop). A reagent with no auction price and not on the list has no price (the recipe is
    listed as unpriced with a hint to add it). The v0.7.63 rule "never on the AH -> vendor price" is gone.
  - Breakdown (click a recipe): the headroom line; reagents (Reagent, Amount, Buy from, Typical / Current price per unit, Current Price Conditions Cheap / Usual /
    Pricey against the reagent's own days, Stock-up price = the house's 'great' Buy target with its 3-day chance, Max price, Cost per craft); then the selling rows
    (auction house and vendor, per unit and per craft after the cut, typical and now). Max price: budget = typical sells-for (better outlet) - vendor reagents;
    headroom = budget / the AH reagents' typical cost; each AH reagent's max = typical x headroom (all bought at max = break even).
* v0.7.65: GOLD AS 12g 05s 06c, PILOT ON THE CRAFTING TAB (Dec 1). lib.gsc_cell pads silver and copper so digits line up; app.gold_text wraps a table in a pandas Styler
  that shows that text while the cells stay numbers (sorting by value); column_config(..., gold_as_text=True) leaves gold columns without a Streamlit number format
  (the two do not combine). Used for the Crafting main table, the reagent and selling tables and Vendor flips; every other tab keeps %.4f until the player confirms
  sorting works in the browser. Also fixed lib.gsc for losses (-1.5g was shown as -2g 50s 0c).
* v0.7.66: FOREVER CRAFT TIMES JOB (Dec 1; report first, save after the player checks it). Workflow 'Forever craft times' (tools/forever_craft_times.py, logic
  engine/forevercraft.py). Source: Forever's own client tables from wago.tools (https://wago.tools/db2/<Table>/csv?build=<1.60.x.y>; the 1.60 build line is
  Forever's, filed under a product name that does not say Forever). Never Classic Era: no Forever build listed, or a non-1.60 build typed in -> it stops.
  Tables: SpellEffect (Effect 24 create item -> item, count), SpellReagents, SpellName, SpellMisc (CastingTimeIndex), SpellCastTimes (Base ms), SpellCooldowns
  (max of RecoveryTime, CategoryRecoveryTime). Matching recipe -> spell: recipe id is a creating spell / the only creating spell / the one with the same reagents
  and amounts / the one with the same name; otherwise unmatched and listed. Stored with save = yes: tables/forever_craft_times.csv.gz (recipe_id, recipe,
  profession, spell_id, match, cast_s, cooldown_s, makes_client, build) + tables/forever_craft_times_meta.json. Not used by the app yet (the next crafting release).
* Craft times saved (Dec 1, build 1.60.1.71139, product 'wowf'): 2,309 of 2,311 recipes matched (Gordok Ogre Suit x2 unmatched: two spells, same item). Medians:
  Blacksmithing 25 s, Tailoring 45 s, Leatherworking / Engineering 12.5 s, Alchemy / Cooking / First Aid / Mining 3 s; 15 recipes with cooldowns (Mooncloth 95 h,
  Arcanite 47 h, elemental transmutes 23 h). The player accepted the client's cast times without timing them in game (gear crafts being slower fits his experience).
* v0.7.67: CRAFTING, THE BIG STEP (Dec 1). All agreed with the player before building.
  - Gold as 12g 05s 06c on EVERY tab (sorting confirmed by the player on the Crafting pilot): column_config leaves gold columns to gold_text() by default.
  - My professions (query 'prof'). craft.Planner: each reagent bought or crafted by a recipe of a ticked profession, down the tree (MAX_DEPTH 6). An item already
    on the path is only bought (loops end); a recipe with a cooldown is never chosen by itself as a step (forcing Craft allows it); per item the choice minimises
    cost + lam x time: lam 0 = most profit per craft; 'most gold per hour' finds the lam that maximises (sells - cost) / time (Dinkelbach; exact because choices
    add up independently). The plan: bill of materials (what is bought, units per craft), steps (recipes crafted along the way), cycles = 1 + steps, time = own
    cast + steps' casts. Typical cost = median over days of the bill of materials at each day's prices, so every column follows the plan.
  - Craft times: tables/forever_craft_times.csv.gz; a recipe it lacks takes its profession's median, else 3 s. Gold/hour = typical profit / casting hours (buying,
    mailing, posting not counted). Cooldown recipes carry '[cooldown 23 h]' in their name.
  - Batch (crafts at a time): buying walks up the hourly listings for the batch's units (craft.NowBook: average of the cheapest max(units, 20); more than 20 wanted
    and fewer listed -> no price now). Days to sell = batch x qty / sold_day (AH outlet only). Sales cap OFF by default (sales are a lower bound); on: AH batch
    cut to sold_day x multiplier x days (defaults 2 x 2).
  - Main table 15 columns: the 12 agreed + Cycles, Gold/hour, Days to sell (+ Batch when the cap is on); sorted by typical profit, or gold per hour in that mode.
  - Breakdown: plan line (cycles, casting seconds, gold per hour), Auto / Buy / Craft per craftable item in the tree (session keys craft_ovr_<recipe>_<item>),
    steps table, the reagents bought (with 'Units for the batch'), selling rows. Auctionator list = the plans' bought reagents (vendor items left out).
  - engine/forevercraft.newest_build prefers the live 'wowf' product over beta products of the same build line.
* v0.7.68: CRAFTING FIXES (Dec 1, from the player's first look at v0.7.67).
  - Bug: 'Typical profit at least' could not go below 0 and started at 0, so every recipe that loses money on a typical day was hidden with no way to show it
    (Free Action Potion was missing from both the table and the unpriced list). Now empty by default = every recipe, losers at the bottom; negatives allowed;
    a 'Hide recipes that lose money' box.
  - Confusion: Blackmouth Oil showed a loss in 'Profit now' (a batch of 1,000 = 2,000 Oily Blackmouth bought up the listings at 4s32c against 1s45c typical)
    beside a positive gold per hour (typical profit 64c per 5 s craft). Now 'Profit now, one craft' (cheapest-20 rule, same footing as typical; Current Price
    Conditions compare this), 'Gold/hour, typical', and separate 'Batch' + 'Batch profit now' (the whole batch at current listings). 17 columns.
  - Suggested batch (the default; 'My number' still there; sales cap still optional and off): craft.suggest_batch keeps adding crafts while the next craft's
    reagents cost less than one craft sells for at the current listings (binary search; total cost is convex), 0 = not now; vendor-only reagents: MAX_SUGGEST
    1000. A product not listed now uses its typical price as the selling price. The selling side is not modelled (Days to sell).
  - NowBook: with fewer than 20 listed, the average of exactly the units bought (more than listed = no price). Before, any purchase of up to 20 units took the
    lowest price, which made batches look cheaper than the listings allow.
  - Reagent table: 'Current price' (cheapest 20, one craft) and 'Batch price now' (the batch up the listings); conditions use the first.
* v0.7.69 (Dec 1): the 'Auction house sales at least' filter now removes every row below it, a blank Sold/day counting as none. Vendor-outlet crafts passed it
  before (a vendor buys everything), which left rows showing None after 'sales > 1'; a 'Keep crafts sold to a vendor' box restores that. Player confirmed Free
  Action Potion shows again and only pays when Blackmouth Oil is crafted (Alchemy ticked), as expected.
* v0.7.70 (Dec 3): Buy targets per unit and speed (player's request). lib.buy_view gains 'Saving per unit (g)' = median - target, 'Resale profit per unit (g)' =
  median x (1 - house cut) - target, 'Sold/day (units)' (the market table's daily_est) and 'Days to sell near floor' = units near floor / sold a day (blank when
  nothing is seen sold). Worth (the total) is unchanged and still sorts the list. 16 columns.
* v0.7.71 (Dec 3; replaces v0.7.70, which was not pushed): Buy targets also get an Auctionator shopping list of the filtered table in its order
  ('WMD Buy <good|great|steal> <house> <time>'; items without a name left out).
* Dec 3: Backblaze "daily storage cap" emails at 1:45 PM ET are the RETAIL data (nothing Forever uses Backblaze; storage is metered through the day from 7 PM ET).
  The player keeps the retail data as a possible forecasting training source; nothing deleted, nothing changed.
* v0.7.72: PHASE 1 OF THE TO-DO LIST (Dec 3).
  - Failure alert: .github/workflows/forever_alert.yml (copy tools/forever_alert.yml), workflow_run on the Forever jobs by exact name (a test keeps the names
    real). Failure / timed out -> opens issue "Forever job failed: <job>" (GitHub emails it), or comments if one is open; next success -> closes it. Cancelled
    and skipped runs are ignored. Uses GITHUB_TOKEN (issues: write).
  - When to post: engine/postwhen.py. Per item, from hourly/h<house> history: each usable hour's lowest price / that US Eastern day's median; the best 3-hour
    window learned on the first half of the days, graded on the second; 'rhythm' needs a graded lift >= 2% and replication (correlation of the 24 hourly values
    between halves) >= 0.50 with 8+ days (0.30 let ~6% of pure-noise items through; 0.50 ~0.5%). Day of week the same way from 42 days. Written by the daily
    buy step (tools/forever_buy.py) as engine/h<house>/post_when.parquet, ~14 s per house. Prices only: hourly history has no sales per hour.
  - Watch list (Phase 1): watch.py; app 'Watch list' tab between Crafting and Forecasts (all other tabs kept). Lists per house in the page address (wi = items,
    wr = recipes, 'house:id.id|house:id'); a 'Watch this item' tick in every item's details and 'Watch this recipe' in a recipe's breakdown; an add box over
    every item name. Watched items: typical, now, conditions, lowest in 7 days, stock-up (great target) + chance, Buy now, sold/day, when to post; gear without
    auction data says so with the vendor price. Watched recipes: profit typical / now, conditions, gold/hour, batch, reagents at stock-up now, when to post,
    plus a reagents table; Auctionator lists of whatever is at 'Buy now'. Item details and recipe breakdowns show the when-to-post sentence.
  - Phase 2 (agreed, not built): gear auctions in the data; sign-in with per-person saved lists (anonymous code, nothing naming the person) and a target price
    per item; price alerts to Discord (email if easier), timed to the hourly pulls.
* v0.7.73 (Dec 31): v0.7.72 reviewed before it was merged; two faults fixed, nothing else changed.
  - When to post: each price is now compared with the 25 hours around it (weekday: the 7 days around it), not with its calendar day or week. With the old yardstick any
    item whose price drifted looked "best" just after midnight and on Mondays (falling) or Sundays (rising). A weekday now also needs replication >= 0.70 and must run
    high in every graded week (3+). Made-up markets with NO rhythm, 49 days, 150 items each, share wrongly given a best weekday: no drift 8.7% -> 1.3%, jumpy 30% ->
    1.3%, falling 1% a day 44% -> 1.3%, falling 3% or 5% a day 100% -> 0%, rising 3% a day 98% -> 0%. Wrong best hour when falling 5% a day: 44.7% -> 0%. A planted
    evening rhythm is still found, also on a falling item. It mattered now: the weekday part switches on at 42 days of history and about 49 exist.
  - Watch list: an item added with the box came back after 'Stop watching' once that box was emptied, and a remembered tick could undo a change made on another tab. Clicks
    now change the list (on_change) and the saved list decides what every tick shows. Two watched things with one name show their ids in 'Stop watching'.
  - Tests: tests/test_watch_app.py drives the real app with Streamlit's test runner. test_forever_compact compared paths with "/" and failed on Windows; fixed.
* v0.7.74 (Dec 31): FORECAST LAB, a report-only test bench (engine/forecastlab.py, tools/forever_forecast_lab.py, workflow "Forever forecast lab", started by hand; it has no way
  to store anything and nothing in the app uses it). NO RESULT ON REAL DATA YET: everything below was checked on made-up markets only.
  - Why the retail forecasts disappointed (2p to 2r): the target was the lowest listing (28% average miss a day, mostly single listings); every model saw only the item's own past
    prices (group peers were tried and added nothing); grading was average error, never a buy or wait decision; and it never ran on Forever.
  - What is new: target = the day's median depth price (p15); about 34 signals known that evening (stock against normal, thin listings, evening against day, sales one day late, the
    group, the whole house, the same item on the other houses); gradient-boosted trees for the price and its 50% / 80% ranges; chances of "10%+ cheaper within h days" (seen in at least
    2 hourly snapshots) and "10%+ higher in h days"; and a test in gold (buy at buy20 tonight, sell at the lowest listing h days later, after the house's cut).
  - Honesty: walk-forward by week, outcomes known before the block only; ranges set on the last 5 training days; spike / blip flags never used (they look 12 hours ahead); every
    method graded on the same cases. "Proven" = beats its bar (price 3%, chance 5% Brier), on 70%+ of the test days, in every test week, and for chances 2%+ at telling items apart on
    the same day. The last two rules were added after the first version called 2 of 64 tests on made-up markets with nothing to find "proven"; with them 0 of 96.
  - Checked: a planted stock signal and a house that follows the others are found; noise proves nothing; changing the future changes no signal and no earlier forecast; the ranges hold
    about as often as they say. 4 houses x 1,400 items x 49 days: 20 s to prepare, about 6 s per test week and horizon.
  - Next, only for what is proven: store it daily, grade it live in a ledger, then show it in the Forecasts tab and as buy / wait hints. Not proven = not shown.
* v0.7.75 (Jan 1 2027): JOBS ON TIME, AND FOREVER WITHOUT RETAIL. No number in any table changes.
  - Measured: the hourly quick derive ran 3 to 5 times a day (GitHub's timer), 3 to 10 minutes each; the daily tables, set for 18:47 UTC, started 21:56 to 02:04; compaction, set for
    06:43, started about 14:00 to 17:00. The owner's Cloudflare Worker starts "Hourly Auction Extractor" at :00 and :30 within seconds; every second Forever fetch brings a new hour.
  - Quick derive: starts when a Forever fetch succeeds (workflow_run), no longer on a timer. Gate unchanged (FOREVER_DERIVE_HOURLY = yes). A run with no new hour stores nothing and
    no longer saves another 22 MB copy of the job cache. GitHub allows three chained levels: clock -> fetch -> derive -> alert is exactly three, so nothing may be chained after derive.
  - Daily jobs: tools/forever_clock.py runs inside "Hourly Auction Extractor" (job `clock`) and starts compact (06:30 UTC), tables (09:30) and daily tables (18:30) once each, with
    save = yes, if their variable is yes and no run on main has started since that time. A missed check is made up 30 minutes later. The GitHub timers stay as a backup.
  - Retail switch: repository variable RETAIL_JOBS = off stops the retail fetch, compaction and daily chain; unset = on. Nothing in the app or in any Forever job reads retail data.
    The workflow "Hourly Auction Extractor" must stay: it is Forever's clock. Compaction and the chain can still be started by hand with force = yes. Nothing stored is deleted.
  - The failure alert also watches "Hourly Auction Extractor".
* v0.7.76 (Jan 1 2027): THE FORECAST LAB, CORRECTED, AND ITS FIRST REAL RESULTS. Nothing in the app changes. The v0.7.74 lab must not be used: its results are false.
  - The mistake (mine): v0.7.74 measured every forecast against the day's MIDDLE price and "bought" at it, hours after that price was gone. On real data it called all 12 questions
    proven, with picks making +74% a day. A made-up market whose price wanders hour by hour with nothing to find shows the fault: the old lab "proved" 4 of 4, the new one 0 of 4.
  - Now everything starts from the price at the forecast hour (median of the last 3 hourly p15 readings, 2+ needed); a trade buys 20 units at once (never under the current depth price)
    and, as a harder test, 2 to 6 and 6 to 12 hours later. The bar for chances also knows an item's swing inside the day. Signals that are blank in training are left out
    (scikit-learn 1.9 stops on them). Forecasts can be made at any hour: LabCfg.anchor shifts the clock so that a "day" ends at that hour; signals from the daily table are then one day
    late, or two before 3 PM. New question: "I need the item anyway: wait for 10% off, or buy now?" (grade_wait).
  - Honesty checks: changing the future changes no signal and no earlier forecast at 0, 6, 12 and 18; 0 of 96 questions falsely proven on markets with nothing to find, where waiting gains
    nothing on average.
  - Results (12 houses, 1,505 items, Nov 18 to Dec 31; 21 / 19 / 15 unseen days for 1 / 3 / 7 days ahead; full report in analysis/2027-01-01-forecast-lab). Midnight, 6,
    noon and 18 give the same picture:
      price: average miss 12 to 16% / 21 to 22% / 19 to 20% smaller than "stays put", better on every unseen day. But the TYPICAL 1-day miss barely moves (5.4% -> 5.3%).
      chance of 10%+ cheaper within 1 / 3 / 7 days: skill +18 to 19% / +22 to 23% / +25 to 26% over the past rate of similar items; what is said comes true (said 75%, came true 76%).
        The 7-day midnight chances between 15% and 75% ran 5 to 12 points too high (its first test week had little to learn from); the other hours were fine.
      chance of 10%+ higher: +12 to 15% / +15 to 16% / +10 to 11%. Between 25% and 65% it says 3 to 12 points too much.
      ranges: 50% ranges held 50 to 54%, 80% ranges 79 to 82%. They are wide (3 days ahead the 80% range is about 1.4 times the price): that is the market.
      waiting for 10% off instead of buying now, 3 days: from an 80% chance (46% of cases) the price paid fell about 7% on average and was lower 94% of the time; from 70 to 80% it broke even;
        under 50% waiting cost about 17% more on average, because prices that do not dip often climb. 1 day: about -9% and +7 to +9%; 7 days: about -6% and +14%.
        In between it is close: 1 day -1 to -2%, 3 days about +4%, 7 days +8 to +12%. So "wait" is said from 80% and "buy now" under 50%. The first line, 70%, was moved after seeing these bands; the live record is the real test of it.
      gold, top 5% of items by chance of a rise: bought at once and sold 3 days later +31 to 34% a trade on average, typical +16 to 18%, 7 in 10 paid. Bought 2 to 6 hours later the typical
        trade makes only +2 to 6%, and 6 to 12 hours later it LOSES 3 to 7%. 1-day trades lose unless bought at once. Assumes every unit sells at that day's lowest listing.
  - What it leans on: distance from the recent average and the 7-day middle, the price on the other houses, height above the 14-day low. Stock and sales add little.
  - So: forecasts are worth showing, but only fresh ones. A forecast that is half a day old is worth little.
* v0.7.77 (Jan 1 2027): FORECASTS IN THE APP. Needs the repository variable FOREVER_FORECAST_BUILD = yes; until then the app looks as before.
  - engine/foreverforecast.py + tools/forever_forecast.py (workflow "Forever forecasts", report-only unless save = yes). The models are the lab's own (forecastlab.fit_block; a test checks
    that the job, knowing nothing of the future, makes exactly the lab's forecast). Made at midnight, 6, noon and 18 US Eastern; started by tools/forever_clock.py at 05:00, 11:00, 17:00
    and 23:00 UTC (an hour later by the clock in summer). Trains in the run, keeps no model. History from hourly/, the newest hours straight from the snapshots. A house whose newest
    reading is over 3 hours older than the forecast hour gets no new forecast.
  - engine/h<house>/forecast_now.parquet: item_id, horizon (1, 3, 7), made_at, price_now, guess, lo50, hi50, lo80, hi80, p_cheaper, p_higher. Prices are p15 (gold), not the lowest listing.
  - engine/h<house>/forecast_ledger.parquet: every MIDNIGHT forecast ("model", and "naive" = stays put), never rewritten, graded when its days are over, 90 days kept. lib.LEDGER_COLUMNS plus
    p_cheaper, p_higher and what came of them (cheaper, higher). `actual` is the day's median p15.
  - App: the Forecasts tab starts with the newest forecast of every item (chances, guess, 80% range, and "If you need it": wait for 10% off from an 80% chance, buy now under 50%, else either way); the record and
    its scoreboard follow. Item details draw the newest forecast on the price chart and state the chances. A forecast over 9 hours old is marked out of date.
  - Not shown on purpose: "buy this to resell" picks. They only paid when bought within hours of the forecast, and the test assumes everything sells at the lowest listing.
* v0.7.78 (Jan 1 2027): THE QUICK DERIVE KEEPS ITS WORK AGAIN. No number in any table changes.
  - Found in the first automatic round after v0.7.75 went live: the quick derive ran and saved all 12 houses, but GitHub refused to store its job cache ("cache write denied: token has no
    writable scopes"). Since June 26 2026 GitHub gives runs started by workflow_run a read-only cache. So every quick run started again from the last full derive (12:40 UTC): right
    numbers, but more hours to redo each time (up to 24), and the same hour stored twice because "no new hour" was never true.
  - Now "Forever Auction Extractor" has a second job, refresh-tables, that starts "Forever derive" (mode = quick, save = yes) after a fetch that succeeded. A started run may write the cache.
    The gate is the same (FOREVER_DERIVE_HOURLY = yes). If the derive cannot be started, the fetch run fails and the alert opens an issue.
  - Not done: GitHub's own override (cache-mode: write), because it switches off a protection.
  - The derive is no longer the third link of a chain, so the three-level limit no longer applies to it.
  - Also found: GitHub does not start "Forever failure alert" after a run that another workflow started (seen: no alert run followed the first directly started derive). So since v0.7.75 a
    failure of a daily job started by the clock would have gone unreported. Now the clock job also runs tools/forever_alert_sweep.py every 30 minutes: it reads the newest finished run of the
    derive, compact, tables, daily tables and forecasts on main and opens, comments on or closes the same issues. A run is never reported twice. New jobs go in WATCHED (a test checks it).
* v0.7.79 (Jan 1 2027): THE WAIT / BUY-NOW HINT, CHECKED ON RETAIL. Nothing in the app changes.
  - Why: the 80% and 50% lines (v0.7.76) were picked after seeing three weeks of Forever results. Retail (Oct 27 to Dec 31, about 3,000 items) had no part in that choice.
  - The rule was committed before the run: same model and lines, nothing tuned; each half must be right on average, on 70%+ of the unseen days and in every test week; 3 days ahead counts most, at all
    four hours. forecastlab.check_hint prints it in every lab report.
  - Result: holds at 1, 3 and 7 days, at all four hours. 3 days: told to wait -8 to -9% (Forever -7%), told to buy now +14 to +17% (Forever +17 to +18%). Lines stay as they are.
  - The cost of waiting against "buy now" comes from a minority of items that jump: 65% of the retail cases were still a little cheaper (Forever 38 to 39%).
  - 7 days ahead, 50 to 70%: waiting cost 8 to 19% on both markets, so "either way" leans to buying now there. Not changed; for the owner to decide.
  - No better model found: 7 days ahead a recent average equals the model on retail (0.83 to 0.87 against 0.83 to 0.85 of "no change"), not on Forever (0.84 to 0.85 against 0.80 to 0.81).
  - How: tools/forever_forecast_lab.py --market retail (box `market` in the workflow). Reads engine/hourly/, item_daily and item_groups of the retail dataset; report only. Missing there: other houses,
    buy20, active_share; sold_day stands in for sold_low_day. Full numbers: analysis/2027-01-01-retail-hint-check.
* v0.7.80 (Jan 1 2027): WHAT THE REGULAR AUCTIONS (GEAR) HOLD. A report only: nothing is stored and nothing in the app changes.
  - tools/forever_gear_report.py + engine/forevergear.py, started from "Forever health check" with report = gear (boxes: houses, days). Reads the packed days; a listing is followed by its auction id.
  - Coverage: 952 of the 1,786 crafted products without a commodity price were listed within 7 days; a big house has about 880 up at a time, typically about 20 copies, the second cheapest at the same price.
  - Identity of an item for pricing: item id + bonus numbers. Modifier 28 (content tuning) and `context` are ignored: variant_key includes them and so splits one item into dozens of versions.
  - engine/forever_suffixes.csv: bonus number -> suffix name, from Forever's client (ItemBonus type 5 -> ItemNameDescription, build 1.60.1.71619). 1,621 items carry a suffix, 30% of listings, almost
    none crafted. The dearest suffix typically costs 4.9x the cheapest.
  - Sales: listings with over two hours left leave at the cheapest price 16 to 17% an hour (5% with no identical listing following), at dearer prices 0.5 to 1%. So a sale is best read as "left early while at the
    cheapest price", with a low and a high count. The last two hours cannot be read.
  - Full numbers: analysis/2027-01-01-gear-auctions.
* v0.7.81 (Jan 1 2027): GEAR PRICES IN THE CRAFTING TAB, as agreed with the owner.
  - New tables, one per house. engine/h<house>/gear_daily.parquet: item_id, day (US Eastern), hours listed, price_day (middle of the hourly lowest listing), units_day, sold_low_day, sold_high_day.
    engine/h<house>/gear_now.parquet: the newest listings by price level, columns as book_now. Only items recipes make or use, without a random suffix, listings with a buyout.
  - gear_daily: built by tools/forever_gear.py, last step of "Forever daily tables" (box gear: yes / only / no), from the packed days plus today's first hourly files. Rebuilds 8 whole days, keeps older ones.
    gear_now: stored by every derive run (full and quick) that finds a new hour. A problem with it marks the run failed but the other tables are stored.
  - Sales: sold_low_day = left with over two hours to go, no cheaper listing stayed behind, others did, no identical listing followed. sold_high_day adds those followed by an identical listing, and last copies.
    Listings that left although a cheaper one stayed count as taken down. Sales in the last two hours are in neither.
  - craft.with_gear / book_with_gear add gear to the history and the order book; commodities always win, so no other recipe's numbers change (tested). Gear listings over 3 hours behind the book are not "now".
    Rules are the usual ones: 12+ hours listed for a day to count, lowest listing less the cut, the better of auction house and vendor.
  - New column "Gear sold/day, at most (units)" (blank for everything else); "Sold/day (units)" holds the low count for gear. A suggested batch of gear is at most the low count of one day, at least 1; the
    player's own batch number is not touched.
  - Effect on all 12 houses: analysis/2027-01-01-gear-prices. In the big houses 490 to 537 gear recipes make a typical profit; 298 to 326 of those sell 1+ a day at the low count.
  - Not in it: gear with a random suffix (Watch list, later), vendor flips of gear (worth 1 to 4 gold per house), gear on the Market and Buy targets tabs.
* v0.7.82 (Jan 1 2027): GEAR WITHOUT SALES RANKS LOWER (Crafting tab, the owner's choice). Gear whose best sale is the auction house, with 0 sold on a typical day even at the high count, is listed after
  every profitable recipe that does sell and before the recipes that lose money (craft.ranked). Only the order changes, in both modes (profit per craft, gold per hour); no price, profit or sales number does.
* v0.7.83 (Jan 1 2027): DISENCHANTING, as agreed with the owner. Nothing changes in the Crafting tab's prices, profits or best sale until "I can disenchant" is ticked (de=1 in the page address).
  - disenchant.py (repo root: the app does not load engine/). What an item turns into depends on item level, quality, and weapon or armor. The groups come from Forever's client (ItemDisenchantLoot, build
    1.60.1.71619); THE ODDS DO NOT. Greens up to 60 use a published table that does not say it was measured on Forever; blues, epics and levels 61+ follow the older games. Epics from item level 56 count as
    1 Nexus Crystal and are marked unconfirmed (owner's choice).
  - engine/forever_disenchant_flags.csv: the client's "cannot be disenchanted" mark (ItemSparse Flags_0, 0x8000) for 5,214 green to epic weapons and armor; 1,619 cannot. Items the client's table does not hold
    count as fine once seen on the auction house: of 1,145 bind-on-equip pieces it does hold, 11 cannot. Not in the table and never listed = "Not checked", never picked as the best sale.
  - Value = average materials x the lower of their price now and their typical price, less the cut. In the Crafting tab: typical material prices, after the cut, as for every other sale.
  - Crafting tab: new columns "Disenchant profit, typical (g)" and "Disenchant note" (20 columns now), always filled, whatever the box says; "Sell to: Disenchant"; the filter "Craft to disenchant" = makes a
    profit disenchanted and beats a vendor, also when the auction house pays more (owner's wish).
  - New tab Disenchant: gear listed at or under "Pay at most" (value / (1 + margin), margin 15%), an Auctionator list, the odds used.
  - Arcane Salvager (salv=<percent>): an extra share of materials that the player sets, 0% to begin with, because its size is published nowhere. Its materials (2 Vision Dust, 1 Lesser Nether Essence) are taken
    off once per shopping round or batch.
  - New table engine/h<house>/de_now.parquet: the newest listings of gear that can be disenchanted, by price level, up to 2.5x its value (5 to 101 KB a house). Stored by every derive run that finds a new hour.
    A material that is not listed right now counts at its usual price.
  - Measured on all 12 houses: analysis/2027-01-01-disenchanting. Report: "Forever health check" with report = disenchant.
* v0.7.84 (Jan 1 2027): DISENCHANT ODDS CHECKED AGAINST REAL DISENCHANTS, two corrections. Replaces the "odds are not confirmed" and the "player sets the Salvager bonus" parts of v0.7.83.
  - Source: the owner's add-on (Blackthornes Tradeskills) logs every disenchant, those with an Arcane Salvager apart: 338 without and 1,036 with. Counts: analysis/2027-01-01-disenchant-odds.
  - CORRECTED: green weapons of item level 21 to 30 give Greater Magic Essence, not Lesser or Greater Astral (disenchant.WEAPON_ESSENCE). Only 4 such essence drops are in the log, all Greater Magic; the
    add-on's author reports the same from 13 more items. v0.7.83 valued level 26 to 30 weapons at about 3.5 times their worth, and they led the Disenchant tab.
  - ARCANE SALVAGER: the most dust or essence a green gives goes up by one (1-2 becomes 1-3, 2-5 becomes 2-6), the chances stay, a shard stays one shard. Measured averages 2.04 and 2.03 where 2 is expected,
    4.02 where 4 is. So blue gear gains nothing; epics are unknown and get nothing. The percentage box is gone; salv=1 in the page address, and an older salv=<percent> still means "used".
  - Its materials are charged once per batch of green gear only; before also for blue gear, which it does nothing for.
  - The other odds are kept: they fit at item levels 11 to 30 and 41 to 55, and for blues of 56+ (25 of 25 gave one Large Brilliant Shard). Hardly any data: greens 31 to 40 and 56+, blues under 56, epics.
    Without a Salvager the log gives slightly more than the app counts (1.62 against 1.5 where 1 or 2 are possible); not adopted, so values lean low.
- MEASURED Jan 1 2027, no version, nothing in the app changed: gear sales counts against the owner's real trades (analysis/2027-01-01-sales-check). sold_low_day had 14% of 1,264 real purchases (90% range 8 to
  21%), sold_high_day 47% (40 to 53%); 34% were in no hourly snapshot. So sold_high_day is NOT an upper bound. How many taken-down listings it includes is unknown, so no scale factor is derived.
  Commodity sales could not be tested: the trades are 0.02 to 0.05% of the sales counted.
- v0.7.85 (Jan 1 2027) the app reloads its own files when they change (app.py: _fresh_files). Right after v0.7.84 was merged the Disenchant tab stopped with a TypeError: Streamlit ran the new app.py while the
  old disenchant.py was still in memory (the page passed five values, the old function took four). Each run now compares every file's time and size with those it was loaded with, and loads it again when they
  differ. No number changes.
- v0.7.86 (Jan 1 2027) GEAR SALES USE THE HIGH COUNT (Crafting tab, the owner's choice after the check above). "Sold/day (units)" for gear = sold_high_day, and with it the sales filter, days to sell, the
  sales cap and the suggested batch (at most one day of the high count, at least 1). The low count stays visible as "Gear sold/day, cautious count (units)"; "at most" is gone, because real trades were missing
  from the high count about half the time. craft_table: column sold_high is replaced by sold_low (blank for everything that is not gear). The stored tables and every other item are unchanged.
  Purchases made to disenchant, which the add-on lists apart, do not explain the result: 15% and 47% of those 1,076, 11% and 45% of the other 188.
  Is the high count inflated by listings that were only taken down? Little, by this yardstick (houses 110 and 111, 5 days, items of recipes): listings dearer than the cheapest leave early at 0.9 to 1.0% an hour,
  the cheapest at 20 to 24%. If sellers take the cheapest down as rarely as dearer ones, 4 to 5% of the high count is that.
  Effect (typical profit unchanged everywhere, every item that is not gear unchanged): in the big houses typical gear sales of profitable recipes go from 1 to 8 to 12 a day, the average suggested batch from 5 to 7
  up to 22 to 33 pieces. All sellers together: one player sells only a share of it, which the app now says.
- v0.7.87 (Jan 2 2027) REALISTIC PROFIT orders the Crafting tab (analysis/2027-01-02-realistic-profit). craft_table: sells_real = the lowest of the window's daily prices and the price now, after the cut, never
  under the vendor price; profit_real = sells_real - what the reagents cost now (typical cost when not listed deep enough); gph_real = the same per hour of casting. Blank wherever the typical profit is blank.
  ranked() sorts by profit_real (gph_real in gold-per-hour mode), and "0 sold on a typical day comes after what sells" now holds for every auction house sale, not only gear.
  Why: bought on the day shown and sold later, the 50 best crafts by typical profit kept 66 to 81% of it after a day and 56 to 70% after three (22 days, 4 faction houses); by profit_real 98 to 101% and 88 to 89%
  for about the same gold. Typical profit, batch and every stored table are unchanged. The profit filter and "Hide recipes that lose money" use profit_real.
- v0.7.88 (Jan 2 2027) FIXES FROM THE REVIEW OF JAN 1. No stored table changes.
  - Failed loads: a file that does not exist is an empty table, as before; a file that cannot be fetched is tried twice, named in a warning at the top of the page and never kept, so the next click asks again
    (app.py: FAILED, forever_lib.fetch_again / is_missing). Before, a failed download counted as "no data" for 10 to 15 minutes without a word; without gear history the Crafting tab showed 275 profitable
    recipes instead of 794. The Crafting result is also recomputed as soon as one of its tables changes (craft_stamp).
  - No price history at all: craft_table no longer stops with "cannot convert float NaN to integer".
  - ONE SOLD/DAY: craft_table(sales=...) takes the Market table's best estimate (daily_est) for everything that is not gear, so Market, Buy targets, Crafting and Watch list show the same number. On Crafting
    ordinary items go up by about half (middle 1.50 to 1.62 in houses 110, 113, 119, 116), and "Days to sell" falls with it. Gear, profits and suggested batches are unchanged.
  - ONE WATCH LIST: the Market tab's box is the Watch list tab's list (wi, per house). The old address value watch=1,2,3 is moved to the open house's list once and dropped.
  - Watched gear shows its prices and sales (gear_daily, gear_now); it has no Buy target, so no stock-up price.
  - Every time on the page is US Eastern, the item charts included.
- v0.7.89 (Jan 2 2027) RIGHT NOW TAB, ONLY THE OPEN TAB IS WORKED OUT. No stored table changes.
  - New first tab "Right now" (rightnow.py): at most 10 rows each of buy, craft, disenchant for this hour.
    - Buy: at or under 'great', 0.5s to 1g a unit, worth = lower of med7_g and yesterday's price_day, after the cut; 15%+ to gain; not more than 50% under the median; units at most a quarter of daily_est.
      Test: analysis/2027-01-02-buy-now (71 to 81% of a top-10 list made money after 3 days; 1g and up not reliable, so left out).
    - Craft: profit_real > 0, sold_day >= 1 (or a vendor), batch = what still adds profit at sells_real, at most a quarter of a day's sales, 1 with a cooldown. Disenchant: the Disenchant tab at 15%.
  - Tabs are functions (@tab) drawn by draw_tabs(): with a Streamlit that has st.tabs(on_change=...) only the open one runs and it is kept in the page address (tab=...); older versions draw all, as before.
    hold() keeps the widget values of closed tabs. crafting() works the Crafting table and its settings out once per run for every tab that needs them. A new tab needs a TABS entry, a @tab function and, when
    it has settings, its key prefix in TAB_KEYS.
  - A house's tables are fetched at the same time (_paths). Measured on real data: first page with nothing stored 28 s before, 13 s now; a click 2 to 4 s before, 0.2 to 1.3 s now.
  - SEASON OF DISCOVERY: 274 recipes of that category come with Blizzard's recipe data; one of them makes an item ever listed in houses 110, 111, 113, 116, 119 in six weeks. The others are left out of every
    table unless "Show Season of Discovery recipes" is ticked (craft.seasonal_unseen). Judgment call: not proven that they cannot be made.
  - Buy targets: "Price now", "At target now" and a box for only those. Crafting and Buy targets: settings and filters folded, the explanation under the table.
  - Flips replayed on Forever (analysis/2027-01-02-flips): the track-record columns show that result (lib.FLIP_RECORD) until a house has a replay of its own; candidates with relist price at or under the
    usual price come first.
- v0.7.90 (Jan 2 2027) FOREVER'S RECIPES ONLY. No stored table changes.
  - The 287 recipes of the category SEASON OF DISCOVERY are left out of every table and list, the 13 enchants and tinkers among them too (craft.not_in_forever, replaces seasonal_unseen). The box that showed
    them is gone. Owner's decision: the app is about Forever's recipes.
  - Evidence (analysis/2027-01-02-forever-recipes): in all 12 houses, Nov 14 to Dec 31, none of their own scrolls and none of the items only they make was ever listed, against 680 scrolls and 1,475 items for
    the other 2,207 recipes. Correction to v0.7.89: the one that seemed listed (Greater Mystic Wand) is made by Forever's own recipe.
  - What Forever took over has an ordinary category and stays. A left-out recipe returns by itself when an item only it makes is listed in the house shown.
  - An item missing from the client's ItemSparse table proves nothing: 2,262 listed items are missing there.
  - Confidence label: measured why it does not move, and a label from each item's own record (analysis/2027-01-02-confidence).
- v0.7.91 (Jan 2 2027) CONFIDENCE FROM EACH ITEM'S OWN RECORD (trackrecord.py). The owner's decision.
  - A check each day: mean sold_day and price_day of 3 days against the 3 days after (2 of 3 days are enough; days under 12 usable hours do not count). Holds when sales stay within 1.5x and the price within
    1.2x. Score = (held/3 + 1) / (checks/3 + 3) over the last 45 days. High: 15+ checks and score 0.65+. Medium: 9+ checks and 0.40+. Low: the rest, too new included. Only items with sold_high_day of 20+.
  - New tables, written by the "Forever daily tables" job (tools/forever_confidence.py, a step of its own): engine/h<house>/confidence_record (one row per item) and confidence_days (one row per day: items per
    label, how many were graded and how many held). Worked out again from the last 150 day files each time; a label of a day uses only the days before it.
  - The app lays the record over the labels of the derive in load() (tables items and shelves), so Market, Flips and House flips show the same label. The derive still writes its own label: it shows until a
    house has a record, and for an item with under 24 hours of data.
  - Confidence tab: items per label over time, and how often each label held. The width of the ranges moved into a fold-out.
  - It measures how steady the numbers are, not whether the sales count is right.
