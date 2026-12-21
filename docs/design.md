# Design decisions

## 1. The unit of recovery is a day

The producer sends a date, a positive revision and a complete set of six station counts. The station set is fixed. A count must be an integer from 0 through 10,000. A missing station is different from zero rentals. The storage layer rejects the entire snapshot if these conditions fail.

SQLite keeps a manifest keyed by day and revision. Its digest covers the canonical, sorted station and count pairs. The fact table adds station to that key. A write transaction starts before reading the current revision, so independent SQLite writers serialize the decision.

| Incoming snapshot | Action | Reason |
| --- | --- | --- |
| First observation or higher revision | Insert a full version | Keep the prior facts available for audit |
| Same revision and same digest | Compare stored contents with source | A count alone cannot detect changed values |
| Same digest but damaged local data | Rebuild the affected day and revision atomically | Preserve unrelated days |
| Same revision with a different source digest | Reject | A correction needs its own revision |
| Older revision | Reject | A delayed message must not overwrite a newer state |

The manifest and its rows commit together. A test injects failure on the fourth insert and verifies that both tables are empty afterward. If the process fails immediately after a commit, the next attempt sees a complete snapshot and verifies it. The source and its revision semantics are trusted. A checksum cannot prove that a source measurement was correct.

The exercise intentionally modifies one stored value, repairs it, replays every day and then sends one corrected revision. There are 1,008 active station-days and 1,014 stored rows including that revision. The demo never inserts real rider records.

## 2. Compare forecasts at the time a decision is made

The example predicts a single day at a time. For a target day D, observations through D-2 are available. Each feature vector uses the last four matching weekdays, the seven-day mean ending at D-2, the value at D-7, the station, a weekend flag and station-by-weekend interactions. The generator's random weather effect remains unknown to both models.

The first 28 days supply history. Four expanding training windows test the last 28 days, seven days at a time. Every week the scaler and ridge regression are fitted on eligible training rows only. They stay fixed for the week. Each new day uses newly available readings. This simulates daily forecasts with weekly retraining. A simultaneous seven-day forecast would need an earlier shared information cutoff.

The reference forecast repeats demand from seven days ago. The candidate uses a fixed ridge penalty of 4 and clips negative predictions at zero. No hyperparameter search uses the test folds. A test removes all unavailable inputs and checks feature equality. A second test perturbs future labels and checks the first predictions.

## 3. Stop when a better average hides harm

- **MAE** equals the sum of absolute errors divided by the observation count. Its unit is rentals per station-day.
- **WAPE** equals 100 times total absolute error divided by total actual rentals. The overall value is computed from all observations together. A zero total makes it undefined.
- **Relative gain** equals 100 times the difference between baseline and candidate WAPE divided by baseline WAPE. An undefined gain or a perfect baseline leads to a hold.

To reach review, the candidate must improve overall WAPE by at least 5% relative and increase no station's MAE by more than one rental. These are illustrative policy choices. In a real fleet, the costs of understocking, unused bikes and rebalancing would inform the thresholds. A result eligible for review still needs a human decision.

In the fixed schedule experiment, the Port observation repeats exactly every seven days. All other observations stay unchanged. The baseline wins at Port while the candidate wins overall. A useful follow-up would test a hybrid forecast that routes regular stations to the simpler method. The routing rule must be selected from training history and verified on fresh dates.

## 4. Moving beyond a laptop

A cloud implementation could retain immutable source snapshots in object storage and use a transactional warehouse to commit each version with its manifest. A work queue could redeliver events after a timeout. A conditional write or database transaction would still be needed to serialize competing revisions. Object storage and the warehouse would need an explicit reconciliation process because they do not share a commit boundary.

For a real rollout, record event time and arrival time, record model and feature versions, reconcile against an expected source calendar, track freshness, and monitor both model errors and operational failures. Late observations require an as-of snapshot for every forecast origin. The local example checks gaps between observed endpoints, so a missing first or last day needs an external calendar.

## 5. One reproducible extension

Change the reporting delay from two to four days. Start by predicting which tests will fail. Adapt the training cutoff and feature test to the new availability rule, rerun both scenarios and explain any change in station errors. Keep the same reference forecast and seed. Record the experiment in a separate commit.
