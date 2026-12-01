# Source

`bench.rs` is the library root.
Each engine has one binary source file with its own typed command-line options and its `Backend` implementation.
The shared runner owns the sweep, the load and query phases, verification, measurement and reports.

## Responsibilities

The shared runner and its contracts live in:

- [`bench.rs`](bench.rs): `CommonArgs`, the sweep over rows, threads and sources, cold and hot runs, what happens between them, and count, duration and size parsing.
- [`backend.rs`](backend.rs): the `Backend` trait with its `reopen` for `--between-runs`, `Table`, `Source`, `Executed` and the `unsupported` error convention.
- [`suite.rs`](suite.rs): the Taxi, TPC-H and ClickBench query catalogs, dataset discovery from Parquet footers, row prefixes and pinned TPC-H answers, and the documents suite: its collections' scalar fields, its workloads, and the key draws every backend reads.
- [`answer.rs`](answer.rs): canonical result rows and their order-independent digest, plus the Arrow C Data Interface import other Arrow majors cross through.

Measurement and infrastructure are split into:

- [`measure.rs`](measure.rs): process CPU, memory and I/O, and a server container's through its cgroup, sampled every 100 ms.
- [`output.rs`](output.rs): reports, statuses, machine information with the run's budget of cores and memory, configuration hashes and atomic report writes.
- [`perf_counters.rs`](perf_counters.rs): optional system-wide Linux hardware counters per phase.
- [`docker.rs`](docker.rs): container lifecycle capped to the budget, the read-only dataset mount, readiness, the applied limits, the container's cgroup, and resource snapshots.
- [`rows.rs`](rows.rs): Parquet parts read back as typed rows for engines that ingest through SQL.
- [`folds.rs`](folds.rs): the hand-written Taxi, Q1 and Q6 folds over Arrow batches that the Arrow baseline and UStore share, in a ForkUnion pool.
- [`fixture.rs`](fixture.rs): the four-trip Taxi table and TPC-H at scale 0.01, with the answers every backend's tests check.
- [`tpch.rs`](tpch.rs): TPC-H tables written as Parquet parts, behind the `generate` feature.

Each backend has its own binary:

- Embedded engines: [`duckdb.rs`](duckdb.rs), [`datafusion.rs`](datafusion.rs), [`polars.rs`](polars.rs) and [`sqlite.rs`](sqlite.rs).
- The hand-written baseline: [`arrow.rs`](arrow.rs).
- Documents gathered into Arrow columns, on the host or a GPU: [`ustore.rs`](ustore.rs).
- Database servers: [`clickhouse.rs`](clickhouse.rs), [`postgres.rs`](postgres.rs) and, for the documents suite alone, [`mongodb.rs`](mongodb.rs).
- GPU: [`cudf.rs`](cudf.rs).

[`generate.rs`](generate.rs) builds `tabl-generate` for TPC-H, in parallel over `tpch.rs`, [`../scripts/download.rs`](../scripts/download.rs) builds `tabl-download` for Taxi and ClickBench, and [`../scripts/draw_keys.rs`](../scripts/draw_keys.rs) builds `tabl-draw-keys` for the documents suite.

## Vocabulary & Contracts

A `Backend` is opened once per configuration, with the run's own folder under `--data-dir`.
`load` receives every table with its parts already cut to the configuration's rows, and either ingests them, for `Source::Loaded`, or registers them in place, for `Source::Parquet`.
`run` executes one query, materializes its result inside the timed region, and only then fills the `Answer`.
`Executed` carries that engine time; parsing the result into the `Answer` is never timed.

`Source::Stored` loads nothing: `load` opens the stores already in the `--data-dir` folders, which the runner neither makes nor clears, one partition table each.
A documents query carries its workload, its key draw and its fields in `Query::documents`, and answers one batch per window, the 16-byte key first and the cells after, so `Answer::push_batches` digests every system alike.
The backend reads the draw before its timer starts and checks each partition's rows after it stops.

An error starting with `unsupported` marks a query or source the engine cannot express; the runner records it as `unsupported` and moves on.
Any other error is `failed`, and the run exits nonzero after finishing the remaining queries.
A query whose rows differ from the pinned answer, or whose hot runs disagree with its cold run, is `mismatch`.

`Answer` reduces rows to one hash each and the result to the hash of the sorted row hashes, so row order never matters.
Numbers of every type round to eight significant digits and print as integers when integral; strings that read as numbers take the same path, and timestamps drop the `T` and trailing fractional zeros.
That lets a `COUNT(*)` returned as `BIGINT`, `DOUBLE` or `DECIMAL`, and a sum accumulated in a different order, match.
Against a pinned answer with Q01's `avg_qty`, `avg_price` and `avg_disc`, the first run compares cell by cell instead, pairing rows by their other cells, and those averages match as TPC-H validates averages: within 1% of the pinned value after rounding both to the nearest 1/100th.
That way an engine averaging decimals at a fixed scale matches too, while every digest keeps eight significant digits.

DuckDB, the Arrow baseline and the shared code use Arrow 60; DataFusion pins Arrow 59.
Its batches move into Arrow 60 through the C Data Interface, zero-copy, so one Arrow reader fills every `Answer`.
Polars, SQLite, PostgreSQL, ClickHouse and cuDF fill it from their own value types.

## Tests

Each backend's `taxi_fixture` test writes the four-trip table, loads it from every source the backend accepts, and checks the four Taxi answers.
With the `generate` feature, its `tpch_answers` test generates TPC-H at scale 0.01 the same way and checks every query the backend supports against the pinned answers, listing all failures and mismatches at once.
The server tests are `#[ignore]`d, since they need Docker, and `scripts/check-servers.sh` runs them; the cuDF tests and UStore's `#[ignore]`d `taxi_fixture_on_device` need a CUDA device.
`answer.rs` pins the canonicalization: numbers across types and rounding, timestamps, row order, and nulls apart from the text `null`.
`sqlite.rs` pins its dialect rewrites, and `suite.rs` parses a pinned TPC-H answer, repeats a key draw, and digests documents alike across Arrow types and row orders.
`clickhouse.rs` pins the documents statements it sends.
