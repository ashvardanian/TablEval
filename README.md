# TablEval

![TablEval benchmarks thumbnail](https://github.com/ashvardanian/ashvardanian/raw/master/repositories/TablEval.jpg?raw=true)

__TablEval__ benchmarks analytics over billions of rows, from embedded query engines to GPUs: scans, filters, group-bys, joins and sorts.
It is the Rust successor to UDSB and a sibling of [RetriEval](https://github.com/ashvardanian/RetriEval), [CrudEval](https://github.com/ashvardanian/CrudEval) and [ServEval](https://github.com/ashvardanian/ServEval).
One shared runner drives embedded query engines, a hand-written Arrow baseline, database servers and GPU dataframes over the same Parquet parts.
Runs load the tables once, time every query cold and then hot, verify each answer, and write timings, resource usage and configuration to JSON.

## Quickstart

```sh
sudo apt-get install build-essential clang cmake pkg-config
cargo run --release --no-default-features --features generate --bin tabl-generate -- \
    --scale-factor 1 --output data/tpch-sf1
cargo run --release --bin tabl-eval-duckdb -- \
    --dataset data/tpch-sf1 --threads 1,8 --source loaded,parquet --output results/
uv run scripts/plot.py results/ --output plots/
```

DuckDB is the default Cargo feature.
Every other binary has its own `<engine>-backend` feature; engine code is compiled only when selected.
Server binaries require a running Docker daemon and pull a pinned image on first use.
They publish a random port on localhost, mount the dataset folder read-only, wait for a successful query, and remove their containers when the run ends.

```sh
cargo run --release --no-default-features --features datafusion-backend \
    --bin tabl-eval-datafusion -- --dataset data/taxi --rows 10M,100M,1G
cargo run --release --no-default-features --features clickhouse-backend \
    --bin tabl-eval-clickhouse -- --dataset data/clickbench-100m --source loaded,parquet
```

## Backends

| Backend                                   | Parallelism                 | Sources                 | Taxi  |   TPC-H   | ClickBench | Documents |
| :---------------------------------------- | :-------------------------- | :---------------------- | :---: | :-------: | :--------: | :-------: |
| `tabl-eval-duckdb`, DuckDB bundled        | `SET threads`               | loaded, parquet         |   ✓   |     ✓     |     ✓      |           |
| `tabl-eval-datafusion`, DataFusion 55     | `target_partitions`, Tokio  | loaded, parquet         |   ✓   |     ✓     |     ✓      |           |
| `tabl-eval-polars`, Polars 0.55 SQL       | `POLARS_MAX_THREADS`        | loaded, parquet         |   ✓   |    ✓ ¹    |    ✓ ¹     |           |
| `tabl-eval-sqlite`, SQLite bundled        | one thread                  | loaded                  |   ✓   |     ✓     |    ✓ ²     |           |
| `tabl-eval-arrow`, arrow-rs 60 by hand    | ForkUnion                   | loaded                  |   ✓   | Q1 and Q6 |            |           |
| `tabl-eval-ustore`, UStore NVMe documents | ForkUnion, gather lanes     | loaded, stored          |   ✓   | Q1 and Q6 |            |     ✓     |
| `tabl-eval-clickhouse`, ClickHouse 25.8   | `max_threads`               | loaded, parquet, stored |   ✓   |     ✓     |     ✓      |     ✓     |
| `tabl-eval-mongodb`, MongoDB 9.0          | client lanes per partition  | stored                  |       |           |            |     ✓     |
| `tabl-eval-postgres`, PostgreSQL 18.6     | parallel workers per gather | loaded                  |   ✓   |     ✓     |     ✓      |           |
| `tabl-eval-cudf`, cuDF through `cudf` 0.3 | one GPU                     | loaded                  |   ✓   | Q1 and Q6 |            |           |

> ¹ Queries Polars' SQL frontend cannot parse or plan are reported as `unsupported` rather than ported to its lazy API.
> ² SQLite has no `REGEXP_REPLACE` or `DATE_TRUNC`, so the ClickBench queries using them are reported as `unsupported`.

The table describes what each adapter attempts; every report lists the queries an engine could not run.
`loaded` ingests the parts into the engine's own storage before the queries: a DuckDB database file, DataFusion `MemTable`s, collected Polars frames, SQLite and PostgreSQL tables, ClickHouse MergeTree tables, decoded Arrow batches, UStore JSON documents, or cuDF device tables.
`parquet` registers views over the parts, so every query decodes them again.
`stored` opens the stores a load left in the `--data-dir` folders and loads nothing, for the documents suite.
Each engine keeps its own thread pool, sized by `--threads`; only the Arrow baseline and UStore split work themselves, evenly across a ForkUnion pool, through the same folds.
Polars sizes one global pool when it first runs, so `tabl-eval-polars` takes one `--threads` value per process.

Every engine runs as it ships, sized by its own rules against one budget: the cores of the process's affinity mask and the memory of its cgroup, which `--memory-limit` may narrow.
Run a comparison inside `systemd-run --scope -p MemoryMax=…` under `taskset -c …`, so every engine sees the same machine.
Server containers get the same cores and memory through `docker create --cpuset-cpus --memory --memory-swap`, and their reports read the applied limits back.
DuckDB applies its own 80% rule to the memory limit, ClickHouse and PostgreSQL keep their shipped memory settings inside their capped containers, and SQLite keeps its shipped page cache.

SQLite stores dates and timestamps as ISO text and rewrites three spellings of the shared SQL: date casts, `EXTRACT(YEAR …)` and `SUBSTRING(… FROM … FOR …)`.
ClickHouse runs with `join_use_nulls` on, the standard SQL semantics for outer joins, and reads the parts through its `file` table function.
Its query condition and file count caches are off, so hot runs recompute their answers, and loaded tables merge their parts with `OPTIMIZE TABLE … FINAL` before the queries.
PostgreSQL ingests through `COPY` into unlogged tables and keeps dynamic shared memory in `mmap`ed files, since parallel hash joins outgrow a container's 64 MB `/dev/shm`.
cuDF's group-by leaves out rows with null keys, where SQL keeps them as a group, so a dataset with null keys reports a mismatch there.
It loads decimals as `Float64`, as SQLite and PostgreSQL store them, and filters TPC-H dates by year and day of the year.
The `cudf` crate's C++ bridge builds against libcudf 26.04, and against 26.10 with fixes not yet released, which a `[patch.crates-io]` entry in `.cargo/config.toml` can point at.
Its build reads `CUDF_ROOT`, the libcudf prefix such as the `libcudf` folder of the `libcudf-cu13` wheel, and `CUDA_PATH`, and links Arrow from a `pyarrow` installed beside it.
The binary finds libcudf, RMM, KvikIO, nvCOMP, the RAPIDS logger and Arrow through `LD_LIBRARY_PATH`.

UStore lands every table as one ingest of JSON documents on its NVMe engine, decimals as their unscaled integers and dates and timestamps as the integers Arrow holds.
A query lists its table's keys, gathers only the columns it reads through `ustore_docs_gather`, and runs the Arrow baseline's folds over them; `--gather cpu`, the default, gathers on the host, `--gather gpu` on an `Executor::for_vram` executor, and `metadata` records which.
The engine reads past the page cache, so it may pin and cache the whole memory limit.
Host columns reach Arrow in place through the C data interface, while device columns cross to the host once, since the folds read host memory.
`--gather gpu` needs a UStore library built with device kernels, named by `USTORE_LIBRARY_DIR`, and fails without one rather than gathering on the host.
`--key-order` decides the order a gather reads its keys, and every report records it.
`spread`, the default, reads keys 256 documents apart, while `sorted` reads them as a scan lists them, which is what an application would pass.
The UStore engine reads each document alone, and neighbours in one flash page run at a tenth of the drive's rate, so `spread` works around that engine weakness rather than showing what an in-order caller gets.
On the 2026-11-06 TPC-H SF1 `q01` runs on an RTX 4060 Laptop, both verified against the pinned answers:

| Key order | GPU seconds | CPU seconds |
| :-------- | ----------: | ----------: |
| `sorted`  |         107 |         116 |
| `spread`  |          34 |          38 |

`--sample-rate` gathers a `docs_sample` draw instead of every key, as a separate measurement: it reports as `ustore-sampled` with its rate, skips digests, and writes under `results/sampled/`, which the plots do not read.

Every UStore query reads through one snapshot and prints the bytes Arrow took over in place and copied for each column.
A host gather splits the key windows across `--threads` lanes, each on an `Executor::for_nvme` with its share of the cores, and `--arena ring|per-call` keeps or frees each gather's arena once Arrow releases its columns.
Further `--data-dir` folders spread its files across drives.
`--ingest-during-queries` appends `lineitem` once more while `q06` gathers snapshot after snapshot, fails on any snapshot that holds no committed prefix, and writes under `results/ingest-during-queries/`.

A stored source runs ClickHouse and MongoDB natively from `--server`, with no container, over the folders a load left, so they inherit the cores and cgroup of the run.
ClickHouse runs one server over the first `--data-dir`, keeping that load's disks and users and putting its config and logs in a temporary folder, and further `--data-dir` folders select the first partitions.
`--document-column string` reads each partition's `doc String` table through `JSONExtract`, and `json` reads a native `JSON` column, whose tables `--source loaded` creates once from the first with `INSERT … SELECT` and `OPTIMIZE … FINAL`.
MongoDB runs one `mongod` per `--data-dir`, in normal mode, with one setting off stock: WiredTiger's cache takes half of one partition's share of the memory limit less 1 GB, since every server would otherwise size itself from the whole limit.
UStore opens each partition's NVMe manifest, or its RocksDB directory read-only, and splits `--threads` into gather lanes per partition.

## Queries

Names spell out what a query computes where no standard numbering exists.
The four Taxi queries are the classic billion-taxi-rides set that UDSB ran:

| UDSB    | Query                                   | Computes                                                                 |
| :------ | :-------------------------------------- | :----------------------------------------------------------------------- |
| Query 1 | `count-by-vendor`                       | Trips per vendor                                                         |
| Query 2 | `average-amount-by-passengers`          | Average fare per passenger count                                         |
| Query 3 | `count-by-passengers-and-year`          | Trips per passenger count and pickup year                                |
| Query 4 | `count-by-passengers-year-and-distance` | Trips per passenger count, year and whole mile, ranked by year and count |

The distance is floored, where UDSB rounded it.
Engines round halves differently: DuckDB, SQLite and DataFusion round 2.5 to 3, while PostgreSQL and others round it to the even 2, and taxi distances end in `.5` often enough to change the answer.
Every engine floors alike.

TPC-H runs its 22 queries, `q01` through `q22`, with the specification's validation parameters, as written in DuckDB's `tpch` extension.
ClickBench runs its 43 queries, `q00` through `q42`, in their PostgreSQL spelling.
`--queries q01,q06` selects and orders a subset.

The documents suite measures how fast JSON documents already stored turn into Arrow tables, one per partition, every partition at once.
Its queries are named by workload, keys and fields, where `f1` and `f3` read the collection's first one or three scalar fields and `all` every one:

| Query                  | Runs                                                                                          | Verified        |
| :--------------------- | :-------------------------------------------------------------------------------------------- | :-------------- |
| `keyed-gather-<N>-<F>` | the N keys of the draw, gathered with F fields, for F of `f1`, `f3` and `all`                 | rows and digest |
| `sample-gather-<N>-f3` | as many keys per partition as the draw holds there, drawn by the system itself, then gathered | rows            |
| `scan-<F>`             | every document with F fields, for F of `f1` and `f3`                                          | rows and digest |

Every row is the 16-byte key followed by its cells, so digests agree across systems.
List fields are left out of `all`, since a typed gather reads them as collisions.
UStore gathers through `docs_gather` and walks a docs cursor with values, MongoDB runs `find` with `$in` and a projection, `$sample` and a projected `find`, and ClickHouse selects with `WHERE key IN`, `ORDER BY rand() LIMIT` and a plain `SELECT`, all `FORMAT Arrow`.

## Datasets

The datasets and their download or generation recipes are in [`data/README.md`](data/README.md).

| Dataset    | Fact Table |    Rows | Other Tables | Source                                | Answers Pinned      |
| :--------- | :--------- | ------: | -----------: | :------------------------------------ | :------------------ |
| NYC Taxi   | `trips`    |   1.78G |            0 | TLC yellow trips, 2009–2024, 31 GB    | four-trip fixture   |
| TPC-H      | `lineitem` | 6M × SF |            7 | generated by `tabl-generate`          | at SF 0.01 and 1    |
| ClickBench | `hits`     |    100M |            0 | ClickBench's partitioned set, 14.7 GB | none, cross-checked |

`--rows 100M,1G` sweeps prefixes of the Taxi and ClickBench fact tables in whole parts.
TPC-H scales by folder, `data/tpch-sf10` or `data/tpch-sf100`, instead.

The documents suite reads USearchMolecules collections stored as JSON documents, partitioned by a hash of the key, one store per partition and drive.
Its dataset folder holds the key draws of one collection, `<N>.arrow` each, which `tabl-draw-keys` writes once from the partitions' key-sorted Arrow inputs with a fixed seed, so every system gathers the same keys.
Each draw records every partition's document count, which scans verify their rows against.

## Results

Each run reports a cold and several hot times per query, so tables built from them follow one methodology:

- `Device`: the cores or GPU a run used, like `128× Intel Xeon6` for physical cores or `148× NVIDIA SM103` for one B300.
- `Source`: `loaded` or `parquet`.
- `Load`: the wall time to ingest the fact table and the rest; `parquet` runs only register views.
- Per-query columns hold the fastest hot run, in seconds; TPC-H and ClickBench tables give the geometric mean over the queries every compared engine completed, and the count each engine left unsupported, instead of 22 or 43 columns.
- `Memory`: the peak client RSS plus the server container's peak memory.

Compare engines on the same dataset, row prefix, thread count and source, and only over queries that completed with matching answers.
Dated run notes, smaller checks included, live in [CHANGELOG.md](CHANGELOG.md).

### TPC-H

| Machine | Class | Engine | Device | Scale | Source | Load | Geomean | Unsupported | Memory | Date |
| :------ | :---- | :----- | :----- | ----: | :----- | ---: | ------: | ----------: | -----: | :--- |
| -       | -     | -      | -      |     - | -      |    - |       - |           - |      - | -    |

### ClickBench

| Machine | Class | Engine | Device | Rows | Source | Load | Geomean | Unsupported | Memory | Date |
| :------ | :---- | :----- | :----- | ---: | :----- | ---: | ------: | ----------: | -----: | :--- |
| -       | -     | -      | -      |    - | -      |    - |       - |           - |      - | -    |

### NYC Taxi

| Machine | Class | Engine | Device | Rows | Source | Load | Query 1 | Query 2 | Query 3 | Query 4 | Memory | Date |
| :------ | :---- | :----- | :----- | ---: | :----- | ---: | ------: | ------: | ------: | ------: | -----: | :--- |
| -       | -     | -      | -      |    - | -      |    - |       - |       - |       - |       - |      - | -    |

### Documents

Hot seconds per query over one USearchMolecules collection, every partition at once.

| Machine | Class | System | Documents | Partitions | `keyed-gather-10M-f1` | `sample-gather-10M-f3` | `scan-f1` | Memory | Date |
| :------ | :---- | :----- | --------: | ---------: | --------------------: | ---------------------: | --------: | -----: | :--- |
| -       | -     | -      |         - |          - |                     - |                      - |         - |      - | -    |

![The same five taxi trips stored row by row and column by column, where a group-by over vendor_id reads every field of every row in the row layout but only one contiguous column of small dictionary codes in the column layout](assets/rows-and-columns.svg)

## CLI Reference

Every binary takes the shared flags; the engine flags apply only to the binary named.
A value spelled `<…,...>` takes comma-separated values and runs one configuration per combination.
Each run prints every setting at the start, as `- Name: value` in the same grammar the flag reads.
A bad value prints `--flag="value" does not parse, expected …` and exits with status 1.
Every flag also reads `TABLEVAL_<FLAG>` as its default, upper-cased with dashes as underscores, so `--time-limit` reads `TABLEVAL_TIME_LIMIT`.

<details>
<summary>Shared by every <code>tabl-eval-*</code> binary</summary>

```text
tabl-eval-*
  --dataset <DIR>                       required
      Folder of <table>.part_NNN.parquet files, whose tables pick the suite, or of key draws for --suite documents.
  --suite <SUITE>                       picked by the dataset
      documents runs the documents suite; taxi, tpch and clickbench check what the dataset folder holds.
  --rows <N,...>                        all
      Fact-table prefixes in whole parts, with decimal K, M, G or T; a sweep.
  --threads <N,...>                     0
      Engine threads, 0 for every core in the affinity mask; a sweep.
  --source <SOURCE,...>                 loaded
      loaded ingests the parts first, parquet queries them in place, stored opens the stores in --data-dir; a sweep.
  --queries <NAME,...>                  the whole suite
      Query names, run in the order given.
  --repetitions <N>                     3
      Hot runs after each cold run, 0 for the cold run alone.
  --time-limit <DURATION>               none
      A cold run slower than this, like 60s, skips its hot runs; running queries are never interrupted.
  --verify <LEVEL>                      answers
      answers checks result digests, none skips them.
  --data-dir <DIR,...>                  data
      Parents of the engines' own storage, one folder per configuration, replaced on every run; the further ones
      mirror it for engines that spread their files, one per drive. With --source stored, the stores themselves.
  --output <DIR>                        results
      Directory for JSON reports.
  --memory-limit <SIZE>                 the cgroup's limit, else all RAM
      Memory the engine may use, page cache included; at most the cgroup's limit.
  --perf-counters                       off
      Record system-wide hardware counters per phase; Linux and the perf-counters feature only.
  --between-runs <POLICY>               keep
      keep, reopen or reopen-and-drop-caches before each query's cold run; dropping caches needs Linux and root
      or passwordless sudo.
```

</details>

<details>
<summary>Engine flags</summary>

```text
tabl-eval-ustore
  --gather <DEVICE>                     cpu
      cpu gathers on the host, gpu on the device --devices names.
  --devices <ORDINAL>                   0
      The GPU ordinal a gpu gather runs on, as UStore lists its devices.
  --key-order <ORDER>                   spread
      spread reads keys 256 documents apart, sorted reads them as listed.
  --engine <ENGINE>                     nvme
      nvme is UStore's own engine; ram, leveldb and rocksdb serve the same verbs through theirs.
  --sample-rate <FRACTION>              none
      Gather this share of the keys as a separate, labelled measurement.
  --arena <POLICY>                      ring
      ring keeps a gather's arena for a later one, per-call frees it.
  --ingest-during-queries               off
      Append lineitem once more while q06 gathers snapshot after snapshot.

tabl-eval-clickhouse, tabl-eval-postgres
  --startup-time-limit <DURATION>       120s
      Time limit for container start and readiness.

tabl-eval-clickhouse
  --server <PATH>                       clickhouse
      The ClickHouse binary a stored source runs natively.
  --document-column <COLUMN>            string
      string reads doc String through JSONExtract, json a native JSON column.

tabl-eval-mongodb
  --server <PATH>                       mongod
      The mongod binary each stored partition runs.
  --startup-time-limit <DURATION>       600s
      Time limit for every server's start.
```

</details>

<details>
<summary>Data tools</summary>

```text
tabl-generate
  --scale-factor <SCALE>                required
      TPC-H scale factor; 0.01 and 1 have pinned answers.
  --output <DIR>                        data/tpch-sf<SCALE>
      Destination folder.
  --threads <N>                         0
      Generator threads, 0 for every core in the affinity mask.

tabl-download
  --dataset <DATASET>                   required
      taxi or clickbench.
  --output <DIR>                        data/taxi or data/clickbench-100m
      Destination folder.
  --from <YYYY-MM>, --to <YYYY-MM>      2009-01, 2024-12
      Taxi months to fetch.
  --part-rows <N>                       10M
      Rows per Taxi part.
  --keep-raw                            off
      Keep the original files under raw/.

tabl-draw-keys
  --inputs <GLOB>                       required
      The partition folders, <collection>/p<partition> of key-sorted Arrow files.
  --counts <N,...>                      required
      Keys per draw, with decimal K, M, G or T.
  --output <DIR>                        required
      The documents dataset folder, one <N>.arrow per draw.
```

</details>

## Output Format

Reports are rewritten atomically after the load and after every query, one `<backend>-<config-hash>.json` per configuration.
They contain the machine with the run's budget of cores and memory, the dataset's tables with their parts, rows and bytes, the requested configuration, and the engine's metadata and applied settings.
The load phase records its status, wall time, fact-table rows per second, sampled client CPU, memory and I/O, the same for the server, and the engine's disk usage.
Servers are sampled through their container's cgroup v2 counters every 100 ms; where the host cannot reach the cgroup, as with Docker Desktop, a `docker stats` snapshot after the phase stands in.
Each query records its status, cold and hot seconds, result rows, digest, whether a pinned answer was checked, and the same resource figures over all its runs.
Every phase counts its page faults, and with the `count-allocations` feature its Rust heap allocations too, which routes every allocation through a counter.
The layout is schema version 2, which `scripts/plot.py` checks along with version 1.
`config.time_limit` is the `--time-limit` spelled as the flag takes it, like `60s`, and is absent when unset.
Statuses are `completed`, `unsupported`, `failed`, `timed-out` and `mismatch`; any `failed` or `mismatch` ends the run with a nonzero status after the remaining queries.

```sh
uv run scripts/plot.py results/ --output plots/ --baseline duckdb
```

The plotting script draws load throughput, per-query hot times, speedups over the baseline across `--rows`, and memory, as SVG in the same red palette as the diagrams here; see [`scripts/README.md`](scripts/README.md).

## Project Layout

```text
Cargo.toml                 Feature-gated backend binaries
src/bench.rs               Library root, CLI, sweeps, load and query phases
src/backend.rs             Backend contract, tables, sources
src/suite.rs               Query catalogs, dataset discovery, pinned answers
src/answer.rs              Canonical answers and digests
src/measure.rs             Process resource sampling
src/output.rs              Reports and atomic output
src/perf_counters.rs       Optional system-wide hardware counters
src/docker.rs              Owned container lifecycle
src/rows.rs                Parquet parts as rows for SQL ingest
src/folds.rs               Hand-written folds over Arrow batches
src/fixture.rs             Four-trip Taxi fixture for tests
src/<engine>.rs            One binary per engine
src/generate.rs            TPC-H generator
scripts/download.rs        Taxi and ClickBench downloader
scripts/draw_keys.rs       Key draws for the documents suite
scripts/plot.py            Report visualization
sql/                       Taxi and TPC-H queries, pinned TPC-H answers, ClickHouse JSON tables
```

Directory guides describe [source contracts](src/README.md), [datasets](data/README.md), [plotting and checks](scripts/README.md), [standalone server configurations](docker/README.md), and [the TPC-H queries' origin](sql/tpch/README.md).

## Benchmark Pitfalls

### Cold vs Hot

The cold run is the first execution after the load, not a cold machine.
It pays for planning, first-touch allocation and, for `parquet` sources, decoding the parts, but the load usually leaves them in the page cache.
`--between-runs reopen` closes and reopens the engine's storage before every cold run, and `reopen-and-drop-caches` also empties the host page cache, so reads reach the device; dropping caches affects the whole host and needs root.
DuckDB, SQLite and UStore reopen; the other engines run with `keep` alone.
Hot runs reuse whatever the engine caches, from decoded columns to compiled plans, so the gap between cold and hot measures the engine as much as the query.

![A tall cold-run bar stacked from page-cache misses, Parquet decode, plan compilation and query execution beside three shorter hot-run bars that pay only for execution](assets/cold-and-hot.svg)

### Load vs Query

`loaded` and `parquet` answer different questions: one pays to ingest once and then queries its own format, the other decodes Parquet every time.
An engine that loads slowly but queries fast wins only when the data is queried often enough, so compare load seconds and query seconds side by side.
Row stores such as SQLite and PostgreSQL ingest row by row through SQL, and their load time includes that conversion.

### Result Materialization

Every timed run ends with the full result on the client: Arrow batches, a frame, rows or a JSON body.
Large results, such as TPC-H Q16 at scale 100, therefore include transfer and decoding, especially for servers.
Reducing the result to its digest happens after the timer stops.

### Parallel Aggregation

Every group-by splits the input into morsels, aggregates each into a per-thread table and merges them.
Averages merge as sums and counts, never as averages of averages, which UDSB's batched runner got wrong.

![Eight morsels claimed by four threads, each counting into its own partial table, merged by key into one result, with averages merged as sum and count pairs](assets/partitioned-aggregation.svg)

### Global Thread Pools

Some engines size their pools once per process: Polars reads `POLARS_MAX_THREADS` at first use, and Tokio runtimes stay at the size they started with.
TablEval opens a fresh engine per configuration, but sweeps over `--threads` in one Polars process are rejected rather than silently ignored.

## Remaining Scope

The backend table above describes current support, not every engine considered.
Sirius, DuckDB's GPU extension over libcudf, waits until DuckDB publishes it as a loadable extension.
chDB, StarRocks, Doris, Velox through Gluten and Turso remain later candidates, with no adapters or placeholder binaries in this crate.

The following planned capabilities remain incomplete:

- Answers pinned for Taxi and ClickBench beyond agreement between engines.

## Development

The repository pins Rust 1.100.
CI runs `cargo clippy` and `cargo test` per feature group, and a manually dispatched workflow checks cuDF on a CUDA worker; the pre-commit hook runs rustfmt and Ruff where they are installed.
Every backend's tests load the four-trip Taxi fixture and, with the `generate` feature, TPC-H at scale 0.01 generated in-process, and check each query the backend supports against the pinned answers.
The Arrow baseline and the generator depend on ForkUnion 4, which a local `.cargo/config.toml` may point at a sibling checkout until it is published.
Arm the hooks once per clone with `git config core.hooksPath .githooks`.
Run `scripts/check-servers.sh` for the managed server checks.

## History

UDSB, the Unopinionated Data Science Benchmark, compared Python data-science packages with their multi-threaded and GPU drop-in replacements: NumPy against CuPy for matrices, NetworkX against cuGraph for graphs, and Pandas against Modin, cuDF, Dask and SQLite for tables.
TablEval keeps its tabular half, the four Taxi queries, and rebuilds it in Rust around engines rather than Python wrappers.
The matrix and graph benchmarks were dropped, so the suite stays about tables.
UDSB's published charts were measured on the Python implementation and are not results of this one.
