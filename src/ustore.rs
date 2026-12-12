//! UStore's NVMe engine, with one collection of JSON documents per table gathered into Arrow columns per query.
//!
//! The load prints every Parquet row as one document, decimals as their unscaled integers and dates and timestamps as
//! the integers Arrow holds, and lands each table as one ingest. A query lists its table's keys, gathers only the
//! columns it reads, and runs the folds of `folds.rs` over them, so exact runs verify like any other engine's.
//!
//! `--gather cpu` hands the gathered columns to Arrow in place, their releases sharing the arena they lie in.
//! `--gather gpu` gathers on an `Executor::for_vram` executor, whose columns stay in device memory the host folds cannot
//! read, so they cross to the host once through the CUDA driver. It fails when the device has none of the library's
//! kernels, as every gather would otherwise run on the host and report as a GPU run.
//!
//! `--sample-rate` gathers a `docs_sample` draw instead of every key. Its rows are not the table's, so it reports as
//! `ustore-sampled` beside its rate, skips digests, and writes under `sampled/`, away from what `plot.py` compares.
//!
//! Every query reads through one snapshot. A host gather from the NVMe engine splits its key windows across `--threads`
//! lanes, each with an `Executor::for_nvme` on its share of the cores, arenas of its own and a snapshot that must read
//! at the listing's stamp, since a snapshot serves one thread at a time. The engine may pin and cache the whole memory
//! limit, as it reads past the page cache. `--arena ring` hands an arena back once Arrow releases every column lying in
//! it. `--ingest-during-queries` appends `lineitem` once more while `q06` gathers snapshot after snapshot on one lane,
//! failing the query on a snapshot holding no committed prefix. Every query prints the bytes Arrow took over in place
//! and copied for each column.
//!
//! ## Build and run
//!
//! ```sh
//! cargo run --release --no-default-features --features ustore-backend --bin tabl-eval-ustore -- \
//!     --dataset data/tpch-sf1 --gather cpu
//! ```
//!
//! `--suite documents --source stored` opens the stores a load left, one database per partition in each `--data-dir`:
//! the one `*.ustore.json` manifest there on NVMe, the directory read-only on RocksDB. Each partition gathers on
//! `--threads` divided by the partitions lanes, as the tables do. A keyed gather splits the draw's keys into one window
//! per lane, a sample draws through `docs_sample` and then gathers the same way, and a scan walks a docs cursor with
//! values per lane, between bounds taken from the draw's sorted keys, decoding every document's fields with Arrow's
//! JSON reader.
//!
//! The crate's own CMake build carries no device kernels: `--gather gpu` needs `USTORE_LIBRARY_DIR` to name the `lib/`
//! of a UStore prefix configured with `USTORE_CUDA_ARCH`.

use std::{
    alloc::System,
    collections::{hash_map::Entry, BTreeMap, HashMap},
    ffi::{c_int, c_void, CStr},
    fs::File,
    io::Write,
    mem::{size_of, transmute},
    path::{Path, PathBuf},
    ptr::{null, null_mut},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex, PoisonError,
    },
    time::{Duration, Instant},
};

use arrow::{
    array::{
        make_array, Array, ArrayData, ArrayRef, AsArray, FixedSizeBinaryArray, RecordBatch, RecordBatchIterator,
        StringArray,
    },
    buffer::{Buffer, MutableBuffer, OffsetBuffer},
    compute::cast,
    datatypes::{DataType, Date32Type, Decimal128Type, Field, Float64Type, Int64Type, Schema, SchemaRef},
    error::ArrowError,
    ffi::{from_ffi_and_data_type, FFI_ArrowArray},
    ffi_stream::FFI_ArrowArrayStream,
};
use clap::Parser;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use serde_json::{json, Value};
use ustore::{
    arrow::ArrowDeviceArray, gpu_devices, Arena, ArrowArray, ArrowArrayStream, Binary, CollectionID, Column,
    DataDirectory, Database, DocsCursorConfig, DocsVerbs, DocumentEntry, Durability, Engine, Executor, GPUDevice,
    GPUVendor, Gds, IOOptions, IngestOrder, Json, Key, KeyRange, LevelDBOptions, Modality, Modification, NVMEOptions,
    NVMEViewOptions, On, RAMOptions, RocksDBOptions, ScanDirection, Snapshot, StringsVerbs, Text,
};

use tableval::{
    backend::directory_bytes,
    folds::Folds,
    output, run,
    suite::{self, fields_schema, keyed_batch, partition_of, DocumentField, Draw, Workload},
    unsupported, Answer, Backend, CommonArgs, Configuration, Executed, Query, Result, Source, Suite, Table, Verify,
};

/// Rows of one ingested batch and of one gather; each gather holds its columns in an arena of its own.
const BATCH_ROWS: usize = 64 * 1024;

/// Where documents become columns.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
enum Gather {
    Cpu,
    Gpu,
}

/// In what order a gather reads its keys.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
enum KeyOrder {
    /// A workaround for the engine reading neighbours one by one, which a caller must choose.
    #[default]
    Spread,
    /// The order a scan lists them, which an application would pass.
    Sorted,
}

/// What becomes of a gather's arena once Arrow releases every column lying in it.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
enum Arenas {
    /// Freed, so every gather makes a new one.
    PerCall,
    /// Kept for a later gather.
    #[default]
    Ring,
}

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    common: CommonArgs,
    /// cpu gathers on the host, gpu on the device --devices names.
    #[arg(long, env = "TABLEVAL_GATHER", value_enum, default_value = "cpu")]
    gather: Gather,
    /// The GPU ordinal a gpu gather runs on, as UStore lists its devices.
    #[arg(long, env = "TABLEVAL_DEVICES", value_delimiter = ',', default_value = "0")]
    devices: Vec<usize>,
    /// spread reads keys READ_STRIDE documents apart, sorted reads them as listed, which the engine serves far slower.
    #[arg(long, env = "TABLEVAL_KEY_ORDER", value_enum, default_value_t)]
    key_order: KeyOrder,
    /// nvme is UStore's own engine; ram, leveldb and rocksdb serve the same documents and verbs through theirs.
    #[arg(long, env = "TABLEVAL_ENGINE", default_value = "nvme", value_parser = |text: &str| text.parse::<Engine>())]
    engine: Engine,
    /// Gather this share of the keys, a fraction over zero and at most one, as a labelled measurement apart from exact
    /// runs; digests are skipped, and reports land in a `sampled` folder under --output.
    #[arg(long, env = "TABLEVAL_SAMPLE_RATE", value_parser = parse_sample_rate)]
    sample_rate: Option<f64>,
    /// ring keeps a gather's arena for a later one once Arrow released its columns, per-call frees it.
    #[arg(long, env = "TABLEVAL_ARENA", value_enum, default_value_t)]
    arena: Arenas,
    /// Append lineitem once more while q06 gathers snapshot after snapshot, each of which must hold a committed
    /// prefix; digests are skipped, and reports land in an `ingest-during-queries` folder under --output.
    #[arg(long, env = "TABLEVAL_INGEST_DURING_QUERIES", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new())]
    ingest_during_queries: bool,
}

/// How the backend stores and gathers, as the command line sets it and every report records it.
#[derive(Clone, Copy, serde::Serialize)]
struct Settings {
    gather: Gather,
    device: usize,
    sample_rate: Option<f64>,
    key_order: KeyOrder,
    #[serde(serialize_with = "spell_engine")]
    engine: Engine,
    arena: Arenas,
    ingest_during_queries: bool,
}

fn spell_engine<S: serde::Serializer>(engine: &Engine, serializer: S) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_str(engine)
}

fn parse_sample_rate(text: &str) -> Result<f64> {
    text.parse::<f64>()
        .ok()
        .filter(|rate| *rate > 0.0 && *rate <= 1.0)
        .ok_or_else(|| "expected a fraction over zero and at most one".into())
}

type SetCurrentContext = unsafe extern "C" fn(*mut c_void) -> c_int;
type CopyToHost = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;

/// The CUDA driver calls that bring device memory to the host, which no C verb of the library offers.
struct Driver {
    set_current_context: SetCurrentContext,
    copy_to_host: CopyToHost,
    context: *mut c_void,
}

impl Driver {
    /// Resolves the driver the library already loaded, and the primary context of CUDA device `ordinal`.
    fn open(ordinal: u32) -> Result<Self> {
        // SAFETY: the driver's ABI fixes each symbol's signature, and the library initialized the driver.
        unsafe {
            let library = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW);
            let symbol = |name: &CStr| match libc::dlsym(library, name.as_ptr()) {
                symbol if symbol.is_null() => Err(format!("the CUDA driver lacks {name:?}")),
                symbol => Ok(symbol),
            };
            let get_device: unsafe extern "C" fn(*mut c_int, c_int) -> c_int = transmute(symbol(c"cuDeviceGet")?);
            let retain_context: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int =
                transmute(symbol(c"cuDevicePrimaryCtxRetain")?);
            let (mut device, mut context) = (0, null_mut());
            if get_device(&mut device, ordinal as c_int) != 0 || retain_context(&mut context, device) != 0 {
                return Err(format!("the CUDA driver refused device {ordinal}"));
            }
            Ok(Self {
                set_current_context: transmute::<*mut c_void, SetCurrentContext>(symbol(c"cuCtxSetCurrent")?),
                copy_to_host: transmute::<*mut c_void, CopyToHost>(symbol(c"cuMemcpyDtoH_v2")?),
                context,
            })
        }
    }

    fn download(&self, source: *const u8, bytes: usize) -> Result<Buffer> {
        let mut buffer = MutableBuffer::new(bytes);
        if bytes != 0 {
            // SAFETY: the buffer holds `bytes`, and an exported column names at least as many on the device.
            let status = unsafe { (self.copy_to_host)(buffer.as_mut_ptr().cast(), source as u64, bytes) };
            if status != 0 {
                return Err(format!("the CUDA driver refused a copy with status {status}"));
            }
        }
        // SAFETY: the copy wrote every byte.
        unsafe { buffer.set_len(bytes) };
        Ok(buffer.into())
    }

    /// Copies an exported device column to the host as `data_type`.
    fn column(&self, array: &ArrowArray, data_type: &DataType) -> Result<ArrayRef> {
        // SAFETY: the context outlives the process, and this thread may hold another device's.
        if unsafe { (self.set_current_context)(self.context) } != 0 {
            return Err("the CUDA driver refused the device's context".into());
        }
        let rows = array.length as usize;
        // SAFETY: the host holds the array of buffer addresses, with one entry per buffer of the column's layout.
        let buffer = |index: usize| unsafe { (*array.buffers.add(index)).cast::<u8>() };
        let validity = self.download(buffer(0), rows.div_ceil(8))?;
        let builder = ArrayData::builder(data_type.clone())
            .len(rows)
            .null_bit_buffer(Some(validity));
        let builder = match data_type.primitive_width() {
            Some(width) => builder.add_buffer(self.download(buffer(1), rows * width)?),
            None => {
                let offsets = self.download(buffer(1), (rows + 1) * size_of::<i32>())?;
                let bytes = offsets.typed_data::<i32>()[rows] as usize;
                builder.add_buffer(offsets).add_buffer(self.download(buffer(2), bytes)?)
            }
        };
        // SAFETY: the buffers are the layout of `data_type`, which the gather converted every cell into.
        Ok(make_array(unsafe { builder.build_unchecked() }))
    }
}

/// One loaded table: its collection, its Parquet schema, its rows and the parts they came from.
struct Stored {
    collection: CollectionID,
    schema: SchemaRef,
    rows: u64,
    table: Table,
}

/// Documents apart that one gather reads neighbours, so a ring of reads spans megabytes rather than one flash page.
const READ_STRIDE: usize = 256;

/// `keys` in the order a gather reads them: neighbours share a page, and a full ring of reads of one page runs at a tenth
/// of the drive's rate.
fn spread(keys: &[Key]) -> Vec<Key> {
    (0..READ_STRIDE)
        .flat_map(|first| keys.iter().skip(first).step_by(READ_STRIDE).copied())
        .collect()
}

/// One gather: the fields as the documents convert them, and the Arrow schema those columns land in.
struct Requested {
    columns: Vec<Column<'static>>,
    schema: SchemaRef,
}

impl Requested {
    fn of(names: &[&str], declared: &Schema) -> Result<Self> {
        let mut columns = Vec::with_capacity(names.len());
        let mut fields = Vec::with_capacity(names.len());
        for &name in names {
            let data_type = declared.field_with_name(name).map_err(|e| e.to_string())?.data_type();
            let (column, data_type) = match data_type {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                    (Column::new::<Binary>(name.to_owned()), DataType::Utf8)
                }
                DataType::Int16 => (Column::new::<i16>(name.to_owned()), DataType::Int16),
                DataType::Int32 | DataType::Date32 => (Column::new::<i32>(name.to_owned()), data_type.clone()),
                DataType::Int64 | DataType::Timestamp(_, _) => (Column::new::<i64>(name.to_owned()), data_type.clone()),
                DataType::Decimal128(_, _) => (Column::new::<i64>(name.to_owned()), DataType::Int64),
                DataType::Float64 => (Column::new::<f64>(name.to_owned()), DataType::Float64),
                DataType::Boolean => (Column::new::<bool>(name.to_owned()), DataType::Boolean),
                other => return Err(unsupported(&format!("no gather into {other}"))),
            };
            columns.push(column);
            fields.push(Field::new(name, data_type, true));
        }
        Ok(Self {
            columns,
            schema: Arc::new(Schema::new(fields)),
        })
    }
}

/// Arenas whose columns were all released, kept for later gathers, or freed at once under `--arena per-call`.
///
/// Every arena is made without an executor on host pages, so it lives until freed, and the columns Arrow takes over
/// may outlive the lane whose executor filled them.
struct ArenaRing {
    kept: Option<Mutex<Vec<Arena<'static>>>>,
}

impl ArenaRing {
    fn new(arenas: Arenas) -> Self {
        Self {
            kept: (arenas == Arenas::Ring).then(Mutex::default),
        }
    }

    /// A kept arena, or a new one on host pages.
    fn take_or_new(&self) -> Result<Arena<'static>> {
        let kept = self
            .kept
            .as_ref()
            .and_then(|kept| kept.lock().unwrap_or_else(PoisonError::into_inner).pop());
        match kept {
            Some(arena) => Ok(arena),
            None => Arena::new().map_err(|e| e.to_string()),
        }
    }

    fn put(&self, arena: Arena<'static>) {
        if let Some(kept) = &self.kept {
            kept.lock().unwrap_or_else(PoisonError::into_inner).push(arena);
        }
    }
}

/// The arena one gather's columns lie in, which the release of the last of them hands back to its ring.
struct HeldArena {
    arena: Option<Arena<'static>>,
    ring: Arc<ArenaRing>,
}

impl Drop for HeldArena {
    fn drop(&mut self) {
        if let Some(arena) = self.arena.take() {
            self.ring.put(arena);
        }
    }
}

/// One gather lane: the ring its arenas come back to, and the executor its calls run on, or none for the calling
/// thread.
struct Lane {
    ring: Arc<ArenaRing>,
    executor: Option<Executor>,
}

/// Bytes of one column that Arrow took over where the export left them, and bytes it copied.
#[derive(Clone, Copy, Default)]
struct ImportedBytes {
    in_place: u64,
    copied: u64,
}

impl ImportedBytes {
    /// Compares every buffer of `data` with the address the export gave it; a validity bitmap Arrow dropped for
    /// holding no nulls counts as neither.
    fn add(&mut self, data: &ArrayData, exported: &[*const u8]) {
        let validity = data.nulls().map(|nulls| nulls.buffer());
        let buffers = std::iter::once(validity).chain(data.buffers().iter().map(Some));
        for (buffer, &address) in buffers.zip(exported) {
            let Some(buffer) = buffer else { continue };
            match buffer.as_ptr() == address {
                true => self.in_place += buffer.len() as u64,
                false => self.copied += buffer.len() as u64,
            }
        }
    }
}

/// The rows a snapshot of an appended table holds, and the order-free digest of their keys and gathered columns.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Prefix {
    rows: u64,
    digest: u64,
}

/// The finalizer of SplitMix64, spreading every input bit over the output.
fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// The integer a gathered or Parquet cell of a `q06` column holds: a date's days, or a decimal's unscaled value.
fn integer_cell(column: &ArrayRef, row: usize) -> i64 {
    match column.data_type() {
        DataType::Date32 => column.as_primitive::<Date32Type>().value(row).into(),
        DataType::Decimal128(_, _) => column.as_primitive::<Decimal128Type>().value(row) as i64,
        _ => column.as_primitive::<Int64Type>().value(row),
    }
}

/// The sum of a hash of every key with its row of `columns`, so the digest of appended batches adds up to theirs.
fn rows_digest(keys: &[Key], columns: &[ArrayRef]) -> u64 {
    keys.iter().enumerate().fold(0u64, |digest, (row, key)| {
        let key = u128::from_le_bytes(key.0 .0);
        let hash = columns
            .iter()
            .fold(mix(key as u64 ^ (key >> 64) as u64), |hash, column| {
                mix(hash ^ integer_cell(column, row) as u64)
            });
        digest.wrapping_add(hash)
    })
}

/// What every gather of one query shares.
struct Gathering<'requested> {
    collection: CollectionID,
    requested: &'requested Requested,
    /// Whether rows add to the digest of the prefix gathered, which only `--ingest-during-queries` reads.
    digests: bool,
}

/// What one query gathered: its batches tagged with their window, the prefix they hold, and the bytes Arrow took
/// for each column.
struct Gathered {
    batches: Vec<(usize, RecordBatch)>,
    seen: Prefix,
    imported: Vec<ImportedBytes>,
}

impl Gathered {
    fn new(columns: usize) -> Self {
        Self {
            batches: Vec::new(),
            seen: Prefix::default(),
            imported: vec![ImportedBytes::default(); columns],
        }
    }

    fn merge(&mut self, other: Self) {
        self.batches.extend(other.batches);
        self.seen.rows += other.seen.rows;
        self.seen.digest = self.seen.digest.wrapping_add(other.seen.digest);
        for (bytes, theirs) in self.imported.iter_mut().zip(other.imported) {
            bytes.in_place += theirs.in_place;
            bytes.copied += theirs.copied;
        }
    }

    /// The batches in the order their windows were listed.
    fn into_batches(mut self) -> Vec<RecordBatch> {
        self.batches.sort_unstable_by_key(|(window, _)| *window);
        self.batches.into_iter().map(|(_, batch)| batch).collect()
    }
}

/// The bytes Arrow took over in place and copied for each column of one query, as one indented line.
fn spell_imported(requested: &Requested, imported: &[ImportedBytes]) -> String {
    let columns: Vec<String> = requested
        .schema
        .fields()
        .iter()
        .zip(imported)
        .map(|(field, bytes)| format!("{} {}/{}", field.name(), bytes.in_place, bytes.copied))
        .collect();
    format!("  bytes in place/copied into Arrow: {}", columns.join(", "))
}

/// What a host column's release frees after the library's own: its share of the arena its buffers lie in.
struct HeldColumn {
    release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    private_data: *mut c_void,
    arena: Arc<Mutex<HeldArena>>,
}

unsafe extern "C" fn release_held_column(array: *mut ArrowArray) {
    let held = Box::from_raw((*array).private_data.cast::<HeldColumn>());
    (*array).release = held.release;
    (*array).private_data = held.private_data;
    if let Some(release) = held.release {
        release(array);
    }
    drop(held.arena);
}

/// The table a hand-written query reads and the columns its fold touches.
fn columns_of(query: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match query {
        "count-by-vendor" => ("trips", &["vendor_id"]),
        "average-amount-by-passengers" => ("trips", &["passenger_count", "total_amount"]),
        "count-by-passengers-and-year" => ("trips", &["passenger_count", "pickup_at"]),
        "count-by-passengers-year-and-distance" => ("trips", &["passenger_count", "pickup_at", "trip_distance"]),
        "q01" => (
            "lineitem",
            &[
                "l_shipdate",
                "l_returnflag",
                "l_linestatus",
                "l_quantity",
                "l_extendedprice",
                "l_discount",
                "l_tax",
            ],
        ),
        "q06" => (
            "lineitem",
            &["l_shipdate", "l_quantity", "l_extendedprice", "l_discount"],
        ),
        _ => return None,
    })
}

/// The `key` and `value` columns of `batch`: keys counting from `first_key`, and every row printed as one document.
fn documents(batch: &RecordBatch, first_key: u64) -> std::result::Result<RecordBatch, ArrowError> {
    let schema = batch.schema();
    let mut names = Vec::with_capacity(batch.num_columns());
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (field, column) in schema.fields().iter().zip(batch.columns()) {
        names.push(format!("{}:", json!(field.name())));
        columns.push(match column.data_type() {
            DataType::Decimal128(_, _) => column.clone(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => cast(column, &DataType::Utf8)?,
            data_type if data_type.is_floating() => cast(column, &DataType::Float64)?,
            _ => cast(column, &DataType::Int64)?,
        });
    }
    let mut text = Vec::new();
    let mut offsets = Vec::with_capacity(batch.num_rows() + 1);
    offsets.push(0);
    for row in 0..batch.num_rows() {
        text.push(b'{');
        for (name, column) in names.iter().zip(&columns) {
            if column.is_null(row) {
                continue;
            }
            text.extend_from_slice(name.as_bytes());
            match column.data_type() {
                DataType::Decimal128(_, _) => write!(text, "{}", column.as_primitive::<Decimal128Type>().value(row))?,
                DataType::Float64 => write!(text, "{}", column.as_primitive::<Float64Type>().value(row))?,
                DataType::Utf8 => serde_json::to_writer(&mut text, column.as_string::<i32>().value(row))
                    .map_err(|e| ArrowError::JsonError(e.to_string()))?,
                _ => write!(text, "{}", column.as_primitive::<Int64Type>().value(row))?,
            }
            text.push(b',');
        }
        if text.last() == Some(&b',') {
            text.pop();
        }
        text.push(b'}');
        offsets.push(text.len() as i32);
    }
    let keys: Vec<u8> = (first_key..first_key + batch.num_rows() as u64)
        .flat_map(|key| Key::from(key).0 .0)
        .collect();
    let keys = FixedSizeBinaryArray::try_new(16, Buffer::from_vec(keys), None)?;
    let values = StringArray::try_new(OffsetBuffer::new(offsets.into()), Buffer::from_vec(text), None)?;
    RecordBatch::try_new(documents_schema(), vec![Arc::new(keys), Arc::new(values)])
}

fn documents_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("key", DataType::FixedSizeBinary(16), false),
        Field::new("value", DataType::Utf8, false),
    ]))
}

/// The rows of `table` as Parquet batches, its parts in order.
fn parquet_batches(table: &Table) -> Result<impl Iterator<Item = std::result::Result<RecordBatch, ArrowError>>> {
    let readers = table
        .parts
        .iter()
        .map(|part| {
            let file = File::open(part).map_err(|e| format!("{}: {e}", part.display()))?;
            ParquetRecordBatchReaderBuilder::try_new(file)
                .and_then(|builder| builder.with_batch_size(BATCH_ROWS).build())
                .map_err(|e| format!("{}: {e}", part.display()))
        })
        .collect::<Result<Vec<ParquetRecordBatchReader>>>()?;
    Ok(readers.into_iter().flatten())
}

/// The parts of `table` as batches of documents, keyed in ascending order from zero.
fn document_batches(table: &Table) -> Result<impl Iterator<Item = std::result::Result<RecordBatch, ArrowError>>> {
    let mut next_key = 0;
    Ok(parquet_batches(table)?.map(move |batch| {
        let batch = batch?;
        let printed = documents(&batch, next_key)?;
        next_key += batch.num_rows() as u64;
        Ok(printed)
    }))
}

/// Batches of documents as one stream, which an ingest takes over.
fn stream_of(
    batches: impl Iterator<Item = std::result::Result<RecordBatch, ArrowError>> + Send + 'static,
) -> ArrowArrayStream {
    let mut stream = ArrowArrayStream::empty();
    let reader = RecordBatchIterator::new(batches, documents_schema());
    // SAFETY: both types are `struct ArrowArrayStream`, and an empty stream holds nothing to overwrite.
    unsafe {
        (&raw mut stream)
            .cast::<FFI_ArrowArrayStream>()
            .write(FFI_ArrowArrayStream::new(Box::new(reader)))
    };
    stream
}

fn table_schema(table: &Table) -> Result<SchemaRef> {
    let part = table
        .parts
        .first()
        .ok_or_else(|| format!("{} has no parts", table.name))?;
    let file = File::open(part).map_err(|e| format!("{}: {e}", part.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| e.to_string())?;
    Ok(builder.schema().clone())
}

struct UstoreBackend {
    // Declared first, so the lanes and their arenas go before the database, which closes before its opening executor.
    lanes: Vec<Lane>,
    listings: ArenaRing,
    database: Option<Database>,
    /// The executor the database opens on when lanes share its I/O channels.
    opening: Option<Executor>,
    /// Executor threads of each lane, zero when the one lane gathers on the calling thread or a device.
    lane_threads: usize,
    device: Option<(Driver, GPUDevice)>,
    folds: Folds,
    tables: HashMap<String, Stored>,
    settings: Settings,
    path: PathBuf,
    /// Data directories after the manifest's own, each on a drive of its own.
    further: Vec<PathBuf>,
}

/// The database whose manifest lies in `path`, spreading its files over `further`, opened on `opening` or the calling
/// thread.
fn open_database(engine: Engine, path: &Path, further: &[PathBuf], opening: Option<&Executor>) -> Result<Database> {
    let manifest = path.join("tableval.ustore.json");
    let manifest = manifest.to_str().ok_or("the data directory is not UTF-8")?;
    let directory = path.to_str().ok_or("the data directory is not UTF-8")?;
    let data_directories = further
        .iter()
        .map(|folder| folder.to_str().map(|path| DataDirectory { path, max_bytes: 0 }))
        .collect::<Option<Vec<_>>>()
        .ok_or("a data directory is not UTF-8")?;
    match engine {
        Engine::NVME => Database::open_nvme(&NVMEOptions {
            data_directories: &data_directories,
            executor: opening,
            memory_limit: output::budget().memory_limit,
            ..NVMEOptions::at(manifest)
        }),
        Engine::RocksDB => Database::open_rocksdb(&RocksDBOptions {
            data_directories: &data_directories,
            ..RocksDBOptions::at(directory)
        }),
        Engine::RAM | Engine::LevelDB if !further.is_empty() => {
            return Err(format!("--engine {engine} keeps its files in one data directory"));
        }
        Engine::RAM => Database::open_ram(directory, &RAMOptions::default()),
        Engine::LevelDB => Database::open_leveldb(&LevelDBOptions::at(directory)),
    }
    .map_err(|e| e.to_string())
}

impl UstoreBackend {
    fn open(configuration: &Configuration, path: &Path, further: Vec<PathBuf>, settings: Settings) -> Result<Self> {
        if matches!(settings.engine, Engine::RocksDB | Engine::LevelDB) && settings.gather == Gather::Gpu {
            return Err(format!(
                "--gather gpu needs --engine nvme or ram, as {} gathers on the host alone",
                settings.engine
            ));
        }
        if settings.ingest_during_queries && (settings.engine != Engine::NVME || settings.sample_rate.is_some()) {
            return Err("--ingest-during-queries needs --engine nvme and no --sample-rate".into());
        }
        // Each lane pins a snapshot of its own, so an ingest racing the gathers keeps to one.
        let lanes_count = match settings.engine == Engine::NVME && !settings.ingest_during_queries {
            true => configuration.threads.get(),
            false => 1,
        };
        let ring = || Arc::new(ArenaRing::new(settings.arena));
        let (lanes, lane_threads, device, opening) = match settings.gather {
            Gather::Gpu => {
                let device = gpu_devices()
                    .map_err(|e| e.to_string())?
                    .into_iter()
                    .find(|device| device.ordinal == settings.device)
                    .ok_or("--devices names no device")?;
                if device.vendor != GPUVendor::Nvidia {
                    return Err("--gather gpu reads columns back through the CUDA driver alone".into());
                }
                let executor =
                    Executor::for_vram(&[device.ordinal as i32], None, 0, Gds::Automatic).map_err(|e| e.to_string())?;
                let driver = Driver::open(device.vendor_ordinal)?;
                let lane = Lane {
                    ring: ring(),
                    executor: Some(executor),
                };
                (vec![lane], 0, Some((driver, device)), None)
            }
            Gather::Cpu if lanes_count == 1 => {
                let lane = Lane {
                    ring: ring(),
                    executor: None,
                };
                (vec![lane], 0, None, None)
            }
            Gather::Cpu => {
                let threads = (output::budget().cores / lanes_count).max(1);
                let paths = std::iter::once(path)
                    .chain(further.iter().map(PathBuf::as_path))
                    .map(Path::to_str)
                    .collect::<Option<Vec<_>>>()
                    .ok_or("a data directory is not UTF-8")?;
                let lanes = (0..lanes_count)
                    .map(|_| -> Result<Lane> {
                        let executor = Executor::for_nvme(threads, &IOOptions::default(), &paths, &[])
                            .map_err(|e| e.to_string())?;
                        Ok(Lane {
                            ring: ring(),
                            executor: Some(executor),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                (lanes, threads, None, None)
            }
        };
        let database = open_database(settings.engine, path, &further, opening.as_ref())?;
        Ok(Self {
            lanes,
            listings: ArenaRing::new(settings.arena),
            database: Some(database),
            opening,
            lane_threads,
            device,
            folds: Folds::open(configuration.threads.get())?,
            tables: HashMap::new(),
            settings,
            path: path.to_path_buf(),
            further,
        })
    }

    fn database(&self) -> Result<&Database> {
        self.database
            .as_ref()
            .ok_or_else(|| "the database failed to reopen".into())
    }

    /// Makes every commit durable on the executor the database opened on, or on the calling thread, since dropping a
    /// database writes nothing.
    fn flush(&self) -> Result<()> {
        let head = self.database()?.head();
        match &self.opening {
            Some(executor) => head.on(executor).flush(),
            None => head.flush(),
        }
        .map_err(|e| e.to_string())
    }

    /// Writes the documents of `table` into `collection` a batch at a time, under the keys an ingest gives them.
    fn write_documents(&self, collection: CollectionID, table: &Table) -> Result<usize> {
        let head = self.database()?.head();
        let mut rows = 0;
        for batch in document_batches(table)? {
            let batch = batch.map_err(|e| e.to_string())?;
            let texts = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("documents print as UTF-8 text")?;
            let entries: Vec<DocumentEntry<'_, Json>> = (0..texts.len())
                .map(|row| DocumentEntry::new(Key::from((rows + row) as u64), texts.value(row)))
                .collect();
            head.docs_write(
                collection,
                entries.as_slice(),
                Modification::Upsert,
                Durability::Buffered,
            )
            .map_err(|e| format!("{}: {e}", table.name))?;
            rows += texts.len();
        }
        Ok(rows)
    }

    /// Hands `each` the keys of every gather of `stored` in the order it reads them, as `snapshot` lists or samples
    /// them.
    fn for_each_window(
        &self,
        snapshot: &Snapshot<'_>,
        stored: &Stored,
        mut each: impl FnMut(&[Key]) -> Result<()>,
    ) -> Result<()> {
        let mut listing = self.listings.take_or_new()?;
        let view = snapshot.view();
        match self.settings.sample_rate {
            Some(rate) => {
                let wanted = (stored.rows as f64 * rate).ceil() as usize;
                let keys = view
                    .docs_sample(stored.collection, wanted, &mut listing)
                    .map_err(|e| e.to_string())?;
                for keys in keys.chunks(BATCH_ROWS) {
                    each(keys)?;
                }
            }
            None => {
                let mut start = Key::from(0u64);
                loop {
                    let keys = view
                        .docs_scan(stored.collection, start, BATCH_ROWS, &mut listing)
                        .map_err(|e| e.to_string())?;
                    let Some(last) = keys.last() else { break };
                    start = last.next();
                    match self.settings.key_order {
                        KeyOrder::Spread => each(&spread(keys))?,
                        KeyOrder::Sorted => each(keys)?,
                    }
                }
            }
        }
        self.listings.put(listing);
        Ok(())
    }

    /// The columns of every key of `stored` as `snapshot` holds them, or of a `docs_sample` draw when the run samples,
    /// with the windows split across the lanes.
    fn gather(&self, snapshot: &Snapshot<'_>, stored: &Stored, requested: &Requested) -> Result<Gathered> {
        let gathering = Gathering {
            collection: stored.collection,
            requested,
            digests: self.settings.ingest_during_queries,
        };
        let columns = requested.columns.len();
        if let [lane] = self.lanes.as_slice() {
            let driver = self.device.as_ref().map(|(driver, _)| driver);
            let mut gathered = Gathered::new(columns);
            let mut window = 0;
            self.for_each_window(snapshot, stored, |keys| {
                gather_window(lane, snapshot, driver, &gathering, window, keys, &mut gathered)?;
                window += 1;
                Ok(())
            })?;
            return Ok(gathered);
        }
        let database = self.database()?;
        let read_stamp = snapshot.read_stamp();
        let (sender, receiver) = mpsc::sync_channel::<(usize, Vec<Key>)>(self.lanes.len());
        // The lanes share the receiver, which goes with the last of them, so the listing stops once every lane has.
        let receiver = Arc::new(Mutex::new(receiver));
        std::thread::scope(|scope| {
            let gathering = &gathering;
            let lanes: Vec<_> = self
                .lanes
                .iter()
                .map(|lane| {
                    let receiver = receiver.clone();
                    scope.spawn(move || -> Result<Gathered> {
                        let snapshot = database.snapshot().map_err(|e| e.to_string())?;
                        if snapshot.read_stamp() != read_stamp {
                            return Err("a lane's snapshot reads at another stamp than the listing's".to_owned());
                        }
                        let mut gathered = Gathered::new(columns);
                        loop {
                            let next = receiver.lock().unwrap_or_else(PoisonError::into_inner).recv();
                            let Ok((window, keys)) = next else { break };
                            gather_window(lane, &snapshot, None, gathering, window, &keys, &mut gathered)?;
                        }
                        Ok(gathered)
                    })
                })
                .collect();
            drop(receiver);
            let mut window = 0;
            let listed = self.for_each_window(snapshot, stored, |keys| {
                sender
                    .send((window, keys.to_vec()))
                    .map_err(|_| "every gather lane stopped".to_owned())?;
                window += 1;
                Ok(())
            });
            drop(sender);
            let mut gathered = Gathered::new(columns);
            for lane in lanes {
                gathered.merge(lane.join().map_err(|_| "a gather lane panicked".to_owned())??);
            }
            listed.map(|()| gathered)
        })
    }

    /// Gathers snapshot after snapshot while one writer appends the rows of `stored` once more, each snapshot holding
    /// a prefix the writer committed, and answers the last, taken once the writer finished.
    fn gather_during_ingest(&self, stored: &Stored, names: &[&str], requested: &Requested) -> Result<Gathered> {
        let database = self.database()?;
        let before = {
            let snapshot = database.snapshot().map_err(|e| e.to_string())?;
            self.gather(&snapshot, stored, requested)?.seen
        };
        if before.rows != stored.rows {
            return Err(format!(
                "gathered {} of {} keys before the writer started",
                before.rows, stored.rows
            ));
        }
        let prefixes = Mutex::new(vec![before]);
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| append(database, &stored.table, names, before, &prefixes, &stop));
            let mut snapshots = 0;
            let checked = loop {
                let finished = writer.is_finished();
                let gathered = database
                    .snapshot()
                    .map_err(|e| e.to_string())
                    .and_then(|snapshot| self.gather(&snapshot, stored, requested));
                let gathered = match gathered {
                    Ok(gathered) => gathered,
                    Err(failure) => break Err(failure),
                };
                snapshots += 1;
                let committed = prefixes.lock().unwrap_or_else(PoisonError::into_inner);
                let held = match finished {
                    true => committed.last() == Some(&gathered.seen),
                    false => committed.contains(&gathered.seen),
                };
                if !held {
                    break Err(format!(
                        "snapshot {snapshots} holds {} rows with digest {:016x}, no prefix of the {} the writer listed",
                        gathered.seen.rows,
                        gathered.seen.digest,
                        committed.len()
                    ));
                }
                drop(committed);
                if finished {
                    break Ok(gathered);
                }
            };
            stop.store(true, Ordering::Relaxed);
            writer.join().map_err(|_| "the writer panicked".to_owned())??;
            self.flush()?;
            let gathered = checked?;
            eprintln!(
                "  {snapshots} snapshots during the ingest, each holding a committed prefix, the last all {} rows",
                gathered.seen.rows
            );
            Ok(gathered)
        })
    }

    /// Refuses a device without the library's kernels, where gathers fall to the host silently and only a text export fails.
    fn check_kernels(&self, collection: CollectionID) -> Result<()> {
        let Some((driver, _)) = &self.device else {
            return Ok(());
        };
        let text = Requested {
            columns: vec![Column::new::<Text>("text")],
            schema: Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, true)])),
        };
        let snapshot = self.database()?.snapshot().map_err(|e| e.to_string())?;
        let mut imported = [ImportedBytes::default()];
        let gathered = gather_keys(
            &self.lanes[0],
            &snapshot,
            Some(driver),
            collection,
            &[Key::from(0u64)],
            &text,
            &mut imported,
        );
        match gathered {
            Ok(_) => Ok(()),
            Err(failure) => Err(format!(
                "--gather gpu needs a library with device kernels, named by USTORE_LIBRARY_DIR: {failure}"
            )),
        }
    }
}

/// Gathers `keys`, the window listed `window`-th, on `lane` into `gathered`.
fn gather_window(
    lane: &Lane,
    snapshot: &Snapshot<'_>,
    driver: Option<&Driver>,
    gathering: &Gathering<'_>,
    window: usize,
    keys: &[Key],
    gathered: &mut Gathered,
) -> Result<()> {
    let batch = gather_keys(
        lane,
        snapshot,
        driver,
        gathering.collection,
        keys,
        gathering.requested,
        &mut gathered.imported,
    )?;
    if gathering.digests {
        gathered.seen.digest = gathered.seen.digest.wrapping_add(rows_digest(keys, batch.columns()));
    }
    gathered.seen.rows += keys.len() as u64;
    gathered.batches.push((window, batch));
    Ok(())
}

/// The columns `view` gathers of `keys` into `arena`, exported as Arrow arrays that hold no reference to the arena.
fn exported_columns(
    view: On<'_, Snapshot<'_>>,
    collection: CollectionID,
    keys: &[Key],
    requested: &Requested,
    arena: &mut Arena<'_>,
) -> Result<Vec<ArrowDeviceArray>> {
    let gathered = view
        .docs_gather(collection, keys, &requested.columns, arena)
        .map_err(|e| e.to_string())?;
    let exported = gathered.to_arrow().map_err(|e| e.to_string())?;
    // SAFETY: the caller keeps the arena until every host column's release, and past every device column's copy.
    Ok(exported
        .into_iter()
        .map(|export| unsafe { export.into_parts() }.1)
        .collect())
}

/// The columns of `keys` as one batch: the arena on host pages reaches Arrow in place, the device's by copy through
/// `driver`, and `imported` adds up the bytes of each column either way.
fn gather_keys(
    lane: &Lane,
    snapshot: &Snapshot<'_>,
    driver: Option<&Driver>,
    collection: CollectionID,
    keys: &[Key],
    requested: &Requested,
    imported: &mut [ImportedBytes],
) -> Result<RecordBatch> {
    let view = match &lane.executor {
        Some(executor) => snapshot.on(executor),
        None => snapshot.view(),
    };
    // A device gather lands in an arena of the executor, freed with this call once its columns are copied down
    let (mut host, mut device) = (None, None);
    let columns = match (driver, &lane.executor) {
        (Some(_), Some(executor)) => {
            let arena = device.insert(Arena::new_in(executor).map_err(|e| e.to_string())?);
            exported_columns(view, collection, keys, requested, arena)?
        }
        _ => exported_columns(view, collection, keys, requested, host.insert(lane.ring.take_or_new()?))?,
    };
    // The mutex only lets the columns, released on any thread, share the arena.
    let arena = Arc::new(Mutex::new(HeldArena {
        arena: host,
        ring: lane.ring.clone(),
    }));
    let mut arrays = Vec::with_capacity(columns.len());
    for ((mut array, field), bytes) in columns.into_iter().zip(requested.schema.fields()).zip(imported) {
        arrays.push(import(&mut array, field.data_type(), &arena, driver, bytes)?);
    }
    RecordBatch::try_new(requested.schema.clone(), arrays).map_err(|e| e.to_string())
}

/// One exported column as Arrow: host memory taken over in place with a share of `arena`, and device memory copied
/// down through `driver`, its bytes added to `bytes` as taken in place or copied.
fn import(
    exported: &mut ArrowDeviceArray,
    data_type: &DataType,
    arena: &Arc<Mutex<HeldArena>>,
    driver: Option<&Driver>,
    bytes: &mut ImportedBytes,
) -> Result<ArrayRef> {
    if exported.device_type == ArrowDeviceArray::CPU {
        let held = Box::new(HeldColumn {
            release: exported.array.release,
            private_data: exported.array.private_data,
            arena: arena.clone(),
        });
        exported.array.private_data = Box::into_raw(held).cast();
        exported.array.release = Some(release_held_column);
        let mut addresses = [null::<u8>(); 3];
        // SAFETY: both types are `struct ArrowArray`, the export laid the column out as `data_type`, and its array of
        // buffer addresses holds `n_buffers` entries, at most three for the types a gather converts into.
        let data = unsafe {
            let count = exported.array.n_buffers as usize;
            for (index, address) in addresses.iter_mut().enumerate().take(count) {
                *address = (*exported.array.buffers.add(index)).cast::<u8>();
            }
            let array = FFI_ArrowArray::from_raw((&raw mut exported.array).cast());
            from_ffi_and_data_type(array, data_type.clone())
        }
        .map_err(|e| e.to_string())?;
        bytes.add(&data, &addresses);
        return Ok(make_array(data));
    }
    let driver = driver.ok_or("a host gather exported a device column")?;
    let array = driver.column(&exported.array, data_type)?;
    let data = array.to_data();
    let validity = data.nulls().map_or(0, |nulls| nulls.buffer().len());
    bytes.copied += (validity + data.buffers().iter().map(Buffer::len).sum::<usize>()) as u64;
    Ok(array)
}

/// Appends the rows of `table` once more past `before`, one ingest per batch, listing each prefix before its ingest
/// lands, until the pass ends or `stop` is raised.
fn append(
    database: &Database,
    table: &Table,
    names: &[&str],
    before: Prefix,
    prefixes: &Mutex<Vec<Prefix>>,
    stop: &AtomicBool,
) -> Result<()> {
    let collection = database.collection(&table.name).map_err(|e| e.to_string())?;
    let mut prefix = before;
    for batch in parquet_batches(table)? {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let batch = batch.map_err(|e| e.to_string())?;
        let keys: Vec<Key> = (prefix.rows..prefix.rows + batch.num_rows() as u64)
            .map(Key::from)
            .collect();
        let columns = names
            .iter()
            .map(|name| {
                let column = batch.column_by_name(name).cloned();
                column.ok_or_else(|| format!("{} lacks {name}", table.name))
            })
            .collect::<Result<Vec<_>>>()?;
        let printed = documents(&batch, prefix.rows).map_err(|e| e.to_string())?;
        prefix = Prefix {
            rows: prefix.rows + keys.len() as u64,
            digest: prefix.digest.wrapping_add(rows_digest(&keys, &columns)),
        };
        prefixes.lock().unwrap_or_else(PoisonError::into_inner).push(prefix);
        collection
            .ingest_arrow(
                stream_of(std::iter::once(Ok(printed))),
                IngestOrder::Sorted,
                Durability::Buffered,
            )
            .map_err(|e| format!("{}: {e}", table.name))?;
    }
    Ok(())
}

impl Backend for UstoreBackend {
    fn metadata(&self) -> BTreeMap<String, Value> {
        let backend = match self.settings.sample_rate {
            Some(_) => "ustore-sampled",
            None => "ustore",
        };
        let exact = self.settings.sample_rate.is_none() && !self.settings.ingest_during_queries;
        BTreeMap::from([
            ("backend".into(), json!(backend)),
            ("library_version".into(), json!(ustore::version())),
            ("engine".into(), json!(self.settings.engine.to_string())),
            ("threads".into(), json!(self.folds.threads_count())),
            (
                "gather".into(),
                json!(match self.device {
                    Some(_) => "gpu",
                    None => "cpu",
                }),
            ),
            (
                "gather_device".into(),
                json!(self.device.as_ref().map(|(_, device)| &device.name)),
            ),
            ("sampling_rate".into(), json!(self.settings.sample_rate)),
            ("key_order".into(), json!(self.settings.key_order)),
            ("exact".into(), json!(exact)),
            ("arena".into(), json!(self.settings.arena)),
            ("gather_lanes".into(), json!(self.lanes.len())),
            ("lane_executor_threads".into(), json!(self.lane_threads)),
            ("data_directories".into(), json!(1 + self.further.len())),
            (
                "ingest_during_queries".into(),
                json!(self.settings.ingest_during_queries),
            ),
        ])
    }

    fn load(&mut self, tables: &[Table], source: Source) -> Result<()> {
        if source == Source::Parquet {
            return Err(unsupported("UStore gathers from the documents it ingested"));
        }
        for table in tables {
            let schema = table_schema(table)?;
            let database = self.database()?;
            let collection = database
                .collection_create(&table.name, Modality::Docs)
                .map_err(|e| e.to_string())?;
            self.check_kernels(collection)?;
            let rows = match self.settings.engine {
                Engine::NVME | Engine::RAM => {
                    let stream = stream_of(document_batches(table)?);
                    database
                        .collection(&table.name)
                        .and_then(|documents| documents.ingest_arrow(stream, IngestOrder::Sorted, Durability::Buffered))
                        .map_err(|e| format!("{}: {e}", table.name))?
                }
                // RocksDB and LevelDB serve no ingest, so the same documents land through batched writes.
                Engine::RocksDB | Engine::LevelDB => self.write_documents(collection, table)?,
            };
            self.tables.insert(
                table.name.clone(),
                Stored {
                    collection,
                    schema,
                    rows: rows as u64,
                    table: table.clone(),
                },
            );
        }
        self.flush()?;
        for folder in std::iter::once(&self.path).chain(&self.further) {
            eprintln!("  {}: {} bytes", folder.display(), directory_bytes(folder)?);
        }
        Ok(())
    }

    fn run(&mut self, query: &Query, answer: &mut Answer) -> Result<Executed> {
        let Some((table, names)) = columns_of(&query.name).filter(|(table, _)| self.tables.contains_key(*table)) else {
            return Err(unsupported("not hand-written for UStore"));
        };
        if self.settings.ingest_during_queries && query.name != "q06" {
            return Err(unsupported("--ingest-during-queries runs q06 alone"));
        }
        let stored = &self.tables[table];
        let requested = Requested::of(names, &stored.schema)?;
        let start = Instant::now();
        let gathered = match self.settings.ingest_during_queries {
            true => self.gather_during_ingest(stored, names, &requested)?,
            false => {
                let snapshot = self.database()?.snapshot().map_err(|e| e.to_string())?;
                let gathered = self.gather(&snapshot, stored, &requested)?;
                if self.settings.sample_rate.is_none() && gathered.seen.rows != stored.rows {
                    return Err(format!("gathered {} of {} keys", gathered.seen.rows, stored.rows));
                }
                gathered
            }
        };
        let gathered_seconds = start.elapsed().as_secs_f64();
        eprintln!("{}", spell_imported(&requested, &gathered.imported));
        let rows = gathered.seen.rows;
        self.folds.tables.insert(table.to_owned(), gathered.into_batches());
        let folded = self.folds.run::<Int64Type>(query, answer);
        self.folds.tables.clear();
        if let (true, Some(stored)) = (self.settings.ingest_during_queries, self.tables.get_mut(table)) {
            stored.rows = rows;
        }
        Ok(Executed {
            seconds: gathered_seconds + folded?.seconds,
        })
    }

    fn disk_bytes(&self) -> Result<u64> {
        std::iter::once(&self.path)
            .chain(&self.further)
            .map(|folder| directory_bytes(folder))
            .sum()
    }

    fn multiple_data_dirs(&self) -> bool {
        true
    }

    fn reopen(&mut self) -> Result<()> {
        self.flush()?;
        self.database = None;
        let database = open_database(self.settings.engine, &self.path, &self.further, self.opening.as_ref())?;
        self.database = Some(database);
        Ok(())
    }
}

/// One partition of the documents suite: its lanes, the store they read, and the collection there.
struct Partition {
    // Declared first, so the lanes and their arenas go before the database.
    lanes: Vec<Lane>,
    database: Database,
    collection: CollectionID,
    /// Index of the partition in every key draw.
    index: usize,
    /// Documents the partition holds, which a scan returns.
    rows: u64,
}

/// The documents suite over the stores a load left, one per partition, each in its own `--data-dir`.
struct StoredDocuments {
    partitions: Vec<Partition>,
    engine: Engine,
    arena: Arenas,
    threads: usize,
    folders: Vec<PathBuf>,
    tables: Vec<Table>,
    draws: HashMap<PathBuf, Draw>,
}

/// The fields of a documents query as a gather converts them.
fn requested_documents(fields: &[DocumentField]) -> Requested {
    let columns = fields
        .iter()
        .map(|field| match field.field_type {
            suite::FieldType::Text => Column::new::<Binary>(field.name),
            suite::FieldType::Integer => Column::new::<i64>(field.name),
            suite::FieldType::Real => Column::new::<f64>(field.name),
            suite::FieldType::Boolean => Column::new::<bool>(field.name),
        })
        .collect();
    Requested {
        columns,
        schema: fields_schema(fields),
    }
}

/// The 16 bytes of every key, laid end to end.
fn key_bytes(keys: &[Key]) -> Vec<u8> {
    keys.iter().flat_map(|key| key.0 .0).collect()
}

/// The cores this process may run on, in order.
#[cfg(target_os = "linux")]
fn allowed_cores() -> Result<Vec<usize>> {
    // SAFETY: the kernel fills a zeroed bit set within its size.
    let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut allowed) } != 0 {
        return Err(format!("sched_getaffinity: {}", std::io::Error::last_os_error()));
    }
    Ok((0..libc::CPU_SETSIZE as usize)
        .filter(|&core| unsafe { libc::CPU_ISSET(core, &allowed) })
        .collect())
}

/// Logical core ordinals when the platform exposes no CPU affinity mask.
#[cfg(not(target_os = "linux"))]
fn allowed_cores() -> Result<Vec<usize>> {
    let count = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    Ok((0..count).collect())
}

/// Runs `make` with the calling thread confined to `cores`, restoring its mask afterwards.
#[cfg(target_os = "linux")]
fn on_cores<T>(cores: &[usize], make: impl FnOnce() -> T) -> Result<T> {
    // SAFETY: both masks are plain bit sets the kernel reads and fills within their size.
    let mut previous: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mut narrowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &core in cores {
        unsafe { libc::CPU_SET(core, &mut narrowed) };
    }
    let size = size_of::<libc::cpu_set_t>();
    if unsafe { libc::sched_getaffinity(0, size, &mut previous) } != 0
        || unsafe { libc::sched_setaffinity(0, size, &narrowed) } != 0
    {
        return Err(format!("sched_setaffinity: {}", std::io::Error::last_os_error()));
    }
    let made = make();
    unsafe { libc::sched_setaffinity(0, size, &previous) };
    Ok(made)
}

/// Runs `make` directly when the platform exposes no CPU affinity mask.
#[cfg(not(target_os = "linux"))]
fn on_cores<T>(_cores: &[usize], make: impl FnOnce() -> T) -> Result<T> {
    Ok(make())
}

/// The store a load left in `folder`, read-only: the NVMe database its one manifest names, or the RocksDB directory.
fn open_store(engine: Engine, folder: &Path, executor: Option<&Executor>, memory_limit: u64) -> Result<Database> {
    let directory = folder.to_str().ok_or("a data directory is not UTF-8")?;
    match engine {
        Engine::NVME => {
            let mut manifests = std::fs::read_dir(folder)
                .map_err(|e| format!("{}: {e}", folder.display()))?
                .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
                .filter(|name| name.ends_with(".ustore.json"));
            let (Some(manifest), None) = (manifests.next(), manifests.next()) else {
                return Err(format!("{} holds no single *.ustore.json manifest", folder.display()));
            };
            let manifest = format!("{directory}/{manifest}");
            // A view writes nothing into the store, so runs never move its manifest's generation
            Database::view_nvme(&NVMEViewOptions {
                executor,
                memory_limit,
                ..NVMEViewOptions::at(&manifest)
            })
        }
        Engine::RocksDB => Database::view_rocksdb(&RocksDBOptions::at(directory)),
        Engine::RAM | Engine::LevelDB => {
            return Err(unsupported(&format!("--engine {engine} keeps no stored documents")))
        }
    }
    .map_err(|e| format!("{}: {e}", folder.display()))
}

/// Gathers `keys` from `partition`, one window per lane, each batch led by its keys.
fn gather_partition(partition: &Partition, keys: &[Key], requested: &Requested) -> Result<Vec<RecordBatch>> {
    // One gather call per lane, so the engine sorts and coalesces the whole share at once
    let window = keys.len().div_ceil(partition.lanes.len()).max(1);
    let windows: Vec<&[Key]> = keys.chunks(window).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let lanes: Vec<_> = partition
            .lanes
            .iter()
            .map(|lane| {
                let (windows, next) = (&windows, &next);
                scope.spawn(move || -> Result<Vec<RecordBatch>> {
                    let snapshot = partition.database.snapshot().map_err(|e| e.to_string())?;
                    let mut imported = vec![ImportedBytes::default(); requested.columns.len()];
                    let mut batches = Vec::new();
                    while let Some(keys) = windows.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let cells = gather_keys(
                            lane,
                            &snapshot,
                            None,
                            partition.collection,
                            keys,
                            requested,
                            &mut imported,
                        )?;
                        batches.push(keyed_batch(key_bytes(keys), &cells)?);
                    }
                    Ok(batches)
                })
            })
            .collect();
        let mut batches = Vec::new();
        for lane in lanes {
            batches.extend(lane.join().map_err(|_| "a gather lane panicked".to_owned())??);
        }
        Ok(batches)
    })
}

/// Draws `wanted` keys of `partition` through `docs_sample` on its first lane, then gathers them.
fn sample_partition(partition: &Partition, wanted: usize, requested: &Requested) -> Result<Vec<RecordBatch>> {
    let lane = &partition.lanes[0];
    let snapshot = partition.database.snapshot().map_err(|e| e.to_string())?;
    let view = match &lane.executor {
        Some(executor) => snapshot.on(executor),
        None => snapshot.view(),
    };
    let mut arena = lane.ring.take_or_new()?;
    let keys = view
        .docs_sample(partition.collection, wanted, &mut arena)
        .map_err(|e| e.to_string())?
        .to_vec();
    lane.ring.put(arena);
    gather_partition(partition, &keys, requested)
}

/// Walks every document of `partition` with a docs cursor per lane, the lanes split at quantiles of `drawn`, each pull
/// gathering `fields` into typed batches the cursor splits over its executor's threads, which Arrow takes in place, and
/// streaming each batch into `consume` so its arena returns to the lane's ring. Each lane sums only its engine segments
/// outside `consume`, and the partition reports its setup plus the longest lane; `StoredDocuments::run` reports the
/// longest partition overall.
fn scan_partition(
    partition: &Partition,
    drawn: &[[u8; 16]],
    fields: &[DocumentField],
    consume: &(impl Fn(&RecordBatch) -> Result<()> + Sync),
) -> Result<(usize, Duration)> {
    let setup = Instant::now();
    let mut sorted = drawn.to_vec();
    sorted.sort_unstable();
    let lanes = partition.lanes.len();
    let mut bounds: Vec<Key> = (1..lanes)
        .filter_map(|lane| sorted.get(lane * sorted.len() / lanes).map(|&key| Key::from(key)))
        .collect();
    bounds.dedup();
    let starts = std::iter::once(None).chain(bounds.iter().copied().map(Some));
    let ends = bounds.iter().copied().map(Some).chain(std::iter::once(None));
    let ranges: Vec<KeyRange> = starts
        .zip(ends)
        .map(|(start, end)| KeyRange {
            start,
            end,
            direction: ScanDirection::Ascending,
        })
        .collect();
    let names: Vec<&str> = fields.iter().map(|field| field.name).collect();
    let requested = Requested::of(&names, &fields_schema(fields))?;
    let setup_time = setup.elapsed();
    std::thread::scope(|scope| {
        let walks: Vec<_> = partition
            .lanes
            .iter()
            .zip(ranges)
            .map(|(lane, range)| {
                let requested = &requested;
                scope.spawn(move || -> Result<(usize, Duration)> {
                    let mut engine_time = Duration::ZERO;
                    let mut segment = Instant::now();
                    let snapshot = partition.database.snapshot().map_err(|e| e.to_string())?;
                    let view = match &lane.executor {
                        Some(executor) => snapshot.on(executor),
                        None => snapshot.view(),
                    };
                    let config = DocsCursorConfig {
                        columns: requested.columns.clone(),
                        ..DocsCursorConfig::default()
                    };
                    let mut cursor = view
                        .docs_cursor(partition.collection, range, config)
                        .map_err(|e| e.to_string())?;
                    let mut imported = vec![ImportedBytes::default(); requested.columns.len()];
                    let mut rows = 0usize;
                    loop {
                        // Each pull's columns stay in its arena until Arrow releases the last of them
                        let mut arena = lane.ring.take_or_new()?;
                        let pulled = match &lane.executor {
                            Some(executor) => cursor.on(executor).next(BATCH_ROWS, &mut arena),
                            None => cursor.next(BATCH_ROWS, &mut arena),
                        }
                        .map_err(|e| e.to_string())?;
                        if pulled.is_empty() {
                            lane.ring.put(arena);
                            break;
                        }
                        let mut exported = Vec::with_capacity(pulled.len());
                        for (keys, columns) in pulled.iter() {
                            // SAFETY: the arena moves into every column's release below.
                            let columns: Vec<ArrowDeviceArray> = columns
                                .to_arrow()
                                .map_err(|e| e.to_string())?
                                .into_iter()
                                .map(|export| unsafe { export.into_parts() }.1)
                                .collect();
                            exported.push((key_bytes(keys), columns));
                        }
                        let arena = Arc::new(Mutex::new(HeldArena {
                            arena: Some(arena),
                            ring: lane.ring.clone(),
                        }));
                        for (keys, columns) in exported {
                            let mut arrays = Vec::with_capacity(columns.len());
                            for ((mut array, field), bytes) in columns
                                .into_iter()
                                .zip(requested.schema.fields())
                                .zip(imported.iter_mut())
                            {
                                arrays.push(import(&mut array, field.data_type(), &arena, None, bytes)?);
                            }
                            let cells =
                                RecordBatch::try_new(requested.schema.clone(), arrays).map_err(|e| e.to_string())?;
                            let batch = keyed_batch(keys, &cells)?;
                            engine_time += segment.elapsed();
                            consume(&batch)?;
                            rows += batch.num_rows();
                            drop(batch);
                            segment = Instant::now();
                        }
                    }
                    engine_time += segment.elapsed();
                    Ok((rows, engine_time))
                })
            })
            .collect();
        let mut rows = 0usize;
        let mut engine_time = Duration::ZERO;
        for walk in walks {
            let (lane_rows, lane_time) = walk.join().map_err(|_| "a scan lane panicked".to_owned())??;
            rows += lane_rows;
            engine_time = engine_time.max(lane_time);
        }
        Ok((rows, setup_time + engine_time))
    })
}

impl StoredDocuments {
    fn open(configuration: &Configuration, path: &Path, further: Vec<PathBuf>, engine: Engine, arena: Arenas) -> Self {
        Self {
            partitions: Vec::new(),
            engine,
            arena,
            threads: configuration.threads.get(),
            folders: std::iter::once(path.to_path_buf()).chain(further).collect(),
            tables: Vec::new(),
            draws: HashMap::new(),
        }
    }

    /// Opens the store of every partition a `--data-dir` holds, the first partitions in order, with lanes of their own.
    fn open_partitions(&mut self) -> Result<()> {
        self.partitions.clear();
        let count = self.folders.len();
        if count > self.tables.len() {
            return Err(format!("{count} data directories for {} partitions", self.tables.len()));
        }
        // An NVMe partition gathers on one executor over all its cores, since one-thread lanes oversubscribe the
        // cores with a pool worker each; engines without an executor parallelize by lanes alone
        let lanes = match self.engine {
            Engine::NVME => 1,
            _ => (self.threads / count).max(1),
        };
        // The calling thread holds a core of its own while its executor's workers gather
        let threads = (self.threads / (count * lanes)).saturating_sub(1).max(1);
        let memory_limit = output::budget().memory_limit / count as u64;
        let allowed = allowed_cores()?;
        let share = (allowed.len() / count).max(1);
        for (partition, (folder, table)) in self.folders.iter().zip(&self.tables).enumerate() {
            let (name, index) = partition_of(&table.name).ok_or("a documents table names no partition")?;
            let cores = &allowed[(partition * share).min(allowed.len() - share)..][..share];
            let paths = [folder.to_str().ok_or("a data directory is not UTF-8")?];
            let lanes = (0..lanes)
                .map(|_| -> Result<Lane> {
                    let executor = match self.engine {
                        // An executor pins its threads from the first core its creator may run on, so each
                        // partition's executor is made on that partition's own share of the cores
                        Engine::NVME => Some(
                            on_cores(cores, || {
                                Executor::for_nvme(threads, &IOOptions::default(), &paths, &[])
                            })?
                            .map_err(|e| e.to_string())?,
                        ),
                        _ => None,
                    };
                    Ok(Lane {
                        ring: Arc::new(ArenaRing::new(self.arena)),
                        executor,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            // The store opens on the first lane, since a database keeps no executor and a lane owns its rings
            let database = open_store(self.engine, folder, lanes[0].executor.as_ref(), memory_limit)?;
            let collection = database
                .head()
                .collection_find(name, &mut Arena::new().map_err(|e| e.to_string())?)
                .map_err(|e| format!("{}: `{name}`: {e}", folder.display()))?
                .0;
            self.partitions.push(Partition {
                lanes,
                database,
                collection,
                index,
                rows: table.rows,
            });
        }
        Ok(())
    }
}

impl Backend for StoredDocuments {
    fn metadata(&self) -> BTreeMap<String, Value> {
        let lanes = self.partitions.first().map_or(0, |partition| partition.lanes.len());
        BTreeMap::from([
            ("backend".into(), json!(format!("ustore-{}", self.engine))),
            ("library_version".into(), json!(ustore::version())),
            ("engine".into(), json!(self.engine.to_string())),
            ("threads".into(), json!(self.threads)),
            ("arena".into(), json!(self.arena)),
            ("partitions".into(), json!(self.folders.len())),
            ("lanes_per_partition".into(), json!(lanes)),
            ("stores".into(), json!(self.folders)),
        ])
    }

    fn load(&mut self, tables: &[Table], source: Source) -> Result<()> {
        if source != Source::Stored {
            return Err(unsupported(
                "the documents suite reads the stores a load left, with --source stored",
            ));
        }
        self.tables = tables.to_vec();
        self.open_partitions()
    }

    fn run(&mut self, query: &Query, answer: &mut Answer) -> Result<Executed> {
        let documents = query
            .documents
            .as_ref()
            .ok_or_else(|| unsupported("not a documents query"))?;
        if let Entry::Vacant(vacant) = self.draws.entry(documents.keys.clone()) {
            vacant.insert(Draw::read(&documents.keys)?);
        }
        let draw = &self.draws[&documents.keys];
        if documents.workload == Workload::Scan {
            let answer = Mutex::new(answer);
            let consume = |batch: &RecordBatch| {
                answer
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push_batches(std::slice::from_ref(batch))
            };
            let scanned = std::thread::scope(|scope| {
                // Every partition starts before the first join
                let partitions: Vec<_> = self
                    .partitions
                    .iter()
                    .map(|partition| {
                        let (drawn, consume) = (&draw.keys[partition.index], &consume);
                        scope.spawn(move || scan_partition(partition, drawn, documents.fields, consume))
                    })
                    .collect();
                partitions
                    .into_iter()
                    .map(|partition| partition.join().map_err(|_| "a partition panicked".to_owned())?)
                    .collect::<Result<Vec<_>>>()
            })?;
            let mut engine_time = Duration::ZERO;
            for (partition, (rows, partition_time)) in self.partitions.iter().zip(scanned) {
                engine_time = engine_time.max(partition_time);
                if rows as u64 != partition.rows {
                    return Err(format!(
                        "partition {} answered {rows} of {} rows",
                        partition.index, partition.rows
                    ));
                }
            }
            return Ok(Executed {
                seconds: engine_time.as_secs_f64(),
            });
        }
        let requested = requested_documents(documents.fields);
        let start = Instant::now();
        let gathered = std::thread::scope(|scope| {
            #[expect(clippy::needless_collect, reason = "every partition starts before the first join")]
            let partitions: Vec<_> = self
                .partitions
                .iter()
                .map(|partition| {
                    let (requested, drawn) = (&requested, &draw.keys[partition.index]);
                    scope.spawn(move || -> Result<Vec<RecordBatch>> {
                        match documents.workload {
                            Workload::KeyedGather => {
                                let keys: Vec<Key> = drawn.iter().map(|&key| Key::from(key)).collect();
                                gather_partition(partition, &keys, requested)
                            }
                            Workload::SampleGather => sample_partition(partition, drawn.len(), requested),
                            Workload::Scan => unreachable!(),
                        }
                    })
                })
                .collect();
            partitions
                .into_iter()
                .map(|partition| partition.join().map_err(|_| "a partition panicked".to_owned())?)
                .collect::<Result<Vec<_>>>()
        })?;
        let executed = Executed::since(start);
        for (partition, batches) in self.partitions.iter().zip(&gathered) {
            let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            let wanted = match documents.workload {
                Workload::KeyedGather => draw.keys[partition.index].len() as u64,
                Workload::SampleGather => (draw.keys[partition.index].len() as u64).min(partition.rows),
                Workload::Scan => partition.rows,
            };
            if rows as u64 != wanted {
                return Err(format!(
                    "partition {} answered {rows} of {wanted} rows",
                    partition.index
                ));
            }
            answer.push_batches(batches)?;
        }
        Ok(executed)
    }

    fn disk_bytes(&self) -> Result<u64> {
        self.folders.iter().map(|folder| directory_bytes(folder)).sum()
    }

    fn multiple_data_dirs(&self) -> bool {
        true
    }

    fn reopen(&mut self) -> Result<()> {
        self.partitions.clear();
        match self.tables.is_empty() {
            true => Ok(()),
            false => self.open_partitions(),
        }
    }
}

fn main() -> Result<()> {
    let mut cli: Cli = tableval::parse_cli();
    if cli.common.suite == Some(Suite::Documents) {
        if cli.gather == Gather::Gpu || cli.sample_rate.is_some() || cli.ingest_during_queries {
            return Err(
                "--suite documents gathers on the host, without --sample-rate or --ingest-during-queries".into(),
            );
        }
        let (engine, arena) = (cli.engine, cli.arena);
        let spelled = [("Engine", engine.to_string()), ("Arena", tableval::spell_value(&arena))];
        let common = cli.common.clone();
        let options = json!({"engine": engine.to_string(), "arena": arena});
        return run(cli.common, options, &spelled, |configuration, path| {
            let further = common.further_data_dirs(path);
            Ok(Box::new_in(
                StoredDocuments::open(configuration, path, further, engine, arena),
                System,
            ))
        });
    }
    let gather = cli.gather;
    let [device] = cli.devices[..] else {
        return Err("--devices takes one ordinal, as one executor gathers".into());
    };
    if cli.sample_rate.is_some() {
        cli.common.verify = Verify::None;
        cli.common.output = cli.common.output.join("sampled");
    }
    if cli.ingest_during_queries {
        cli.common.verify = Verify::None;
        cli.common.output = cli.common.output.join("ingest-during-queries");
    }
    let settings = Settings {
        gather,
        device,
        sample_rate: cli.sample_rate,
        key_order: cli.key_order,
        engine: cli.engine,
        arena: cli.arena,
        ingest_during_queries: cli.ingest_during_queries,
    };
    let spelled_rate = settings
        .sample_rate
        .map_or_else(|| "none, every key".to_owned(), |rate| rate.to_string());
    let spelled = [
        ("Gather", tableval::spell_value(&gather)),
        ("Sample rate", spelled_rate),
        ("Key order", tableval::spell_value(&settings.key_order)),
        ("Engine", settings.engine.to_string()),
        ("Arena", tableval::spell_value(&settings.arena)),
        ("Ingest during queries", settings.ingest_during_queries.to_string()),
    ];
    let common = cli.common.clone();
    run(cli.common, settings, &spelled, |configuration, path| {
        Ok(Box::new_in(
            UstoreBackend::open(configuration, path, common.further_data_dirs(path), settings)?,
            System,
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(gather: Gather, sample_rate: Option<f64>, key_order: KeyOrder) -> Settings {
        Settings {
            gather,
            device: 0,
            sample_rate,
            key_order,
            engine: Engine::NVME,
            arena: Arenas::Ring,
            ingest_during_queries: false,
        }
    }

    fn open(
        configuration: &tableval::Configuration,
        path: &std::path::Path,
    ) -> tableval::Result<Box<dyn tableval::Backend, System>> {
        Ok(Box::new_in(
            UstoreBackend::open(
                configuration,
                path,
                Vec::new(),
                settings(Gather::Cpu, None, KeyOrder::Sorted),
            )?,
            System,
        ))
    }

    #[test]
    fn taxi_fixture() {
        let root = tempfile::tempdir().unwrap();
        tableval::fixture::assert_taxi_answers(root.path(), open);
    }

    #[test]
    fn reopened_lanes_gather_the_same_rows() {
        let root = tempfile::tempdir().unwrap();
        tableval::fixture::write_taxi_fixture(&root.path().join("taxi")).unwrap();
        let dataset = tableval::Dataset::open(&root.path().join("taxi")).unwrap();
        let storage = root.path().join("storage");
        let further = root.path().join("further");
        std::fs::create_dir_all(&storage).unwrap();
        std::fs::create_dir_all(&further).unwrap();
        let configuration = Configuration {
            rows: None,
            threads: tableval::Threads(std::num::NonZeroUsize::new(3).unwrap()),
            source: Source::Loaded,
        };
        let settings = settings(Gather::Cpu, None, KeyOrder::Spread);
        let mut backend = UstoreBackend::open(&configuration, &storage, vec![further], settings).unwrap();
        backend.load(&dataset.tables(None).unwrap(), Source::Loaded).unwrap();
        let query = &dataset.queries[0];
        let mut answers = [Answer::default(), Answer::default()];
        backend.run(query, &mut answers[0]).unwrap();
        backend.reopen().unwrap();
        backend.run(query, &mut answers[1]).unwrap();
        assert_eq!(backend.lanes.len(), 3);
        assert!(answers[0].rows() > 0);
        assert_eq!(answers[0].digest(query.ties), answers[1].digest(query.ties));
    }

    #[test]
    #[ignore = "needs a GPU and a library with device kernels"]
    fn taxi_fixture_on_device() {
        let root = tempfile::tempdir().unwrap();
        tableval::fixture::assert_taxi_answers(root.path(), |configuration, path| {
            Ok(Box::new_in(
                UstoreBackend::open(
                    configuration,
                    path,
                    Vec::new(),
                    settings(Gather::Gpu, None, KeyOrder::Sorted),
                )?,
                System,
            ))
        });
    }

    #[cfg(feature = "generate")]
    #[test]
    fn tpch_answers() {
        let root = tempfile::tempdir().unwrap();
        tableval::fixture::assert_tpch_answers(root.path(), open);
    }

    #[test]
    fn sampled_runs_never_report_as_exact() {
        let root = tempfile::tempdir().unwrap();
        tableval::fixture::write_taxi_fixture(&root.path().join("taxi")).unwrap();
        let dataset = tableval::Dataset::open(&root.path().join("taxi")).unwrap();
        let storage = root.path().join("storage");
        std::fs::create_dir_all(&storage).unwrap();
        let configuration = Configuration {
            rows: None,
            threads: tableval::Threads(std::num::NonZeroUsize::new(2).unwrap()),
            source: Source::Loaded,
        };
        let settings = settings(Gather::Cpu, Some(0.5), KeyOrder::Spread);
        let mut backend = UstoreBackend::open(&configuration, &storage, Vec::new(), settings).unwrap();
        backend.load(&dataset.tables(None).unwrap(), Source::Loaded).unwrap();
        let mut answer = Answer::default();
        backend.run(&dataset.queries[0], &mut answer).unwrap();
        let metadata = backend.metadata();
        assert_eq!(metadata["backend"], json!("ustore-sampled"));
        assert_eq!(metadata["sampling_rate"], json!(0.5));
        assert_eq!(metadata["exact"], json!(false));
    }

    #[test]
    fn stored_documents_scan_matches_keyed_gather() {
        let root = tempfile::tempdir().unwrap();
        let partitions = [root.path().join("p0"), root.path().join("p1")];
        // One partition exceeds `BATCH_ROWS` so the scan takes a second cursor pull and reuses its arena
        let partition_rows = [BATCH_ROWS as u64 + 1, 128];
        let total_rows: u64 = partition_rows.iter().sum();
        let mut drawn = vec![Vec::new(), Vec::new()];
        let mut next_key = 0u64;
        for (partition, (folder, &count)) in partitions.iter().zip(&partition_rows).enumerate() {
            std::fs::create_dir_all(folder).unwrap();
            let manifest = folder.join("alphafold.ustore.json");
            let database = Database::open_nvme(&NVMEOptions::at(manifest.to_str().unwrap())).unwrap();
            let collection = database.collection_create("alphafold", Modality::Docs).unwrap();
            let chunk_size = 16_384u64;
            let mut remaining = count;
            while remaining > 0 {
                let take = remaining.min(chunk_size);
                let docs: Vec<([u8; 16], String)> = (0..take)
                    .map(|offset| {
                        let row = next_key + offset;
                        (
                            u128::from(row).to_be_bytes(),
                            format!(
                                r#"{{"uniprot_accession":"P{row:06}","taxonomy_id":{},"organism":"Org {row}"}}"#,
                                9606 + row % 17
                            ),
                        )
                    })
                    .collect();
                let entries: Vec<DocumentEntry<'_, Json>> = docs
                    .iter()
                    .map(|(key, text)| DocumentEntry::new(Key::from(*key), text.as_str()))
                    .collect();
                database
                    .head()
                    .docs_write(
                        collection,
                        entries.as_slice(),
                        Modification::Upsert,
                        Durability::Buffered,
                    )
                    .unwrap();
                drawn[partition].extend(docs.iter().map(|(key, _)| *key));
                next_key += take;
                remaining -= take;
            }
            database.head().flush().unwrap();
        }
        let keys_folder = root.path().join("keys");
        std::fs::create_dir_all(&keys_folder).unwrap();
        Draw {
            collection: "alphafold".to_owned(),
            keys: drawn,
            rows: partition_rows.to_vec(),
        }
        .write(&keys_folder.join(format!("{total_rows}.arrow")))
        .unwrap();
        let dataset = tableval::Dataset::open_documents(&keys_folder).unwrap();
        let configuration = Configuration {
            rows: None,
            threads: tableval::Threads(std::num::NonZeroUsize::new(4).unwrap()),
            source: Source::Stored,
        };
        let mut backend = StoredDocuments::open(
            &configuration,
            &partitions[0],
            vec![partitions[1].clone()],
            Engine::NVME,
            Arenas::Ring,
        );
        backend.load(&dataset.tables(None).unwrap(), Source::Stored).unwrap();
        for suffix in ["f1", "f3"] {
            let gather_query = dataset
                .queries
                .iter()
                .find(|query| query.name.starts_with("keyed-gather-") && query.name.ends_with(suffix))
                .unwrap();
            let scan_query = dataset
                .queries
                .iter()
                .find(|query| query.name == format!("scan-{suffix}"))
                .unwrap();
            let mut gathered = Answer::default();
            let mut scanned = Answer::default();
            backend.run(gather_query, &mut gathered).unwrap();
            let executed = backend.run(scan_query, &mut scanned).unwrap();
            assert!(executed.seconds > 0.0);
            assert_eq!(scanned.rows(), total_rows);
            assert_eq!(scanned.rows(), gathered.rows());
            assert_eq!(scanned.digest(false), gathered.digest(false));
        }
        let scan_f1 = dataset
            .queries
            .iter()
            .find(|query| query.name == "scan-f1")
            .unwrap()
            .documents
            .as_ref()
            .unwrap();
        let delay = Duration::from_millis(50);
        let partition = &backend.partitions[0];
        let drawn = &backend.draws[&scan_f1.keys].keys[partition.index];
        let delayed_answer = Mutex::new(Answer::default());
        let batches_pushed = AtomicUsize::new(0);
        let wall_start = Instant::now();
        let (rows, engine_time) = scan_partition(partition, drawn, scan_f1.fields, &|batch| {
            std::thread::sleep(delay);
            batches_pushed.fetch_add(1, Ordering::Relaxed);
            delayed_answer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push_batches(std::slice::from_ref(batch))
        })
        .unwrap();
        let wall = wall_start.elapsed();
        let expected_delay = delay * batches_pushed.load(Ordering::Relaxed) as u32;
        assert_eq!(rows as u64, partition.rows);
        assert!(batches_pushed.load(Ordering::Relaxed) >= 2);
        assert!(wall >= expected_delay);
        assert!(wall.saturating_sub(engine_time) >= expected_delay - Duration::from_millis(10));
    }
}
