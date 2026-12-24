//! Fetches single rows of a lookup table straight from the SSD, so the table takes no memory.
use crate::{Format, Store};
use anyhow::{Context, Result, anyhow, ensure};
use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, OpenOptionsExt},
    },
    sync::{Arc, mpsc},
    thread,
};

const PAGE: usize = 4096;
/// Linux's flag for bypassing the page cache, which would otherwise fill RAM with the table.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
const O_DIRECT: i32 = 0o40000;
#[cfg(all(target_os = "linux", not(any(target_arch = "x86_64", target_arch = "x86"))))]
const O_DIRECT: i32 = 0o200000;
/// Reads in flight at once. SSDs reach their full speed only when given many at a time.
const THREADS: usize = 32;

struct Job {
    file: Arc<File>,
    /// (which request, byte offset)
    reads: Vec<(u32, u64)>,
    bytes: usize,
    reply: mpsc::Sender<Result<(Vec<u32>, Vec<u8>)>>,
}

/// Reader for one table, with a small cache of recent rows.
pub struct TableReader {
    file: Arc<File>,
    start: u64,
    rows: u64,
    row_bytes: usize,
    threads: Vec<mpsc::Sender<Job>>,
    /// Row number to position in `cache`.
    index: HashMap<u64, usize>,
    cache: Vec<u8>,
    /// Row held by each cache position, and whether it was used since the clock hand last passed.
    held: Vec<(u64, bool)>,
    hand: usize,
    capacity: usize,
    pub hits: u64,
    pub misses: u64,
}

impl Store {
    /// Opens a table for reading. `cache_bytes` caps the memory used for recent rows.
    pub fn table(&self, name: &str, cache_bytes: usize) -> Result<TableReader> {
        let e = self.get(name)?;
        ensure!(e.format == Format::Rows, "{name} is not a lookup table");
        let row_bytes = Format::Rows.row_bytes(e.cols);
        let start = self.data_start + e.offset;
        let mut t = TableReader {
            file: Arc::new(self.file.try_clone()?),
            start,
            rows: e.rows as u64,
            row_bytes,
            threads: vec![],
            index: HashMap::new(),
            cache: vec![],
            held: vec![],
            hand: 0,
            capacity: cache_bytes / row_bytes,
            hits: 0,
            misses: 0,
        };
        // Reopened through /proc so that it is this very file even if the path now leads to another.
        // Some filesystems can't bypass the cache; plain reads still work there.
        #[cfg(target_os = "linux")]
        if let Ok(f) = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(format!("/proc/self/fd/{}", self.file.as_raw_fd()))
            && read_row(&f, start, row_bytes, &mut vec![]).is_ok()
        {
            t.file = Arc::new(f);
        }
        for i in 0..THREADS {
            let (tx, rx) = mpsc::channel::<Job>();
            thread::Builder::new().name(format!("iris-table-{i}")).spawn(move || {
                let mut page = vec![];
                for job in rx {
                    let _ = job.reply.send(serve(&job, &mut page));
                }
            })?;
            t.threads.push(tx);
        }
        Ok(t)
    }
}

fn serve(job: &Job, page: &mut Vec<u8>) -> Result<(Vec<u32>, Vec<u8>)> {
    let mut out = Vec::with_capacity(job.reads.len() * job.bytes);
    for &(_, at) in &job.reads {
        out.extend_from_slice(read_row(&job.file, at, job.bytes, page)?);
    }
    Ok((job.reads.iter().map(|r| r.0).collect(), out))
}

/// Reads whole, aligned pages, as direct access requires, and returns the part asked for.
fn read_row<'a>(file: &File, at: u64, bytes: usize, page: &'a mut Vec<u8>) -> Result<&'a [u8]> {
    let first = at / PAGE as u64 * PAGE as u64;
    let skip = (at - first) as usize;
    let len = (skip + bytes).next_multiple_of(PAGE);
    page.resize(page.len().max(len + PAGE), 0);
    let shift = page.as_ptr().align_offset(PAGE);
    let span = &mut page[shift..shift + len];
    let mut got = 0;
    // The last page of a file may be short, which is fine once the row itself has arrived.
    while got < skip + bytes {
        let n = file.read_at(&mut span[got..], first + got as u64).context("reading a table row")?;
        ensure!(n > 0, "the file ends inside a table");
        got += n;
        if got % PAGE != 0 && got < skip + bytes {
            got = got / PAGE * PAGE; // direct reads must start on a page
        }
    }
    Ok(&span[skip..skip + bytes])
}

impl TableReader {
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn cached_bytes(&self) -> usize {
        self.cache.len()
    }

    /// Copies the given rows into `out`, one after another.
    pub fn read(&mut self, rows: &[u64], out: &mut [u8]) -> Result<()> {
        let b = self.row_bytes;
        ensure!(out.len() >= rows.len() * b, "buffer too small for {} rows", rows.len());
        let mut missing: HashMap<u64, Vec<u32>> = HashMap::new();
        for (i, &row) in rows.iter().enumerate() {
            ensure!(row < self.rows, "table row {row} is past the end ({})", self.rows);
            if let Some(&at) = self.index.get(&row) {
                self.held[at].1 = true;
                self.hits += 1;
                out[i * b..][..b].copy_from_slice(&self.cache[at * b..][..b]);
            } else {
                missing.entry(row).or_default().push(i as u32);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        self.misses += missing.len() as u64;
        let missing: Vec<_> = missing.into_iter().collect();
        let (reply, results) = mpsc::channel();
        let used = missing.len().min(THREADS);
        for (t, thread) in self.threads[..used].iter().enumerate() {
            let reads = (t..missing.len()).step_by(used).map(|i| (i as u32, self.start + missing[i].0 * b as u64));
            let job = Job { file: self.file.clone(), reads: reads.collect(), bytes: b, reply: reply.clone() };
            thread.send(job).map_err(|_| anyhow!("a table reader thread died"))?;
        }
        drop(reply);
        for r in results {
            let (which, data) = r?;
            for (i, data) in which.into_iter().zip(data.chunks_exact(b)) {
                let (row, wanted) = &missing[i as usize];
                for &w in wanted {
                    out[w as usize * b..][..b].copy_from_slice(data);
                }
                self.keep(*row, data);
            }
        }
        Ok(())
    }

    /// Caches a row in place of one not used lately.
    fn keep(&mut self, row: u64, data: &[u8]) {
        if self.capacity == 0 {
            return;
        }
        let at = if self.held.len() < self.capacity {
            self.held.push((row, false));
            self.cache.extend_from_slice(data);
            self.held.len() - 1
        } else {
            while std::mem::take(&mut self.held[self.hand].1) {
                self.hand = (self.hand + 1) % self.capacity;
            }
            let at = self.hand;
            self.hand = (self.hand + 1) % self.capacity;
            self.index.remove(&self.held[at].0);
            self.held[at] = (row, false);
            self.cache[at * self.row_bytes..][..self.row_bytes].copy_from_slice(data);
            at
        };
        self.index.insert(row, at);
    }
}
