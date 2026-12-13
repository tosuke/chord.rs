//! Request-local inference timings. Only the resident job installs the
//! current recorder. CPU tasks receive an explicit clone of the same handle.
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fmt::Write,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Summary,
    Detail,
    Graph,
}

fn parse(value: &str) -> Mode {
    match value {
        "" | "0" | "off" => Mode::Off,
        "detail" => Mode::Detail,
        "graph" => Mode::Graph,
        _ => Mode::Summary,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(&std::env::var("TSUMUGI_TIMINGS").unwrap_or_default()))
}

pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}
pub(crate) fn graph_enabled() -> bool {
    mode() == Mode::Graph
}

#[derive(Default)]
struct Metric {
    count: usize,
    total: Duration,
    max: Duration,
    slowest: usize,
    frames: usize,
    batch: usize,
}

struct Record {
    id: u64,
    start: Instant,
    detail: bool,
    metrics: Mutex<BTreeMap<&'static str, Metric>>,
}

#[derive(Clone, Default)]
pub(crate) struct Timings(Option<Arc<Record>>);

thread_local! {
    static CURRENT: RefCell<Timings> = const { RefCell::new(Timings(None)) };
}

pub(crate) fn sample(name: &'static str, frames: usize, batch: usize, elapsed: Duration) {
    CURRENT.with_borrow(|t| t.record(name, frames, batch, elapsed));
}

// GGML also writes directly to stderr outside Rust's stream lock. Build
// the entire line first so it can be emitted in one write, newline included.
pub(crate) fn emit(mut line: String) {
    use std::io::Write;
    line.push('\n');
    let _ = std::io::stderr().lock().write_all(line.as_bytes());
}

fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1000.
}

impl Timings {
    pub(crate) fn new() -> Self {
        Self::with_mode(mode())
    }

    fn with_mode(mode: Mode) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self((mode != Mode::Off).then(|| {
            Arc::new(Record {
                id: NEXT.fetch_add(1, Ordering::Relaxed),
                start: Instant::now(),
                detail: matches!(mode, Mode::Detail | Mode::Graph),
                metrics: Mutex::default(),
            })
        }))
    }

    pub(crate) fn scope<T>(&self, work: impl FnOnce() -> T) -> T {
        struct Restore(Timings);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.set(std::mem::take(&mut self.0));
            }
        }
        let _guard = Restore(CURRENT.replace(self.clone()));
        work()
    }

    pub(crate) fn stage(&self, name: &'static str, elapsed: Duration) {
        self.record(name, 0, 0, elapsed);
    }

    fn record(&self, name: &'static str, frames: usize, batch: usize, elapsed: Duration) {
        let Some(record) = &self.0 else { return };
        let index = {
            let mut metrics = record.metrics.lock().unwrap();
            let metric = metrics.entry(name).or_default();
            metric.count += 1;
            metric.total += elapsed;
            if metric.count == 1 || elapsed > metric.max {
                metric.max = elapsed;
                metric.slowest = metric.count;
                metric.frames = frames;
                metric.batch = batch;
            }
            metric.count
        };
        if record.detail {
            emit(format!(
                "stage: request={} name={name} index={index} frames={frames} batch={batch} elapsed_ms={:.1} end_ms={:.1}",
                record.id,
                ms(elapsed),
                ms(record.start.elapsed())
            ));
        }
    }

    pub(crate) fn summary(&self) -> Option<String> {
        let record = self.0.as_ref()?;
        let mut out = format!("request={}", record.id);
        for (name, m) in record.metrics.lock().unwrap().iter() {
            write!(out, " {name}_ms={:.1}", ms(m.total)).unwrap();
            if m.frames > 0 || *name == "crop_wait" {
                write!(
                    out,
                    " {name}_count={} {name}_max_ms={:.1} {name}_max_index={}",
                    m.count,
                    ms(m.max),
                    m.slowest
                )
                .unwrap();
                if m.frames > 0 {
                    write!(
                        out,
                        " {name}_max_frames={} {name}_max_batch={}",
                        m.frames, m.batch
                    )
                    .unwrap();
                }
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_requests_keep_independent_totals_and_max_shapes() {
        let first = Timings::with_mode(Mode::Summary);
        let second = Timings::with_mode(Mode::Summary);
        let cpu = first.clone();
        let task = std::thread::spawn(move || cpu.stage("heads", Duration::from_millis(88)));
        first.scope(|| {
            sample("stem", 1500, 3, Duration::from_millis(20));
            second.scope(|| sample("stem", 1500, 2, Duration::from_millis(999)));
            sample("stem", 1500, 1, Duration::from_millis(35));
        });
        task.join().unwrap();
        let a = first.summary().unwrap();
        assert!(a.contains("heads_ms=88.0"));
        assert!(a.contains("stem_ms=55.0 stem_count=2 stem_max_ms=35.0 stem_max_index=2 stem_max_frames=1500 stem_max_batch=1"));
        assert!(
            second
                .summary()
                .unwrap()
                .contains("stem_ms=999.0 stem_count=1")
        );
        assert!(Timings::with_mode(parse("0")).summary().is_none());
    }
}
