//! A single GPU owner. The HTTP side keeps each prepared input until a complete
//! response arrives. Blocking pipe writes must never occupy the watchdog.
use std::{
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use tsumugi_ggml::{
    api::{Engine, PreparedAnalysis},
    progress::{self, Stage},
};

#[derive(Clone, Copy)]
pub struct Limits {
    pub window: Duration,
    pub stem: Duration,
    pub stack: Duration,
}

fn progress_event(stage: Option<Stage>) {
    let name = match stage {
        Some(Stage::Window) => "window",
        Some(Stage::Stem) => "stem",
        Some(Stage::Stack) => "stack",
        None => "end",
    };
    println!("{name}");
}

// Only used in the disposable worker. Its parent may disappear while a
// driver call is stuck. exit(3) runs GGML static destructors with resident
// weights still live, which aborts on Metal. Skip all user-space cleanup.
#[cfg(unix)]
fn exit_worker(code: i32) -> ! {
    unsafe extern "C" {
        fn _exit(status: std::ffi::c_int) -> !;
    }
    // SAFETY: POSIX _exit accepts any status and never returns.
    unsafe { _exit(code) }
}

#[cfg(not(unix))]
use std::process::exit as exit_worker;

// stdout is reserved for newline-delimited control messages and JSON. Rust's
// stdout lock keeps a report from interleaving with another song's stage.
pub fn run(engine: Engine) -> ! {
    let engine = Arc::new(engine);
    progress::install(progress_event);
    println!(
        "ready {}",
        engine.inference_slots()
    );
    let mut input = BufReader::new(io::stdin().lock());
    loop {
        let mut id = [0; 8];
        if input.read_exact(&mut id).is_err() {
            // Parent disappeared, possibly during a stuck driver call. Avoid
            // joining the GPU thread in Engine::drop.
            exit_worker(0);
        }
        let id = u64::from_le_bytes(id);
        let prepared = PreparedAnalysis::read_from(&mut input).unwrap_or_else(|_| exit_worker(1));
        let engine = engine.clone();
        // Parent inference permits bound these coordinators to two. A panic
        // must close the pipe rather than leave the parent waiting for a job.
        thread::spawn(move || {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let report = engine.analyze_prepared(prepared);
                let empty = report.results.is_empty();
                let json = serde_json::to_string(&report).unwrap();
                println!("done {id} {empty} {json}");
            }))
            .is_err()
            {
                exit_worker(1);
            }
        });
    }
}

type Input = (u64, Arc<PreparedAnalysis>);
type Reply = (bool, String);
struct Job {
    input: Input,
    reply: Sender<Reply>,
    retried: bool,
}

enum Event {
    Submit(Arc<PreparedAnalysis>, Sender<Reply>),
    Line(u64, String),
    Closed(u64),
    Shutdown,
}

pub struct Supervisor {
    tx: Sender<Event>,
    handle: Option<thread::JoinHandle<()>>,
    pub slots: usize,
}

impl Supervisor {
    pub fn start(mut command: Command, limits: Limits) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let worker = Worker::spawn(&mut command, 1, &tx)?;
        let slots = worker.metadata;
        let events = tx.clone();
        let handle = thread::spawn(move || supervise(command, worker, limits, events, rx));
        Ok(Self {
            tx,
            handle: Some(handle),
            slots,
        })
    }

    pub fn analyze(&self, input: PreparedAnalysis) -> Option<Reply> {
        let (tx, rx) = mpsc::channel();
        self.tx.send(Event::Submit(Arc::new(input), tx)).ok()?;
        rx.recv().ok()
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        let _ = self.tx.send(Event::Shutdown);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct Worker {
    child: Child,
    input: Sender<Input>,
    metadata: usize,
}

impl Worker {
    fn spawn(command: &mut Command, generation: u64, events: &Sender<Event>) -> io::Result<Self> {
        #[cfg(test)]
        command.env("TEST_WORKER_GENERATION", generation.to_string());
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut out = BufReader::new(child.stdout.take().unwrap()).lines();
        let mut pipe = BufWriter::new(child.stdin.take().unwrap());
        let (input, jobs) = mpsc::channel::<Input>();
        let mut worker = Self {
            child,
            input,
            metadata: 0,
        };
        let (ready, startup) = mpsc::channel();
        let reader = events.clone();
        thread::spawn(move || {
            if let Some(Ok(line)) = out.next() {
                let _ = ready.send(line);
                for line in out.map_while(Result::ok) {
                    if reader.send(Event::Line(generation, line)).is_err() {
                        return;
                    }
                }
            }
            drop(ready);
            let _ = reader.send(Event::Closed(generation));
        });
        let line = startup
            .recv_timeout(Duration::from_secs(120))
            .map_err(|e| io::Error::other(format!("GPU worker startup failed: {e}")))?;
        worker.metadata = line
            .strip_prefix("ready ")
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&slots| slots > 0 && slots <= tokio::sync::Semaphore::MAX_PERMITS)
            .ok_or_else(|| io::Error::other("invalid GPU worker handshake"))?;
        let writer = events.clone();
        thread::spawn(move || {
            for (id, prepared) in jobs {
                if pipe
                    .write_all(&id.to_le_bytes())
                    .and_then(|_| prepared.write_to(&mut pipe))
                    .and_then(|_| pipe.flush())
                    .is_err()
                {
                    let _ = writer.send(Event::Closed(generation));
                    return;
                }
            }
        });
        eprintln!(
            "gpu-worker: ready generation={generation} pid={}",
            worker.child.id()
        );
        Ok(worker)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        if let Err(err) = self.child.wait() {
            eprintln!("gpu-worker: wait failed: {err}");
        }
    }
}

fn supervise(
    mut command: Command,
    initial: Worker,
    limits: Limits,
    tx: Sender<Event>,
    rx: Receiver<Event>,
) {
    let metadata = initial.metadata;
    let mut worker = Some(initial);
    let mut generation = 1;
    let mut next_id = 0;
    let mut pending = Vec::<Job>::new();
    let mut stage: Option<(&str, Instant, Duration)> = None;
    loop {
        let event = match stage {
            Some((name, start, limit)) => {
                match rx.recv_timeout(limit.saturating_sub(start.elapsed())) {
                    Ok(event) => event,
                    Err(_) => {
                        eprintln!(
                            "gpu-worker: timeout generation={generation} stage={name} elapsed_ms={}",
                            start.elapsed().as_millis()
                        );
                        Event::Closed(generation)
                    }
                }
            }
            None => match rx.recv() {
                Ok(event) => event,
                Err(_) => break,
            },
        };
        match event {
            Event::Shutdown => break,
            Event::Submit(input, reply) => {
                next_id += 1;
                let job = Job {
                    input: (next_id, input),
                    reply,
                    retried: false,
                };
                if let Some(w) = &worker {
                    // A failed writer also sends Closed.
                    let _ = w.input.send(job.input.clone());
                }
                pending.push(job);
            }
            Event::Line(g, line) if g == generation && worker.is_some() => match line.as_str() {
                "window" => stage = Some(("window", Instant::now(), limits.window)),
                "stem" => stage = Some(("stem", Instant::now(), limits.stem)),
                "stack" => stage = Some(("stack", Instant::now(), limits.stack)),
                "end" => stage = None,
                _ => {
                    if let Some((id, empty, json)) = parse_report(&line)
                        && let Some(i) = pending.iter().position(|j| j.input.0 == id)
                    {
                        let job = pending.remove(i);
                        let _ = job.reply.send((empty, json.to_owned()));
                    } else {
                        eprintln!("gpu-worker: invalid control message");
                        let _ = tx.send(Event::Closed(g));
                    }
                }
            },
            Event::Closed(g) if g == generation && worker.is_some() => {
                stage = None;
                eprintln!(
                    "gpu-worker: stopping generation={generation} pending={}",
                    pending.len()
                );
                drop(worker.take());
                generation += 1;
                pending.retain_mut(|job| {
                    let retry = !job.retried;
                    eprintln!("gpu-worker: interrupted job={} retry={retry}", job.input.0);
                    job.retried = true;
                    retry
                });
            }
            _ => continue, // A late EOF or write failure from a reaped child.
        }
        if worker.is_none() && !pending.is_empty() {
            match Worker::spawn(&mut command, generation, &tx) {
                Ok(w) if w.metadata == metadata => {
                    for job in &pending {
                        let _ = w.input.send(job.input.clone());
                    }
                    worker = Some(w);
                }
                result => {
                    match result {
                        Err(e) => eprintln!("gpu-worker: restart failed: {e}"),
                        Ok(_) => eprintln!("gpu-worker: model capabilities changed"),
                    }
                    generation += 1;
                    pending.clear();
                }
            }
        }
    }
}

fn parse_report(line: &str) -> Option<(u64, bool, &str)> {
    let rest = line.strip_prefix("done ")?;
    let (id, rest) = rest.split_once(' ')?;
    let (empty, json) = rest.split_once(' ')?;
    Some((id.parse().ok()?, empty.parse().ok()?, json))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use tsumugi_ggml::{api::Preparer, audio::Audio};

    fn input() -> PreparedAnalysis {
        let audio = Audio::from_interleaved(vec![0.0], 1, 24000).unwrap();
        Preparer.prepare(&audio, &[])
    }

    // Consume exactly one empty job per read. A builtin read on an empty
    // pipe simulates a hung driver without leaving a grandchild behind.
    fn fake(script: &str) -> Supervisor {
        let mut bytes = vec![];
        input().write_to(&mut bytes).unwrap();
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(format!(
            r#"
            take() {{ dd bs=1 count={} of=/dev/null 2>/dev/null; }}
            echo ready 2
            {script}
        "#,
            bytes.len() + 8
        ));
        let limit = Duration::from_millis(100);
        Supervisor::start(
            cmd,
            Limits {
                window: limit,
                stem: limit,
                stack: limit,
            },
        )
        .unwrap()
    }

    fn submit(worker: &Supervisor) -> Receiver<Reply> {
        let (tx, rx) = mpsc::channel();
        worker
            .tx
            .send(Event::Submit(Arc::new(input()), tx))
            .unwrap();
        rx
    }

    #[test]
    fn retries_both_unfinished_jobs_and_routes_out_of_order_reports() {
        let worker = fake(
            r#"
            take
            take
            if [ "$TEST_WORKER_GENERATION" = 1 ]; then
                echo stack
                read -r unused
            else
                echo window
                echo end
                sleep 0.2
                echo 'done 2 true {}'
                echo 'done 1 false {"ok":1}'
                read -r unused
            fi
        "#,
        );
        let first = submit(&worker);
        let second = submit(&worker);
        let wait = Duration::from_secs(5);
        assert_eq!(
            first.recv_timeout(wait).unwrap(),
            (false, r#"{"ok":1}"#.into())
        );
        assert_eq!(second.recv_timeout(wait).unwrap(), (true, "{}".into()));
    }

    #[test]
    fn completed_job_survives_a_peer_failure() {
        let worker = fake(
            r#"
            take
            if [ "$TEST_WORKER_GENERATION" = 2 ]; then
                echo 'done 2 false {}'
                read -r unused
            fi
            echo 'done 1 false {"complete":true}'
            take
            exit 1
        "#,
        );
        let first = submit(&worker);
        let second = submit(&worker);
        let wait = Duration::from_secs(5);
        assert_eq!(
            first.recv_timeout(wait).unwrap(),
            (false, r#"{"complete":true}"#.into())
        );
        assert_eq!(second.recv_timeout(wait).unwrap(), (false, "{}".into()));
    }

    #[test]
    fn repeated_stall_or_exit_ends_request() {
        for script in ["take; echo stem; read -r unused", "take; exit 1"] {
            let worker = fake(script);
            assert_eq!(
                submit(&worker).recv_timeout(Duration::from_secs(5)),
                Err(mpsc::RecvTimeoutError::Disconnected)
            );
        }
    }
}
