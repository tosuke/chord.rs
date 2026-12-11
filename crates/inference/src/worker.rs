//! Dedicated inference thread owning one resident [`InferenceRuntime`].
//!
//! Exactly one OS thread per [`crate::api::Engine`] constructs the runtime
//! at load time (startup handshake) and executes the whole
//! `analyze_prepared` body inside [`InferenceRuntime::run`]. Tokio
//! `spawn_blocking` threads only rendezvous a job and block for the reply,
//! so the backend weight cache survives whichever blocking thread submitted
//! the request. No `unsafe Send` for GGML types: jobs are boxed
//! `FnOnce(&InferenceRuntime)` closures, and `&Engine` itself is `Send`
//! because the engine is `Sync`.
//!
//! Backpressure stays with the HTTP layer: the job channel is a zero-capacity
//! rendezvous (`sync_channel(0)`), so there is no persistent or excess queue
//! beyond the existing single GPU permit. A dead worker never yields silent
//! success: [`InferenceWorker::run`] returns `Err` and the caller maps it to
//! per-branch errors.
//!
//! Shutdown is graceful: dropping the worker closes the sender, the thread
//! drains nothing (rendezvous holds no backlog), drops the resident runtime
//! and exits, then the drop joins the thread. Field order in `Engine` keeps
//! the worker (and its runtime) ahead of the mmap-backed bundles so the
//! runtime always drops before the mappings that back cache keys.

use crate::ggml::InferenceRuntime;
use std::{
    error::Error,
    sync::{
        Mutex,
        mpsc::{SyncSender, sync_channel},
    },
    thread::JoinHandle,
};

type BoxedJob = Box<dyn FnOnce(&InferenceRuntime) + Send + 'static>;

/// Single-thread GGML executor. `Send + Sync` via mutex-guarded handles;
/// the runtime itself never leaves the owned thread.
pub(crate) struct InferenceWorker {
    tx: Mutex<Option<SyncSender<BoxedJob>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl InferenceWorker {
    /// Spawn the dedicated thread and construct the resident runtime on it.
    /// The startup handshake propagates device validation (`CPU` included)
    /// so an unavailable backend fails [`crate::api::Engine::load`].
    pub(crate) fn spawn(threads: i32) -> Result<Self, Box<dyn Error>> {
        if threads < 1 {
            return Err("threads must be positive".into());
        }
        let (tx, rx) = sync_channel::<BoxedJob>(0);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let handle = std::thread::Builder::new()
            .name("tsumugi-inference".into())
            .spawn(move || {
                let runtime = match InferenceRuntime::new(threads) {
                    Ok(runtime) => {
                        let _ = ready_tx.send(Ok(()));
                        runtime
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.to_string()));
                        return;
                    }
                };
                for job in rx {
                    job(&runtime);
                }
                // `runtime` drops here on the owning thread, before the
                // thread exits and well before the bundle mappings drop.
            })
            .map_err(|error| -> Box<dyn Error> {
                format!("failed to spawn inference thread: {error}").into()
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Mutex::new(Some(tx)),
                handle: Mutex::new(Some(handle)),
            }),
            Ok(Err(message)) => {
                let _ = handle.join();
                Err(message.into())
            }
            Err(_) => {
                let _ = handle.join();
                Err("inference thread failed to start".into())
            }
        }
    }

    /// Rendezvous one job onto the dedicated thread and block for its reply.
    /// No queue builds: `sync_channel(0)` hands off directly to the worker.
    pub(crate) fn run<F, T>(&self, job: F) -> Result<T, String>
    where
        F: FnOnce(&InferenceRuntime) -> T + Send + 'static,
        T: Send + 'static,
    {
        let sender = self
            .tx
            .lock()
            .map_err(|_| "inference worker is unavailable".to_string())?
            .clone();
        let Some(sender) = sender else {
            return Err("inference worker is unavailable".to_string());
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::channel::<T>();
        let boxed: BoxedJob = Box::new(move |runtime| {
            let output = job(runtime);
            let _ = reply_tx.send(output);
        });
        sender
            .send(boxed)
            .map_err(|_| "inference worker is unavailable".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "inference worker is unavailable".to_string())
    }
}

impl Drop for InferenceWorker {
    fn drop(&mut self) {
        // Close the rendezvous first so a parked worker observes disconnect,
        // drops the resident runtime and exits; then join. At Engine drop
        // time no `run` calls are in flight (the engine is `Sync`, so live
        // borrows keep the last `Arc` alive), and clones taken by in-flight
        // `run` calls are short-lived sends, never retained.
        if let Ok(mut guard) = self.tx.lock() {
            guard.take();
        }
        let handle = self
            .handle
            .lock()
            .map(|mut guard| guard.take())
            .ok()
            .flatten();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Backend the test worker must use: the ambient
    /// `TSUMUGI_GGML_DEVICE` choice when set, `CPU` otherwise. Tests read
    /// the variable (never mutate it) and pin assertions to this value so
    /// a GPU-configured environment cannot silently change what they prove.
    fn expected_device() -> String {
        std::env::var("TSUMUGI_GGML_DEVICE").unwrap_or_else(|_| "CPU".to_string())
    }

    /// Re-run the calling test in a child process with
    /// `TSUMUGI_GGML_DEVICE` removed when the ambient environment names a
    /// non-CPU backend, so model-free worker tests always execute against
    /// an explicitly chosen CPU backend without mutating this process'
    /// global environment (no `set_var`/`remove_var`). Returns `true` in
    /// the parent (the caller must return) after asserting the child
    /// passed; `false` means run the assertions inline. Inside the child
    /// (`TSUMUGI_WORKER_CPU_CHILD` set, device var removed)
    /// [`expected_device`] is `CPU`.
    fn rerun_in_cpu_child(test_path: &str) -> bool {
        if std::env::var("TSUMUGI_WORKER_CPU_CHILD").is_ok() {
            return false;
        }
        if !matches!(std::env::var("TSUMUGI_GGML_DEVICE"), Ok(device) if device != "CPU")
        {
            return false;
        }
        let exe = std::env::current_exe().expect("current test executable");
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg(test_path)
            .env_remove("TSUMUGI_GGML_DEVICE")
            .env("TSUMUGI_WORKER_CPU_CHILD", "1")
            .output()
            .expect("spawn child test process");
        assert!(
            output.status.success(),
            "child CPU worker test {test_path} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }

    #[test]
    fn rendezvous_executes_on_worker_thread() {
        if rerun_in_cpu_child("worker::tests::rendezvous_executes_on_worker_thread") {
            return;
        }
        let worker = InferenceWorker::spawn(1).expect("spawn");
        let main = std::thread::current().id();
        let (worker_id, value, device) = worker
            .run(|runtime| {
                (
                    std::thread::current().id(),
                    runtime.run(|| 7 * 6),
                    runtime.device().to_string(),
                )
            })
            .expect("run");
        assert_ne!(worker_id, main);
        assert_eq!(value, 42);
        // Explicit backend choice: the runtime reports exactly the backend
        // the environment selected, never an assumed default.
        assert_eq!(device, expected_device());
    }

    #[test]
    fn sequential_jobs_reuse_the_same_thread() {
        if rerun_in_cpu_child("worker::tests::sequential_jobs_reuse_the_same_thread") {
            return;
        }
        let worker = InferenceWorker::spawn(1).expect("spawn");
        let first = worker.run(|_| std::thread::current().id()).expect("first");
        let second = worker.run(|_| std::thread::current().id()).expect("second");
        assert_eq!(first, second);
        // Trivial closures allocate no weights: stats are readable and
        // unchanged on every backend.
        let before = worker.run(|runtime| runtime.stats()).expect("stats");
        worker.run(|runtime| runtime.run(|| {})).expect("noop");
        let after = worker.run(|runtime| runtime.stats()).expect("stats");
        assert_eq!(
            (after.hits, after.misses, after.upload_bytes),
            (before.hits, before.misses, before.upload_bytes)
        );
    }

    #[test]
    fn spawn_rejects_nonpositive_threads() {
        assert!(InferenceWorker::spawn(0).is_err());
    }

    #[test]
    fn worker_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<InferenceWorker>();
    }

    #[test]
    fn cpu_model_free_worker_uses_cpu_backend() {
        // Model-free and graph-free: only threading, rendezvous, device
        // selection and stats. The shared helper re-runs this test in a
        // CPU-explicit child process when the ambient environment names a
        // GPU backend.
        if rerun_in_cpu_child("worker::tests::cpu_model_free_worker_uses_cpu_backend") {
            return;
        }
        let worker = InferenceWorker::spawn(1).expect("spawn CPU worker");
        let device = worker.run(|runtime| runtime.device().to_string()).expect("run");
        assert_eq!(device, "CPU");
        assert!(!worker.run(|runtime| runtime.is_resident()).expect("run"));
        let before = worker.run(|runtime| runtime.stats()).expect("run");
        worker.run(|runtime| runtime.run(|| {})).expect("run");
        let after = worker.run(|runtime| runtime.stats()).expect("run");
        assert_eq!(
            (before.hits, before.misses, before.upload_bytes),
            (0, 0, 0)
        );
        assert_eq!(
            (after.hits, after.misses, after.upload_bytes),
            (0, 0, 0)
        );
    }

    #[test]
    fn drop_closes_rendezvous_and_joins_thread() {
        // Lifecycle guarantee: dropping an idle worker must return. `Drop`
        // closes the zero-capacity rendezvous first (so the parked thread
        // observes disconnect, drops the resident runtime and exits) and
        // only then joins. Reversing that order would deadlock: the join
        // would wait on a thread still parked in `recv` with the sender
        // still alive. A second worker spawning and running afterwards
        // proves the first thread fully tore down instead of leaking.
        if rerun_in_cpu_child("worker::tests::drop_closes_rendezvous_and_joins_thread") {
            return;
        }
        {
            let worker = InferenceWorker::spawn(1).expect("spawn");
            worker.run(|runtime| runtime.run(|| {})).expect("run");
        }
        let worker = InferenceWorker::spawn(1).expect("respawn");
        let device = worker.run(|runtime| runtime.device().to_string()).expect("run");
        assert_eq!(device, expected_device());
    }
}
