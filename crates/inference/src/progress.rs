//! GPU inference stage progress notifications.
//!
//! A GPU child installs one callback at startup. Each marked inference stage
//! reports its start and clears the active stage when the scope exits,
//! including when inference returns an error.

use std::sync::OnceLock;

/// A GPU operation that can be reported to the supervising process.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stage {
    Window,
    Stem,
    Stack,
}

static CALLBACK: OnceLock<fn(Option<Stage>)> = OnceLock::new();

/// Install the process-wide stage callback once, before GPU inference starts.
pub fn install(callback: fn(Option<Stage>)) {
    assert!(
        CALLBACK.set(callback).is_ok(),
        "GPU progress callback was already installed"
    );
}

/// Begin a marked stage and clear it on scope exit.
pub(crate) fn begin(stage: Stage) -> StageGuard {
    let callback = CALLBACK.get().copied();
    if let Some(callback) = callback {
        callback(Some(stage));
    }
    StageGuard { callback }
}

pub(crate) struct StageGuard {
    callback: Option<fn(Option<Stage>)>,
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        if let Some(callback) = self.callback {
            callback(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static EVENTS: RefCell<Vec<Option<Stage>>> = const { RefCell::new(Vec::new()) };
    }

    fn record(stage: Option<Stage>) {
        EVENTS.with_borrow_mut(|events| events.push(stage));
    }

    #[test]
    fn guard_clears_progress_after_success_and_error() {
        install(record);
        {
            let _stage = begin(Stage::Window);
        }
        let result: Result<(), ()> = (|| {
            let _stage = begin(Stage::Stem);
            Err(())
        })();
        assert!(result.is_err());
        EVENTS.with_borrow(|events| {
            assert_eq!(
                *events,
                [Some(Stage::Window), None, Some(Stage::Stem), None,]
            );
        });
    }
}
