//! Opt-in timing of every system run, for profilers.
//!
//! With no sink installed, each run pays one relaxed atomic load. With one
//! installed, the executor reads the clock around the system and hands the
//! sink the system and its wall time. The sink is called on whichever thread
//! ran the system, possibly several at once, so it must be thread-safe and
//! cheap: it runs once per system per schedule run.

use core::sync::atomic::{AtomicPtr, Ordering};

use bevy_platform::time::Instant;

use crate::{system::System, world::WorldId};

/// What a timed stretch of a system's work was.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SystemTimingKind {
    /// The system's body.
    Run,
    /// Applying the commands and other buffers the system deferred, at a
    /// sync point after it ran.
    ApplyDeferred,
    /// A run that ran whole schedules of its own (`Main::run_main` runs every
    /// main-world schedule): its time includes every system those schedules
    /// ran, which are reported themselves, so adding it to theirs counts the
    /// same time twice.
    RunsSchedules,
}

/// Receives one finished stretch of a system's work: the system, what the
/// stretch was, the world it ran in, and how long it took, in nanoseconds.
pub type SystemTimingSink = fn(&dyn System<In = (), Out = ()>, SystemTimingKind, WorldId, u64);

static SINK: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Installs `sink` to receive the timing of every system run in every
/// schedule, or removes it with `None`.
pub fn set_system_timing_sink(sink: Option<SystemTimingSink>) {
    let ptr = sink.map_or(core::ptr::null_mut(), |f| f as *mut ());
    SINK.store(ptr, Ordering::Release);
}

#[cfg(feature = "std")]
std::thread_local! {
    /// One entry per timed run in progress on this thread, innermost last:
    /// whether a schedule has run inside it. A system that runs schedules
    /// does so on its own thread, before the schedule's executor hands
    /// systems to other threads.
    static RUNNING: core::cell::RefCell<alloc::vec::Vec<bool>> =
        const { core::cell::RefCell::new(alloc::vec::Vec::new()) };
}

/// Notes that a schedule is starting, so the run in progress on this thread
/// (if any) is reported as [`SystemTimingKind::RunsSchedules`].
#[inline]
pub(crate) fn schedule_started() {
    #[cfg(feature = "std")]
    if !SINK.load(Ordering::Relaxed).is_null() {
        RUNNING.with_borrow_mut(|running| {
            if let Some(top) = running.last_mut() {
                *top = true;
            }
        });
    }
}

/// The clock reading to time a run from, when a sink is installed.
#[inline]
pub(super) fn start() -> Option<Instant> {
    if SINK.load(Ordering::Relaxed).is_null() {
        None
    } else {
        #[cfg(feature = "std")]
        RUNNING.with_borrow_mut(|running| running.push(false));
        Some(Instant::now())
    }
}

/// Reports the stretch that began at `started` to the sink.
#[inline]
pub(super) fn finish(
    started: Option<Instant>,
    system: &dyn System<In = (), Out = ()>,
    kind: SystemTimingKind,
    world: WorldId,
) {
    let Some(started) = started else {
        return;
    };
    let elapsed = started.elapsed();
    #[cfg(feature = "std")]
    let kind = match RUNNING.with_borrow_mut(alloc::vec::Vec::pop) {
        Some(true) => SystemTimingKind::RunsSchedules,
        _ => kind,
    };
    let ptr = SINK.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    // SAFETY: `SINK` only ever holds null or a `SystemTimingSink` stored by
    // `set_system_timing_sink`, and function pointers are pointer-sized.
    let sink: SystemTimingSink = unsafe { core::mem::transmute::<*mut (), SystemTimingSink>(ptr) };
    sink(system, kind, world, elapsed.as_nanos() as u64);
}
