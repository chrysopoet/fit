//! The adapter of the `Machine` port: the machine's total memory on macOS, Linux and
//! Windows, and on macOS the memory Metal says the GPU may use.
//!
//! On Linux and Windows a separate GPU's memory is not read, so no GPU limit is stated, and the
//! budget is the system's memory.

use crate::{Budget, Error, Machine, MachineMemory, Result};

/// Why the selected budget has its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetSource {
    /// The caller supplied a byte count and no probe ran.
    Explicit,
    /// The lower of physical memory and the stated GPU working set.
    WorkingSet,
    /// No GPU device was available to query.
    NoDevice,
    /// The system returned no usable GPU working set.
    Unreadable,
    /// The platform adapter reads physical memory only.
    PhysicalOnly,
}

/// Resolve the budget without consulting the hardware for an explicit value.
pub fn budget(given: Option<u64>) -> Result<(Budget, BudgetSource)> {
    resolve(given, probe)
}

fn resolve(
    given: Option<u64>,
    probe: impl FnOnce() -> Result<(MachineMemory, BudgetSource)>,
) -> Result<(Budget, BudgetSource)> {
    if let Some(bytes) = given {
        return Ok((Budget::given(bytes)?, BudgetSource::Explicit));
    }
    let (memory, source) = probe()?;
    Ok((Budget::of(memory)?, source))
}

#[cfg(not(target_os = "macos"))]
fn probe() -> Result<(MachineMemory, BudgetSource)> {
    Ok((system::read_memory()?, BudgetSource::PhysicalOnly))
}

#[cfg(target_os = "macos")]
fn probe() -> Result<(MachineMemory, BudgetSource)> {
    system::probe()
}

#[cfg(any(test, target_os = "macos"))]
fn reading(total_bytes: u64, limit: Option<u64>) -> (MachineMemory, BudgetSource) {
    let source = match limit {
        None => BudgetSource::NoDevice,
        Some(0) => BudgetSource::Unreadable,
        Some(_) => BudgetSource::WorkingSet,
    };
    (
        MachineMemory {
            total_bytes,
            gpu_limit_bytes: limit.filter(|n| *n > 0),
        },
        source,
    )
}

/// The machine this program runs on.
#[derive(Debug, Clone, Copy, Default)]
pub struct ThisMachine;

impl Machine for ThisMachine {
    fn read_memory(&self) -> Result<MachineMemory> {
        system::read_memory()
    }
}

/// The total memory in a Linux `/proc/meminfo` text, in bytes. It is read from the `MemTotal` line,
/// which the kernel gives in KiB.
pub fn parse_meminfo(text: &str) -> Result<u64> {
    let unreadable = |detail: &str| Error::MachineUnreadable {
        detail: format!("/proc/meminfo: {detail}"),
    };
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))
        .ok_or_else(|| unreadable("no MemTotal line"))?;
    let mut parts = line.split_whitespace();
    let kib: u64 = parts
        .next()
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| unreadable("MemTotal is not a number"))?;
    if parts.next() != Some("kB") || parts.next().is_some() {
        return Err(unreadable("MemTotal is not given in kB"));
    }
    kib.checked_mul(1024)
        .filter(|b| *b > 0)
        .ok_or_else(|| unreadable("MemTotal is out of range"))
}

#[cfg(target_os = "macos")]
mod system {
    use crate::{Error, MachineMemory, Result};
    use objc2_foundation::NSProcessInfo;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

    pub fn read_memory() -> Result<MachineMemory> {
        probe().map(|(memory, _)| memory)
    }

    pub fn probe() -> Result<(MachineMemory, super::BudgetSource)> {
        let total_bytes = NSProcessInfo::processInfo().physicalMemory();
        if total_bytes == 0 {
            return Err(Error::MachineUnreadable {
                detail: "the system gave no physical memory".into(),
            });
        }
        // A Mac with no Metal device states no GPU limit; the budget is then the total.
        let gpu_limit_bytes =
            MTLCreateSystemDefaultDevice().map(|device| device.recommendedMaxWorkingSetSize());
        Ok(super::reading(total_bytes, gpu_limit_bytes))
    }
}

#[cfg(target_os = "linux")]
mod system {
    use crate::{Error, MachineMemory, Result};

    pub fn read_memory() -> Result<MachineMemory> {
        let text =
            std::fs::read_to_string("/proc/meminfo").map_err(|e| Error::MachineUnreadable {
                detail: format!("/proc/meminfo: {e}"),
            })?;
        Ok(MachineMemory {
            total_bytes: super::parse_meminfo(&text)?,
            gpu_limit_bytes: None,
        })
    }
}

#[cfg(windows)]
mod system {
    use crate::{Error, MachineMemory, Result};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    /// Held for each read. Wine's `GlobalMemoryStatusEx` keeps its answer for a second, and gives
    /// a reader that comes while the first is still reading the empty answer it has not filled yet.
    static READING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub fn read_memory() -> Result<MachineMemory> {
        let _reading = READING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: MEMORYSTATUSEX is plain data, so all zeros is a valid value; dwLength is set to
        // its size as the call requires, and the pointer is to a live local for the whole call.
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok == 0 || status.ullTotalPhys == 0 {
            return Err(Error::MachineUnreadable {
                detail: format!(
                    "GlobalMemoryStatusEx failed: {}",
                    std::io::Error::last_os_error()
                ),
            });
        }
        Ok(MachineMemory {
            total_bytes: status.ullTotalPhys,
            gpu_limit_bytes: None,
        })
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
mod system {
    use crate::{Error, MachineMemory, Result};

    pub fn read_memory() -> Result<MachineMemory> {
        Err(Error::MachineUnreadable {
            detail: "this system is not one recipebook-fit supports".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_depend_on_readings_and_explicit_budgets_skip_the_probe() {
        for (limit, expected, bytes) in [
            (None, BudgetSource::NoDevice, 100),
            (Some(0), BudgetSource::Unreadable, 100),
            (Some(60), BudgetSource::WorkingSet, 60),
            (Some(150), BudgetSource::WorkingSet, 100),
        ] {
            let (budget, source) = resolve(None, || Ok(reading(100, limit))).unwrap();
            assert_eq!((source, budget.bytes), (expected, bytes));
        }
        let (budget, source) = resolve(Some(70), || panic!("unexpected probe")).unwrap();
        assert_eq!((source, budget.bytes), (BudgetSource::Explicit, 70));
    }
}
