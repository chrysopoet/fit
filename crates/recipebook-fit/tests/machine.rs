//! The machine adapter keeps the contract of the `Machine` port on the system the tests run on, and
//! reads Linux's memory text on every system.

use recipebook_fit::machine::{parse_meminfo, ThisMachine};
use recipebook_fit::testkit::machine_contract;

#[test]
fn this_machine_keeps_the_contract() {
    machine_contract(&ThisMachine);
}

#[cfg(target_os = "macos")]
#[test]
fn an_available_gpu_reading_is_positive() {
    use recipebook_fit::Machine;
    let memory = ThisMachine.read_memory().unwrap();
    if let Some(limit) = memory.gpu_limit_bytes {
        assert!(limit > 0);
    }
    assert!(memory.total_bytes > 0);
}

#[cfg(any(target_os = "linux", windows))]
#[test]
fn linux_and_windows_state_no_gpu_limit() {
    use recipebook_fit::Machine;
    assert_eq!(ThisMachine.read_memory().unwrap().gpu_limit_bytes, None);
}

#[test]
fn the_total_is_read_from_meminfo_in_kib() {
    let text = "MemTotal:       32768000 kB\nMemFree:         1000 kB\n";
    assert_eq!(parse_meminfo(text).unwrap(), 32_768_000 * 1024);
}

#[test]
fn a_meminfo_without_a_usable_total_is_refused() {
    for text in [
        "",
        "MemFree: 1 kB\n",
        "MemTotal: lots kB\n",
        "MemTotal: 1 MB\n",
        "MemTotal: 1\n",
        "MemTotal: 0 kB\n",
        "MemTotal: 1 kB extra\n",
        "MemTotal: 99999999999999999999 kB\n",
        "MemTotal: 18014398509481984 kB\n",
    ] {
        assert_eq!(
            parse_meminfo(text).unwrap_err().code(),
            "machine_unreadable",
            "{text:?}"
        );
    }
}
