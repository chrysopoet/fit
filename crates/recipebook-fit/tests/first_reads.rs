//! The first reads of the machine's memory in a process, made on many threads at once. It is a
//! test program of its own, so that no other test has read the memory before it: Wine's
//! `GlobalMemoryStatusEx` keeps its first answer for a second, and gave a reader that came while
//! the first was still reading the empty answer it had not filled yet.

use recipebook_fit::machine::ThisMachine;
use recipebook_fit::Machine;

/// Readers on many threads at once each get the machine's total.
#[test]
fn readers_on_many_threads_at_once_each_get_the_total() {
    let barrier = std::sync::Barrier::new(16);
    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..16)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    ThisMachine.read_memory()
                })
            })
            .collect();
        for reader in readers {
            let memory = reader
                .join()
                .unwrap()
                .expect("the machine's memory is read");
            assert!(memory.total_bytes > 0, "a machine has memory");
        }
    });
}
