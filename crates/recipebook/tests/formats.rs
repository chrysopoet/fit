//! `Formats` picks the adapter that accepts a path, and tells a missing path from a foreign one.

use std::path::Path;

use recipebook::{Formats, ModelFile};
use recipebook_testkit::{dense_facts, id, FakeFiles};

fn two() -> Formats {
    let first = FakeFiles::new();
    first.put("/m/a.gguf", &id('a'), dense_facts(2));
    let second = FakeFiles::new();
    second.put("/m/folder", &id('b'), dense_facts(5));
    Formats::new().with(first).with(second)
}

#[test]
fn a_path_goes_to_the_first_adapter_that_accepts_it() {
    let formats = two();
    assert_eq!(formats.identify(Path::new("/m/a.gguf")).unwrap(), id('a'));
    assert_eq!(formats.identify(Path::new("/m/folder")).unwrap(), id('b'));
    assert_eq!(
        formats.read(Path::new("/m/folder")).unwrap(),
        dense_facts(5)
    );
    assert_eq!(
        formats.stamp(Path::new("/m/a.gguf")).unwrap().size_bytes,
        1_000
    );
    assert!(formats.accepts(Path::new("/m/folder")).unwrap());
}

#[test]
fn the_order_decides_when_two_adapters_accept_one_path() {
    let (a, b) = (FakeFiles::new(), FakeFiles::new());
    a.put("/m/x", &id('a'), dense_facts(1));
    b.put("/m/x", &id('b'), dense_facts(1));
    assert_eq!(
        Formats::new()
            .with(a)
            .with(b)
            .identify(Path::new("/m/x"))
            .unwrap(),
        id('a')
    );
}

#[test]
fn a_path_no_adapter_accepts_is_an_unsupported_format() {
    let formats = Formats::new().with(FakeFiles::new());
    // The fakes accept only what they hold, and report a refusal as an unreadable file, so a path
    // they hold none of is a refusal and not an error.
    assert!(!formats.accepts(Path::new("/m/other")).unwrap());
    assert_eq!(
        formats.read(Path::new("/m/other")).unwrap_err().code(),
        "unsupported_format"
    );
    assert_eq!(
        Formats::new().read(Path::new("/m/x")).unwrap_err().code(),
        "unsupported_format",
        "no formats at all"
    );
}

#[test]
fn an_adapter_that_cannot_look_at_a_path_stops_the_search_with_its_error() {
    let broken = FakeFiles::new();
    broken.refuse(true);
    let formats = Formats::new().with(broken).with(FakeFiles::new());
    assert_eq!(
        formats.read(Path::new("/m/x")).unwrap_err().code(),
        "unreadable_file"
    );
}
