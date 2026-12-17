//! The folder store passes the store contract, and keeps its promises about files.

use std::fs;
use std::path::Path;
use std::thread;

use recipebook::{Error, ProfileStore};
use recipebook_fs::{location, FsStore, DIR_VARIABLE};
use recipebook_testkit::{id, speed, store_contract};

#[test]
fn the_folder_store_passes_the_store_contract() {
    let dirs = std::cell::RefCell::new(Vec::new());
    store_contract(|| {
        let dir = tempfile::tempdir().unwrap();
        let store = FsStore::open(&dir.path().join("store")).unwrap();
        dirs.borrow_mut().push(dir);
        store
    });
}

#[test]
fn what_is_kept_survives_opening_the_store_again() {
    let dir = tempfile::tempdir().unwrap();
    FsStore::open(dir.path())
        .unwrap()
        .append(&id('a'), &speed(40.5, "m5", "f16", 7))
        .unwrap();
    let again = FsStore::open(dir.path()).unwrap();
    assert_eq!(
        again.read(&id('a')).unwrap().unwrap().records,
        vec![speed(40.5, "m5", "f16", 7)],
        "a float stays a float"
    );
}

#[test]
fn two_writers_at_once_lose_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().to_path_buf();
    let handles: Vec<_> = (0..8)
        .map(|t| {
            let path = path.clone();
            thread::spawn(move || {
                let store = FsStore::open(&path).unwrap();
                for i in 0..10u64 {
                    store
                        .append(&id('a'), &speed(1.0, "m5", "f16", t * 100 + i))
                        .unwrap();
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(
        FsStore::open(&path)
            .unwrap()
            .read(&id('a'))
            .unwrap()
            .unwrap()
            .records
            .len(),
        80
    );
}

#[cfg(unix)]
#[test]
fn files_and_folders_are_private_to_their_owner() {
    use recipebook_testkit::dense_facts;
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(&dir.path().join("s")).unwrap();
    store.keep_file(&id('a'), &dense_facts(2)).unwrap();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir.path().join("s")), 0o700);
    assert_eq!(mode(&dir.path().join("s/models")), 0o700);
    assert_eq!(
        mode(
            &dir.path()
                .join("s/models")
                .join(format!("{}.json", id('a')))
        ),
        0o600
    );
}

#[test]
fn no_temporary_file_is_left_behind() {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    store.append(&id('a'), &speed(1.0, "m", "f16", 1)).unwrap();
    let names: Vec<_> = fs::read_dir(dir.path().join("models"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(names, vec![format!("{}.json", id('a'))]);
}

fn model_file(dir: &Path) -> std::path::PathBuf {
    dir.join("models").join(format!("{}.json", id('a')))
}

#[test]
fn file_facts_kept_before_readers_were_recorded_have_no_reader() {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    store
        .keep_file(&id('a'), &recipebook_testkit::dense_facts(2))
        .unwrap();
    let path = model_file(dir.path());
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    doc["file"].as_object_mut().unwrap().remove("reader");
    fs::write(&path, doc.to_string()).unwrap();

    let file = store.read(&id('a')).unwrap().unwrap().file.unwrap();
    assert_eq!(file.reader, "", "no reader, so every reader reads it again");
    assert_eq!(file.structure, recipebook_testkit::dense_facts(2).structure);

    doc["file"]["reader"] = serde_json::json!(5);
    fs::write(&path, doc.to_string()).unwrap();
    assert_eq!(
        store.read(&id('a')).unwrap_err().code(),
        "store_failed",
        "a reader that is not text is refused"
    );
}

#[test]
fn a_file_with_an_unknown_version_is_refused_by_code() {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    fs::write(
        model_file(dir.path()),
        r#"{"version": 9, "file": null, "recommended": [], "records": []}"#,
    )
    .unwrap();
    assert_eq!(
        store.read(&id('a')).unwrap_err(),
        Error::UnsupportedStoreVersion { found: 9 }
    );
}

#[test]
fn damaged_or_hostile_files_are_store_failures_never_panics_or_guesses() {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    let good_record = r#"{"fact":"generation_tokens_per_second","value":1.5,"measured_at_ms":1,"conditions":{"engine":"e","engine_version":"1","machine":"m","cache_type":"f16","context":"4096"}}"#;
    let cases = [
        "not json".to_string(),
        "[]".to_string(),
        r#"{"version":1,"file":null,"recommended":[],"records":"x"}"#.to_string(),
        r#"{"version":1,"file":null,"recommended":[],"records":[{"fact":"nope"}]}"#.to_string(),
        r#"{"version":1,"file":null,"recommended":[],"records":[{"fact":"license","value":"mit","conditions":{},"measured_at_ms":1}]}"#.to_string(),
        r#"{"version":1,"file":null,"recommended":[{"fact":"prefix_reuse","value":"sparse"}],"records":[]}"#.to_string(),
        format!(r#"{{"version":1,"file":{{"size_bytes":1}},"recommended":[],"records":[{good_record}]}}"#),
        r#"{"version":1,"file":null,"recommended":[],"records":[{"fact":"effective_context","value":-5,"conditions":{},"measured_at_ms":1}]}"#.to_string(),
    ];
    for text in cases {
        fs::write(model_file(dir.path()), &text).unwrap();
        let e = store.read(&id('a')).unwrap_err();
        assert!(
            matches!(
                e.code(),
                "store_failed" | "invalid_input" | "not_measurable" | "missing_condition"
            ),
            "{text}: {e}"
        );
    }
    fs::write(
        model_file(dir.path()),
        format!(r#"{{"version":1,"file":null,"recommended":[],"records":[{good_record}]}}"#),
    )
    .unwrap();
    assert_eq!(
        store.read(&id('a')).unwrap().unwrap().records.len(),
        1,
        "a good file is read"
    );
}

#[test]
fn a_file_over_the_size_limit_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    let f = fs::File::create(model_file(dir.path())).unwrap();
    f.set_len(recipebook_fs::MAX_FILE_BYTES + 10).unwrap();
    assert_eq!(store.read(&id('a')).unwrap_err().code(), "store_failed");
}

#[test]
fn the_folder_comes_from_the_flag_then_the_environment_then_the_home_folder() {
    let env = |vars: &'static [(&'static str, &'static str)]| {
        move |name: &str| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        }
    };
    let flag = Path::new("/flag");
    let all = env(&[(DIR_VARIABLE, "/env"), ("HOME", "/home/u")]);
    assert_eq!(location(Some(flag), &all).unwrap(), Path::new("/flag"));
    assert_eq!(location(None, &all).unwrap(), Path::new("/env"));
    assert_eq!(
        location(None, &env(&[("HOME", "/home/u")])).unwrap(),
        Path::new("/home/u/.chrysopoet/recipebook")
    );
    assert_eq!(
        location(None, &env(&[("USERPROFILE", "C:/u")])).unwrap(),
        Path::new("C:/u/.chrysopoet/recipebook")
    );
    assert_eq!(
        location(None, &env(&[(DIR_VARIABLE, ""), ("HOME", "/h")])).unwrap(),
        Path::new("/h/.chrysopoet/recipebook"),
        "an empty setting is not a setting"
    );
    assert_eq!(
        location(None, &env(&[])).unwrap_err().code(),
        "store_failed"
    );
}

#[test]
fn identities_are_capped_and_the_oldest_are_forgotten() {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open_remembering(dir.path(), 5).unwrap();
    let stamp = |i: usize| recipebook::FileStamp {
        path: format!("/m/{i}"),
        size_bytes: 1,
        modified_ms: 1,
    };
    for i in 0..8 {
        store.keep_identity(&stamp(i), &id('a')).unwrap();
    }
    assert_eq!(
        store.identity(&stamp(2)).unwrap(),
        None,
        "the oldest three are forgotten"
    );
    assert_eq!(store.identity(&stamp(3)).unwrap(), Some(id('a')));
    assert_eq!(store.identity(&stamp(7)).unwrap(), Some(id('a')));
}
