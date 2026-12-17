//! Fakes for recipebook's ports, and the contract that every adapter of a port passes. The fakes
//! are in memory, count their calls, and can be made to fail on demand, so the core is tested
//! without files or a real store.

#![warn(missing_docs)]

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use recipebook::{
    Condition, Conditions, Error, FactName, FileFacts, FileStamp, ModelDoc, ModelFile, ModelId,
    ModelStructure, ProfileStore, Record, Result, Value,
};

/// A model format with files kept in memory. It counts how often files were identified and read,
/// and can be made to refuse.
#[derive(Default)]
pub struct FakeFiles {
    files: RefCell<BTreeMap<PathBuf, (ModelId, FileFacts, u64)>>,
    identified: Cell<usize>,
    read: Cell<usize>,
    refuse: Cell<bool>,
}

impl FakeFiles {
    /// No files.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces a file, with the identity it hashes to and the facts its header gives.
    pub fn put(&self, path: &str, id: &ModelId, facts: FileFacts) {
        self.files
            .borrow_mut()
            .insert(PathBuf::from(path), (id.clone(), facts, 1));
    }

    /// Changes a file as if it were rewritten: its stamp changes.
    pub fn touch(&self, path: &str) {
        if let Some(entry) = self.files.borrow_mut().get_mut(Path::new(path)) {
            entry.2 += 1;
        }
    }

    /// How many times a file was identified.
    pub fn identified(&self) -> usize {
        self.identified.get()
    }

    /// How many times a header was read.
    pub fn reads(&self) -> usize {
        self.read.get()
    }

    /// Makes every call fail as an unreadable file, or stops doing so.
    pub fn refuse(&self, on: bool) {
        self.refuse.set(on);
    }

    fn get(&self, path: &Path) -> Result<(ModelId, FileFacts, u64)> {
        if self.refuse.get() {
            return Err(Error::UnreadableFile {
                path: path.display().to_string(),
                detail: "refused on demand".into(),
            });
        }
        self.files
            .borrow()
            .get(path)
            .cloned()
            .ok_or_else(|| Error::UnreadableFile {
                path: path.display().to_string(),
                detail: "no such file".into(),
            })
    }
}

impl ModelFile for FakeFiles {
    fn accepts(&self, path: &Path) -> Result<bool> {
        if self.refuse.get() {
            return Err(Error::UnreadableFile {
                path: path.display().to_string(),
                detail: "refused on demand".into(),
            });
        }
        Ok(self.files.borrow().contains_key(path))
    }

    fn stamp(&self, path: &Path) -> Result<FileStamp> {
        let (_, facts, version) = self.get(path)?;
        Ok(FileStamp {
            path: path.display().to_string(),
            size_bytes: facts.size_bytes,
            modified_ms: version,
        })
    }

    fn identify(&self, path: &Path) -> Result<ModelId> {
        self.identified.set(self.identified.get() + 1);
        Ok(self.get(path)?.0)
    }

    fn read(&self, path: &Path) -> Result<FileFacts> {
        self.read.set(self.read.get() + 1);
        Ok(self.get(path)?.1)
    }

    fn reader(&self, path: &Path) -> Result<String> {
        Ok(self.get(path)?.1.reader)
    }
}

/// A profile store in memory, that can be made to fail.
#[derive(Default)]
pub struct MemoryStore {
    docs: RefCell<BTreeMap<ModelId, ModelDoc>>,
    identities: RefCell<Vec<(FileStamp, ModelId)>>,
    fail: Cell<bool>,
}

impl MemoryStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes every call fail as a store failure, or stops doing so.
    pub fn fail(&self, on: bool) {
        self.fail.set(on);
    }

    /// Sets the recommended facts of a model, as a person who edited its profile file would.
    pub fn set_recommended(&self, id: &ModelId, facts: Vec<recipebook::Fact>) {
        self.docs
            .borrow_mut()
            .entry(id.clone())
            .or_default()
            .recommended = facts;
    }

    /// What is kept for a model, for a test that compares the store before and after.
    pub fn read_doc_for_test(&self, id: &ModelId) -> Option<ModelDoc> {
        self.docs.borrow().get(id).cloned()
    }

    fn check(&self) -> Result<()> {
        if self.fail.get() {
            Err(Error::StoreFailed {
                detail: "failed on demand".into(),
            })
        } else {
            Ok(())
        }
    }
}

impl ProfileStore for MemoryStore {
    fn read(&self, id: &ModelId) -> Result<Option<ModelDoc>> {
        self.check()?;
        Ok(self.docs.borrow().get(id).cloned())
    }

    fn keep_file(&self, id: &ModelId, file: &FileFacts) -> Result<()> {
        self.check()?;
        self.docs.borrow_mut().entry(id.clone()).or_default().file = Some(file.clone());
        Ok(())
    }

    fn append(&self, id: &ModelId, record: &Record) -> Result<()> {
        self.check()?;
        self.docs
            .borrow_mut()
            .entry(id.clone())
            .or_default()
            .records
            .push(record.clone());
        Ok(())
    }

    fn replace_recommended(
        &self,
        id: &ModelId,
        source: &str,
        facts: &[recipebook::Fact],
    ) -> Result<usize> {
        self.check()?;
        let mut docs = self.docs.borrow_mut();
        let doc = docs.entry(id.clone()).or_default();
        let before = doc.recommended.len();
        doc.recommended
            .retain(|f| f.source.as_deref() != Some(source));
        let replaced = before - doc.recommended.len();
        doc.recommended.extend(facts.iter().cloned());
        Ok(replaced)
    }

    fn list(&self) -> Result<Vec<ModelId>> {
        self.check()?;
        Ok(self.docs.borrow().keys().cloned().collect())
    }

    fn identity(&self, stamp: &FileStamp) -> Result<Option<ModelId>> {
        self.check()?;
        Ok(self
            .identities
            .borrow()
            .iter()
            .find(|(s, _)| s == stamp)
            .map(|(_, id)| id.clone()))
    }

    fn keep_identity(&self, stamp: &FileStamp, id: &ModelId) -> Result<()> {
        self.check()?;
        let mut all = self.identities.borrow_mut();
        all.retain(|(s, _)| s.path != stamp.path);
        all.push((stamp.clone(), id.clone()));
        Ok(())
    }
}

/// A model identity made of one repeated digit, for tests.
pub fn id(digit: char) -> ModelId {
    ModelId::parse(&digit.to_string().repeat(64)).expect("a repeated hex digit is a valid id")
}

/// The facts of a small dense model, for tests.
pub fn dense_facts(layers: usize) -> FileFacts {
    FileFacts {
        reader: "fake/1".into(),
        size_bytes: 1_000,
        structure: ModelStructure {
            architecture: "dense".into(),
            trained_context: 4096,
            expert_count: 0,
            chat: Some(recipebook::ChatFacts {
                thinking_switch: true,
                tool_calling: true,
                roles_alternate: false,
                system_first: true,
            }),
            embedding: Some(false),
            license: Some("apache-2.0".into()),
            cache_types: recipebook::CacheType::ALL.to_vec(),
            layers: Some(vec![
                recipebook::LayerKind::Attention {
                    kv_heads: 8,
                    key_length: 128,
                    value_length: 128,
                    window: None
                };
                layers
            ]),
            vocabulary_size: None,
            hidden_size: None,
        },
    }
}

/// The conditions a speed record needs, with the cache type and machine given.
pub fn speed_conditions(machine: &str, cache: &str) -> Conditions {
    Conditions::none()
        .with(Condition::Engine, "llama.cpp")
        .and_then(|c| c.with(Condition::EngineVersion, "b1"))
        .and_then(|c| c.with(Condition::Machine, machine))
        .and_then(|c| c.with(Condition::CacheType, cache))
        .and_then(|c| c.with(Condition::Context, "4096"))
        .expect("valid conditions")
}

/// A generation-speed record.
pub fn speed(value: f64, machine: &str, cache: &str, at_ms: u64) -> Record {
    Record {
        fact: FactName::GenerationTokensPerSecond,
        value: Value::Float(value),
        conditions: speed_conditions(machine, cache),
        measured_at_ms: at_ms,
    }
}

/// The contract of a [`ProfileStore`]: every adapter passes it. `make` gives a new, empty store.
pub fn store_contract<S: ProfileStore>(make: impl Fn() -> S) {
    let (a, b) = (id('a'), id('b'));

    let s = make();
    assert_eq!(s.read(&a).unwrap(), None, "an unknown model has nothing");
    assert_eq!(s.list().unwrap(), vec![], "a new store lists nothing");

    s.keep_file(&a, &dense_facts(2)).unwrap();
    assert_eq!(
        s.read(&a).unwrap().unwrap().file,
        Some(dense_facts(2)),
        "a kept file is read back"
    );
    s.keep_file(&a, &dense_facts(3)).unwrap();
    assert_eq!(
        s.read(&a).unwrap().unwrap().file,
        Some(dense_facts(3)),
        "a kept file is replaced"
    );

    let (r1, r2, r3) = (
        speed(40.0, "m5", "f16", 10),
        speed(41.5, "m5", "f16", 20),
        speed(30.0, "m1", "q8_0", 5),
    );
    for r in [&r1, &r2, &r3] {
        s.append(&a, r).unwrap();
    }
    assert_eq!(
        s.read(&a).unwrap().unwrap().records,
        vec![r1.clone(), r2, r3],
        "records are kept in the order added"
    );
    assert_eq!(
        s.read(&a).unwrap().unwrap().file,
        Some(dense_facts(3)),
        "appending leaves the file as it was"
    );

    s.append(&b, &r1).unwrap();
    assert_eq!(
        s.list().unwrap(),
        vec![a.clone(), b.clone()],
        "models are listed in order"
    );
    assert_eq!(
        s.read(&b).unwrap().unwrap().records,
        vec![r1],
        "a model's records are its own"
    );

    recommended_contract(&make);

    let stamp = FileStamp {
        path: "/m/a.gguf".into(),
        size_bytes: 10,
        modified_ms: 1,
    };
    assert_eq!(s.identity(&stamp).unwrap(), None);
    s.keep_identity(&stamp, &a).unwrap();
    assert_eq!(
        s.identity(&stamp).unwrap(),
        Some(a.clone()),
        "an identity is found by its stamp"
    );
    let changed = FileStamp {
        modified_ms: 2,
        ..stamp.clone()
    };
    assert_eq!(
        s.identity(&changed).unwrap(),
        None,
        "a changed file has no identity yet"
    );
    s.keep_identity(&changed, &b).unwrap();
    assert_eq!(
        s.identity(&changed).unwrap(),
        Some(b),
        "the new state's identity is kept"
    );
    assert_eq!(
        s.identity(&stamp).unwrap(),
        None,
        "the old state's identity is dropped"
    );
}

/// What a [`ModelFile`] adapter is tested with: a valid file and the facts it must give, a path
/// with no file, a file in no supported format, and an empty folder.
pub struct ModelFileCase<'a> {
    /// A valid model file.
    pub valid: &'a Path,
    /// The facts its header must give.
    pub expected: FileFacts,
    /// A path where there is no file.
    pub missing: &'a Path,
    /// A file that is not in the adapter's format.
    pub foreign: &'a Path,
    /// An empty folder, which no adapter accepts.
    pub folder: &'a Path,
}

/// The contract of a [`ModelFile`] adapter: every adapter passes it.
pub fn model_file_contract(files: &impl ModelFile, case: &ModelFileCase) {
    assert!(
        files.accepts(case.valid).unwrap(),
        "a valid file is accepted"
    );
    assert!(
        !files.accepts(case.foreign).unwrap(),
        "a file in another format is not accepted, and that is not an error"
    );
    assert!(
        !files.accepts(case.folder).unwrap(),
        "an empty folder is not accepted, and that is not an error"
    );
    assert_eq!(
        files.accepts(case.missing).unwrap_err().code(),
        "unreadable_file",
        "a missing path is an error, not a refusal"
    );

    let stamp = files.stamp(case.valid).unwrap();
    assert_eq!(
        stamp,
        files.stamp(case.valid).unwrap(),
        "a file that did not change has one stamp"
    );
    assert_eq!(
        stamp.size_bytes, case.expected.size_bytes,
        "the stamp has the file's size"
    );

    let id = files.identify(case.valid).unwrap();
    assert_eq!(
        id,
        files.identify(case.valid).unwrap(),
        "an identity is the same every time"
    );
    assert_eq!(
        files.read(case.valid).unwrap(),
        case.expected,
        "the header gives the expected facts"
    );
    let reader = files.reader(case.valid).unwrap();
    assert!(!reader.is_empty(), "a reader names itself");
    assert_eq!(
        reader, case.expected.reader,
        "the reader named before a read is the one the facts record"
    );

    assert_eq!(
        files.stamp(case.missing).unwrap_err().code(),
        "unreadable_file"
    );
    assert_eq!(
        files.identify(case.missing).unwrap_err().code(),
        "unreadable_file"
    );
    assert_eq!(
        files.read(case.missing).unwrap_err().code(),
        "unreadable_file"
    );
    assert_eq!(
        files.read(case.foreign).unwrap_err().code(),
        "unsupported_format",
        "a foreign file is refused by name"
    );
}

/// A recommended fact for the contract: a trained context from `source`, made at `at_ms`.
pub fn recommended(source: &str, context: u64, at_ms: u64) -> recipebook::Fact {
    recipebook::Fact {
        name: FactName::TrainedContext,
        value: Value::Integer(context),
        layer: recipebook::Layer::Recommended,
        conditions: Conditions::none(),
        measured_at_ms: Some(at_ms),
        source: Some(source.to_string()),
    }
}

/// What every [`ProfileStore`] does with recommended facts: swap those of one source in one write
/// and leave the others, the file and the records as they are.
fn recommended_contract<S: ProfileStore>(make: &impl Fn() -> S) {
    let (a, b) = (id('a'), id('b'));
    let s = make();
    s.keep_file(&a, &dense_facts(2)).unwrap();
    s.append(&a, &speed(40.0, "m5", "f16", 10)).unwrap();

    assert_eq!(
        s.replace_recommended(&a, "one", &[recommended("one", 8192, 1)])
            .unwrap(),
        0,
        "nothing to replace the first time"
    );
    assert_eq!(
        s.replace_recommended(&a, "two", &[recommended("two", 4096, 2)])
            .unwrap(),
        0
    );
    let doc = s.read(&a).unwrap().unwrap();
    assert_eq!(
        doc.recommended,
        vec![recommended("one", 8192, 1), recommended("two", 4096, 2)],
        "sources coexist, in the order imported"
    );
    assert_eq!(doc.file, Some(dense_facts(2)), "the file is untouched");
    assert_eq!(
        doc.records,
        vec![speed(40.0, "m5", "f16", 10)],
        "the records are untouched"
    );

    assert_eq!(
        s.replace_recommended(&a, "one", &[recommended("one", 16_384, 3)])
            .unwrap(),
        1,
        "a source's facts are replaced"
    );
    assert_eq!(
        s.read(&a).unwrap().unwrap().recommended,
        vec![recommended("two", 4096, 2), recommended("one", 16_384, 3)],
        "the other source stays, and the new facts come last"
    );
    assert_eq!(
        s.replace_recommended(&a, "one", &[]).unwrap(),
        1,
        "an empty list takes a source back"
    );
    assert_eq!(
        s.read(&a).unwrap().unwrap().recommended,
        vec![recommended("two", 4096, 2)]
    );
    assert_eq!(
        s.replace_recommended(&a, "two", &[recommended("two", 4096, 2)])
            .unwrap(),
        1
    );
    assert_eq!(
        s.read(&a).unwrap().unwrap().recommended,
        vec![recommended("two", 4096, 2)],
        "the same facts again leave the same store"
    );

    assert_eq!(
        s.replace_recommended(&b, "one", &[recommended("one", 1, 1)])
            .unwrap(),
        0
    );
    assert_eq!(
        s.read(&a).unwrap().unwrap().recommended.len(),
        1,
        "a model's recommended facts are its own"
    );
    assert!(
        s.list().unwrap().contains(&b),
        "a model with only recommended facts is listed"
    );
}
