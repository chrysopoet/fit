//! Builds GGUF files in memory, so the reader is tested without a model.
#![allow(dead_code)]

/// A metadata value to write.
pub enum V<'a> {
    U32(u32),
    U64(u64),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(&'a str),
    ArrU32(Vec<u32>),
    ArrBool(Vec<bool>),
    ArrStr(Vec<&'a str>),
    /// An array header only: element type and a declared count, with no elements after it.
    ArrDeclared(u32, u64),
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn value(out: &mut Vec<u8>, v: &V) {
    match v {
        V::U32(n) => {
            out.extend(4u32.to_le_bytes());
            out.extend(n.to_le_bytes());
        }
        V::U64(n) => {
            out.extend(10u32.to_le_bytes());
            out.extend(n.to_le_bytes());
        }
        V::I32(n) => {
            out.extend(5u32.to_le_bytes());
            out.extend(n.to_le_bytes());
        }
        V::F32(x) => {
            out.extend(6u32.to_le_bytes());
            out.extend(x.to_le_bytes());
        }
        V::Bool(b) => {
            out.extend(7u32.to_le_bytes());
            out.push(u8::from(*b));
        }
        V::Str(s) => {
            out.extend(8u32.to_le_bytes());
            string(out, s);
        }
        V::ArrU32(list) => {
            out.extend(9u32.to_le_bytes());
            out.extend(4u32.to_le_bytes());
            out.extend((list.len() as u64).to_le_bytes());
            for n in list {
                out.extend(n.to_le_bytes());
            }
        }
        V::ArrBool(list) => {
            out.extend(9u32.to_le_bytes());
            out.extend(7u32.to_le_bytes());
            out.extend((list.len() as u64).to_le_bytes());
            out.extend(list.iter().map(|b| u8::from(*b)));
        }
        V::ArrStr(list) => {
            out.extend(9u32.to_le_bytes());
            out.extend(8u32.to_le_bytes());
            out.extend((list.len() as u64).to_le_bytes());
            for s in list {
                string(out, s);
            }
        }
        V::ArrDeclared(element, count) => {
            out.extend(9u32.to_le_bytes());
            out.extend(element.to_le_bytes());
            out.extend(count.to_le_bytes());
        }
    }
}

/// A GGUF file with these entries and no tensors.
pub fn gguf(version: u32, entries: &[(&str, V)]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(version.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.extend((entries.len() as u64).to_le_bytes());
    for (key, v) in entries {
        string(&mut out, key);
        value(&mut out, v);
    }
    out
}

/// A model file of architecture `arch`: its name, a licence, and these entries, whose keys are
/// written with the architecture as their prefix.
pub fn model(arch: &str, entries: &[(&str, V)]) -> Vec<u8> {
    let keys: Vec<String> = entries.iter().map(|(k, _)| format!("{arch}.{k}")).collect();
    let mut all: Vec<(&str, V)> = vec![
        ("general.architecture", V::Str(arch)),
        ("general.license", V::Str("apache-2.0")),
    ];
    for (key, (_, v)) in keys.iter().zip(entries) {
        all.push((
            key,
            match v {
                V::U32(n) => V::U32(*n),
                V::ArrU32(l) => V::ArrU32(l.clone()),
                V::ArrBool(l) => V::ArrBool(l.clone()),
                V::Str(s) => V::Str(s),
                V::Bool(b) => V::Bool(*b),
                _ => panic!("not needed by a test"),
            },
        ));
    }
    gguf(3, &all)
}

/// The entries of a dense model of `layers` layers, with `kv` cache heads of `len` values.
pub fn dense_entries<'a>(layers: u32, kv: u32, len: u32) -> Vec<(&'a str, V<'a>)> {
    vec![
        ("block_count", V::U32(layers)),
        ("context_length", V::U32(4096)),
        ("attention.head_count_kv", V::U32(kv)),
        ("attention.key_length", V::U32(len)),
        ("attention.value_length", V::U32(len)),
    ]
}
