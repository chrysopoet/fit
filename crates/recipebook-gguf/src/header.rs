//! A bounded reader of the metadata of a GGUF file. It keeps only the few entries recipebook uses
//! and skips every other value without holding it, so a file with a huge tokenizer costs no
//! memory. Every length is checked against a limit and against the bytes the file has left, so a
//! hostile header is an error and never a large allocation or a long loop.

use std::collections::BTreeMap;
use std::io::{BufReader, Read, Seek, SeekFrom};

/// The most metadata entries a file may declare.
pub const MAX_ENTRIES: u64 = 1 << 16;
/// The longest key, in bytes.
pub const MAX_KEY_LEN: u64 = 1 << 10;
/// The longest string value that is kept, in bytes.
pub const MAX_KEPT_STRING: u64 = 1 << 12;
/// The longest array that is kept, in elements.
pub const MAX_KEPT_ARRAY: u64 = 1 << 12;
/// The longest array that is skipped, in elements.
pub const MAX_SKIPPED_ARRAY: u64 = 1 << 26;
/// The most nested arrays.
const MAX_DEPTH: u32 = 2;

/// Why a header could not be read. The adapter turns each into one of recipebook's errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderError {
    /// The file is not a GGUF file, or is cut short or malformed.
    Malformed(String),
    /// A count or a length is over a limit.
    OverLimit(String),
    /// The file could not be read.
    Io(String),
}

/// A value that is kept.
#[derive(Debug, Clone, PartialEq)]
pub enum Kept {
    /// A non-negative integer.
    Uint(u64),
    /// A negative integer.
    Negative(i64),
    /// A floating-point number.
    Float(f64),
    /// A boolean.
    Bool(bool),
    /// A string.
    Text(String),
    /// An array of non-negative integers.
    Uints(Vec<u64>),
    /// An array of booleans.
    Bools(Vec<bool>),
    /// An array that is not kept: only its length is known.
    Other(u64),
}

/// The entries of a header that `wanted` chose, by key.
pub type Entries = BTreeMap<String, Kept>;

/// The most entries kept, whatever `wanted` says.
const MAX_KEPT: usize = 256;

/// A reader that tracks its position, so a skip cannot go past the end of the file.
struct Source<R> {
    inner: BufReader<R>,
    pos: u64,
    len: u64,
    /// How to move past `n` bytes: a seek where the reader can, else reading and dropping them.
    advance: fn(&mut BufReader<R>, u64) -> std::io::Result<()>,
}

fn seek_past<R: Read + Seek>(reader: &mut BufReader<R>, n: u64) -> std::io::Result<()> {
    let step = i64::try_from(n).map_err(|_| std::io::Error::other("a skip is too long"))?;
    reader.seek_relative(step)
}

fn read_past<R: Read>(reader: &mut BufReader<R>, n: u64) -> std::io::Result<()> {
    let copied = std::io::copy(&mut reader.take(n), &mut std::io::sink())?;
    if copied == n {
        Ok(())
    } else {
        Err(std::io::ErrorKind::UnexpectedEof.into())
    }
}

impl<R: Read> Source<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], HeaderError> {
        self.check(N as u64)?;
        let mut buf = [0u8; N];
        self.inner
            .read_exact(&mut buf)
            .map_err(|e| HeaderError::Io(e.to_string()))?;
        self.pos += N as u64;
        Ok(buf)
    }

    fn check(&self, n: u64) -> Result<(), HeaderError> {
        if self.pos.checked_add(n).is_none_or(|end| end > self.len) {
            return Err(HeaderError::Malformed("the header is cut short".into()));
        }
        Ok(())
    }

    fn skip(&mut self, n: u64) -> Result<(), HeaderError> {
        self.check(n)?;
        (self.advance)(&mut self.inner, n).map_err(|e| HeaderError::Io(e.to_string()))?;
        self.pos += n;
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, HeaderError> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32, HeaderError> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64, HeaderError> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn text(&mut self, len: u64, limit: u64, what: &str) -> Result<String, HeaderError> {
        if len > limit {
            return Err(HeaderError::OverLimit(format!(
                "{what} is {len} bytes, over {limit}"
            )));
        }
        self.check(len)?;
        let mut buf = vec![0u8; len as usize];
        self.inner
            .read_exact(&mut buf)
            .map_err(|e| HeaderError::Io(e.to_string()))?;
        self.pos += len;
        String::from_utf8(buf).map_err(|_| HeaderError::Malformed(format!("{what} is not UTF-8")))
    }
}

/// The size in bytes of a fixed-size value type, or none for a string or an array.
fn size_of(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

const STRING: u32 = 8;
const ARRAY: u32 = 9;

/// Reads the header of a GGUF file of `len` bytes, keeping the entries whose key `wanted` accepts.
/// Values that are not kept are skipped with a seek.
pub fn read_header<R: Read + Seek>(
    mut reader: R,
    len: u64,
    wanted: impl Fn(&str) -> bool,
) -> Result<Entries, HeaderError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| HeaderError::Io(e.to_string()))?;
    read(reader, len, wanted, seek_past)
}

/// Reads the header of a GGUF file of `len` bytes from a reader that cannot seek, such as a
/// download or a pipe, keeping the entries whose key `wanted` accepts. Values that are not kept are
/// read and dropped, so what is read is bounded by `len`.
pub fn read_header_stream<R: Read>(
    reader: R,
    len: u64,
    wanted: impl Fn(&str) -> bool,
) -> Result<Entries, HeaderError> {
    read(reader, len, wanted, read_past)
}

fn read<R: Read>(
    reader: R,
    len: u64,
    wanted: impl Fn(&str) -> bool,
    advance: fn(&mut BufReader<R>, u64) -> std::io::Result<()>,
) -> Result<Entries, HeaderError> {
    let mut src = Source {
        inner: BufReader::with_capacity(1 << 16, reader),
        pos: 0,
        len,
        advance,
    };

    if src
        .bytes::<4>()
        .map_err(|_| HeaderError::Malformed("not a GGUF file".into()))?
        != *b"GGUF"
    {
        return Err(HeaderError::Malformed("not a GGUF file".into()));
    }
    let version = src.u32()?;
    if !(2..=3).contains(&version) {
        return Err(HeaderError::Malformed(format!(
            "GGUF version {version} is not read"
        )));
    }
    let _tensors = src.u64()?;
    let entries = src.u64()?;
    if entries > MAX_ENTRIES {
        return Err(HeaderError::OverLimit(format!(
            "{entries} entries, over {MAX_ENTRIES}"
        )));
    }

    let mut kept = Entries::new();
    for _ in 0..entries {
        let key_len = src.u64()?;
        let key = src.text(key_len, MAX_KEY_LEN, "a key")?;
        let kind = src.u32()?;
        if wanted(&key) && kept.len() < MAX_KEPT {
            let value = if key == TEMPLATE_KEY && kind == STRING {
                read_template(&mut src)?
            } else {
                read_value(&mut src, kind, 0)?
            };
            kept.insert(key, value);
        } else {
            skip_value(&mut src, kind, 0)?;
        }
    }
    Ok(kept)
}

/// The key of the chat template.
pub const TEMPLATE_KEY: &str = "tokenizer.chat_template";

/// The chat template, which is longer than any other value that is kept. One over
/// [`MAX_TEMPLATE_BYTES`] is skipped, not an error: it only means there are no template facts.
/// A template that is not UTF-8 is read as text with the bad bytes replaced; the phrases that are
/// searched for are ASCII.
fn read_template<R: Read>(src: &mut Source<R>) -> Result<Kept, HeaderError> {
    let len = src.u64()?;
    if len > recipebook::MAX_TEMPLATE_BYTES {
        src.skip(len)?;
        return Ok(Kept::Other(len));
    }
    src.check(len)?;
    let mut buf = vec![0u8; len as usize];
    src.inner
        .read_exact(&mut buf)
        .map_err(|e| HeaderError::Io(e.to_string()))?;
    src.pos += len;
    Ok(Kept::Text(String::from_utf8_lossy(&buf).into_owned()))
}

fn read_value<R: Read>(src: &mut Source<R>, kind: u32, depth: u32) -> Result<Kept, HeaderError> {
    Ok(match kind {
        0 => Kept::Uint(u64::from(src.u8()?)),
        1 => signed(i64::from(src.u8()? as i8)),
        2 => Kept::Uint(u64::from(u16::from_le_bytes(src.bytes()?))),
        3 => signed(i64::from(i16::from_le_bytes(src.bytes()?))),
        4 => Kept::Uint(u64::from(src.u32()?)),
        5 => signed(i64::from(i32::from_le_bytes(src.bytes()?))),
        6 => Kept::Float(f64::from(f32::from_le_bytes(src.bytes()?))),
        7 => Kept::Bool(src.u8()? != 0),
        10 => Kept::Uint(src.u64()?),
        11 => signed(i64::from_le_bytes(src.bytes()?)),
        12 => Kept::Float(f64::from_le_bytes(src.bytes()?)),
        STRING => {
            let len = src.u64()?;
            Kept::Text(src.text(len, MAX_KEPT_STRING, "a string value")?)
        }
        ARRAY => {
            let element = src.u32()?;
            let count = src.u64()?;
            if count > MAX_KEPT_ARRAY
                || depth >= MAX_DEPTH
                || !matches!(element, 0..=5 | 7 | 10 | 11)
            {
                skip_array(src, element, count, depth)?;
                return Ok(Kept::Other(count));
            }
            if element == 7 {
                let mut values = Vec::new();
                for _ in 0..count {
                    values.push(src.u8()? != 0);
                }
                Kept::Bools(values)
            } else {
                let mut values = Vec::new();
                let mut negative = false;
                for _ in 0..count {
                    match read_value(src, element, depth + 1)? {
                        Kept::Uint(n) => values.push(n),
                        _ => negative = true,
                    }
                }
                if negative {
                    Kept::Other(count)
                } else {
                    Kept::Uints(values)
                }
            }
        }
        other => {
            return Err(HeaderError::Malformed(format!(
                "value type {other} is unknown"
            )))
        }
    })
}

fn signed(n: i64) -> Kept {
    u64::try_from(n)
        .map(Kept::Uint)
        .unwrap_or(Kept::Negative(n))
}

fn skip_value<R: Read>(src: &mut Source<R>, kind: u32, depth: u32) -> Result<(), HeaderError> {
    if let Some(size) = size_of(kind) {
        return src.skip(size);
    }
    match kind {
        STRING => {
            let len = src.u64()?;
            src.skip(len)
        }
        ARRAY => {
            let element = src.u32()?;
            let count = src.u64()?;
            skip_array(src, element, count, depth)
        }
        other => Err(HeaderError::Malformed(format!(
            "value type {other} is unknown"
        ))),
    }
}

fn skip_array<R: Read>(
    src: &mut Source<R>,
    element: u32,
    count: u64,
    depth: u32,
) -> Result<(), HeaderError> {
    if count > MAX_SKIPPED_ARRAY {
        return Err(HeaderError::OverLimit(format!(
            "an array of {count} elements, over {MAX_SKIPPED_ARRAY}"
        )));
    }
    if let Some(size) = size_of(element) {
        return src.skip(
            count
                .checked_mul(size)
                .ok_or_else(|| HeaderError::OverLimit("an array is too long".into()))?,
        );
    }
    if element == ARRAY && depth >= MAX_DEPTH {
        return Err(HeaderError::OverLimit("arrays are nested too deep".into()));
    }
    for _ in 0..count {
        skip_value(src, element, depth + 1)?;
    }
    Ok(())
}
