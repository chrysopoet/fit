//! The parser of untrusted input survives random and mutated headers: it never panics, never loops
//! without end, and answers with a structure or an error. The mutations are drawn from a fixed
//! seed, so a failure repeats.

mod support;

use std::io::Cursor;

use recipebook_gguf::{read_header, read_header_stream, structure, wanted};
use support::{dense_entries, gguf, model, V};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn parse(bytes: &[u8]) {
    let seeking = read_header(Cursor::new(bytes), bytes.len() as u64, wanted);
    let streaming = read_header_stream(bytes, bytes.len() as u64, wanted);
    // Both ways of reading must agree on every input, hostile ones included.
    assert_eq!(seeking, streaming);
    if let Ok(entries) = seeking {
        let _ = structure(&entries);
    }
}

fn corpus() -> Vec<Vec<u8>> {
    let mut hybrid = dense_entries(8, 4, 64);
    hybrid.extend([
        ("ssm.conv_kernel", V::U32(4)),
        ("ssm.state_size", V::U32(16)),
        ("ssm.group_count", V::U32(2)),
        ("ssm.inner_size", V::U32(64)),
        ("full_attention_interval", V::U32(4)),
    ]);
    vec![
        model("qwen3", &dense_entries(36, 8, 128)),
        model("hybrid", &hybrid),
        gguf(
            3,
            &[
                ("tokenizer.ggml.tokens", V::ArrStr(vec!["a", "bb", "ccc"])),
                ("tokenizer.ggml.scores", V::ArrU32(vec![1, 2, 3])),
                (
                    "tokenizer.chat_template",
                    V::Str("{{ raise_exception('roles must alternate') }} tools enable_thinking"),
                ),
                ("x.pooling_type", V::U32(3)),
                ("general.architecture", V::Str("x")),
                ("x.block_count", V::ArrBool(vec![true, false])),
                ("x.context_length", V::I32(-5)),
                ("x.attention.head_count_kv", V::ArrU32(vec![1, 2])),
                (
                    "x.attention.sliding_window_pattern",
                    V::ArrBool(vec![true, false]),
                ),
            ],
        ),
    ]
}

#[test]
fn mutated_headers_never_panic() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for seed in corpus() {
        for _ in 0..20_000 {
            let mut bytes = seed.clone();
            for _ in 0..1 + rng.below(6) {
                if bytes.is_empty() {
                    break;
                }
                match rng.below(6) {
                    0 => {
                        let i = rng.below(bytes.len());
                        bytes[i] = rng.next() as u8;
                    }
                    1 => {
                        let i = rng.below(bytes.len());
                        let end = (i + 8).min(bytes.len());
                        bytes[i..end].fill(0xFF);
                    }
                    2 => {
                        let i = rng.below(bytes.len());
                        let end = (i + 8).min(bytes.len());
                        bytes[i..end].fill(0);
                    }
                    3 => bytes.truncate(rng.below(bytes.len() + 1)),
                    4 => {
                        let i = rng.below(bytes.len() + 1);
                        bytes.insert(i, rng.next() as u8);
                    }
                    _ => {
                        if !bytes.is_empty() {
                            let i = rng.below(bytes.len());
                            bytes.remove(i);
                        }
                    }
                }
            }
            parse(&bytes);
        }
    }
}

#[test]
fn random_bytes_and_random_bytes_after_a_valid_magic_never_panic() {
    let mut rng = Rng(42);
    for _ in 0..20_000 {
        let n = rng.below(200);
        let mut bytes: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        parse(&bytes);
        let mut with_magic = b"GGUF\x03\x00\x00\x00".to_vec();
        with_magic.append(&mut bytes);
        parse(&with_magic);
    }
}
