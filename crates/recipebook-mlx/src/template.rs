//! Finds the chat template of an MLX model folder. The text is untrusted and is only searched by
//! recipebook, never run. A template over the limit, or a file that cannot be read as JSON, gives no
//! template and is not an error: the template facts are then absent.

use recipebook::MAX_TEMPLATE_BYTES;
use serde_json::Value;

/// The largest `tokenizer_config.json` that is read, in bytes. It lists every added token, so it
/// is larger than a config.
pub const MAX_TOKENIZER_CONFIG_BYTES: u64 = 16 << 20;

/// A template found: its text, and whether it came with a template named for tools.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Template {
    /// The text to search.
    pub text: String,
    /// A list of named templates had one named `tool_use`, which says the model handles tools.
    pub tool_use: bool,
}

/// The template in a `tokenizer_config.json`: `chat_template` as a string, or as a list of named
/// templates, which are searched as one text.
pub fn from_tokenizer_config(bytes: &[u8]) -> Option<Template> {
    if bytes.len() as u64 > MAX_TOKENIZER_CONFIG_BYTES {
        return None;
    }
    let json: Value = serde_json::from_slice(bytes).ok()?;
    if crate::config::depth(&json) > crate::config::MAX_DEPTH {
        return None;
    }
    match json.get("chat_template")? {
        Value::String(text) => bounded(text.clone(), false),
        Value::Array(list) => {
            let mut text = String::new();
            let mut tool_use = false;
            for entry in list {
                tool_use |= entry.get("name").and_then(Value::as_str) == Some("tool_use");
                if let Some(t) = entry.get("template").and_then(Value::as_str) {
                    text.push_str(t);
                    text.push('\n');
                }
            }
            bounded(text, tool_use)
        }
        _ => None,
    }
}

/// The template from `chat_template.jinja`, which is the text itself.
pub fn from_jinja(bytes: &[u8]) -> Option<Template> {
    bounded(String::from_utf8_lossy(bytes).into_owned(), false)
}

fn bounded(text: String, tool_use: bool) -> Option<Template> {
    (text.len() as u64 <= MAX_TEMPLATE_BYTES && !text.is_empty())
        .then_some(Template { text, tool_use })
}
