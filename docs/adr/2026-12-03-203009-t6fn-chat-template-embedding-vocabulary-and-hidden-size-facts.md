+++
id = "chrysopoet/recipebook/t6fn"
area = "data"
needs = ["chrysopoet/recipebook/r3kq", "chrysopoet/recipebook/m9vb"]

[[claim]]
id = "c1"
text = "An explicit MLX pooling module supplies the embedding fact without changing model identity"
check = "test crates/recipebook-mlx/tests/mlx.rs::a_pooling_module_declares_embedding_without_changing_identity"

[[claim]]
id = "c2"
text = "Invalid, oversized, deeply nested and ambiguous lists leave embedding unknown"
check = "test crates/recipebook-mlx/tests/mlx.rs::invalid_or_ambiguous_modules_leave_embedding_unknown"
+++
# Chat-template, embedding, vocabulary and hidden-size facts

## Context

[ADR r3kq](2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md) derives a model's size, architecture, cache and recurrent state from its file. Products need more facts of the file than these.

What a model's file says about its template decides how a prompt is built and whether a request can be sent:

- whether the template has a switch for the model's thinking mode, so a request can ask the model not to think;
- whether the template handles the tools a request offers, so the model can call them;
- whether the template refuses a prompt whose user and assistant turns do not alternate;
- whether the template refuses a system message that is not the first message.

Whether a model is an embedding model is also a fact of its file: it states how it pools token vectors. And proportion predicts a model's memory from facts recipebook gives; for MLX, the part of the memory that does not grow with the context differs by model, and its candidate rules depend on the vocabulary size and the hidden size.

Facts found by reading real files:

- A GGUF file keeps the template as one string, `tokenizer.chat_template`, from a few hundred bytes to some tens of KiB, and the pooling as `<architecture>.pooling_type`.
- An MLX folder keeps the template in `tokenizer_config.json` under `chat_template`, either as a string or as a list of named templates (such as `default` and `tool_use`), or in a file `chat_template.jinja` beside it. The folder says nothing of pooling.
- A template is a program in the Jinja language, and it comes from a download. It is untrusted: it can be searched, and it must never be run.
- The templates of different models say the same things in the same words: `enable_thinking`, `tools`, and a `raise_exception` with a message that roles must alternate, or that a system message must be at the beginning.

## Current State

### Template and embedding facts

Five facts, all flags, of the file layer:

| Fact | True when |
|---|---|
| `thinking_switch` | the template mentions `enable_thinking` |
| `tool_calling` | the template mentions `tools` |
| `roles_alternate` | the template calls `raise_exception` and its text says, in any letter case, that roles `must alternate` |
| `system_first` | the template calls `raise_exception` and its text says, in any letter case, that a system message `must be at the beginning` or `system message can only be the first message` |
| `embedding_model` | the file states a pooling type |

- **They are what the template says,** found by searching its text. A template that does the same in other words is not detected. A recommended profile can override a flag, as any fact of the file.
- **A file with no template, or one over 1 MiB, has no template facts.** They are absent, not false, so a caller can tell "does not say" from "says no". A caller that needs a flag takes its own default.
- **`embedding_model` is present for a GGUF file,** true or false. For MLX, read the optional `modules.json` up to 1 MiB and nesting depth 8. Require an array of modules with string `type` fields. An exact `sentence_transformers.models.Pooling` declaration gives true. Otherwise the fact is absent. Never load a declared module or follow its path.
- **One function in the core** takes a template's text and gives the four flags. It is the only place that knows the phrases. The adapters find the text, and the core decides what it says, so every format gets the same answer.
- **The structure of a model** has a `chat` part, the four flags or none, and an `embedding` part, a flag or none. The store keeps them with the rest of the file's facts.

### What each format reads

- **GGUF:** `tokenizer.chat_template` when it is a string of at most 1 MiB, and `<architecture>.pooling_type`. A template over the limit is skipped without being held, as any value the reader does not keep.
- **MLX:** `chat_template.jinja` when the folder has one, else `chat_template` in `tokenizer_config.json`. A list of named templates is searched as one text, and a template named `tool_use` makes `tool_calling` true. `tokenizer_config.json` is read with a limit of 16 MiB and a depth of 8, and a file over it gives no template facts and is not an error.

### Files that are read again

- **A file's facts are read again whenever its identity had to be worked out again,** that is, when its stamp is new. An MLX folder's stamp covers template files and `modules.json` (ADR m9vb). A new stamp refreshes these facts under the same identity.

### Vocabulary and hidden size

- **Two facts are in the profile:** `VocabularySize` (the number of tokens in the model's vocabulary) and `HiddenSize` (the width of the model's hidden state, per token).
- **Each comes from the file's own statement.** For MLX, the model's `config.json`: `vocab_size` and `hidden_size`, or the same keys under `text_config`. For GGUF, the vocabulary's size is the length of the token array (its strings are skipped without being held) and the hidden size is the embedding length.
- **A fact the file does not state is absent,** never estimated. A consumer that needs it gets `FactMissing` for it, as for any other fact. A stored profile without them lacks them until the file is read again.
- **recipebook reports them and decides nothing with them,** as for every fact (ADR r3kq).

### Tests

- **Contract:** every `ModelFile` adapter passes a case with a template that has all four flags, one with none, and one over the limit.
- **The phrases:** a table of templates, with the words of the templates that real models ship, and what each must give, including near misses such as a comment that says "roles must alternate" without a `raise_exception`.
- **Real files:** the opt-in tests check the flags of the real GGUF files and of the real MLX model against what their templates are known to say.
- **Fuzz:** the readers of a template string and of `tokenizer_config.json` survive mutated input.

## Consequences

**Positive**
- Every product that needs a template's facts asks one component, and one reader of the file serves them all. A product that read these facts itself can drop its own reader.
- Both formats give the same answer for the same template.
- The MLX memory question can be tested on the models in the store, with the facts read from the files.

**Negative**
- The flags are found by searching text, so a template that says the same in other words is missed.
- A GGUF header with a long template is read through, where a seek would skip it, when it is read from a stream that cannot seek.
- Facts are read again when a stamp is new, which costs one read of the header.

## Alternatives considered

- **Parse the template as Jinja.** It would give an exact answer, but it needs a Jinja parser in a component every product uses, for a template that is untrusted. Rejected: searching is bounded and cannot run anything.
- **Keep the template in the store and search it on every lookup.** The template can be a megabyte, and the store would carry it for every model. Rejected: the flags are kept, the text is not.
- **Absent flags read as false.** A caller could not tell a template that says no from a file that has none. Rejected.
- **The embedding flag from the architecture's name.** Names change, and it is a guess. Rejected for the pooling the file states.
- **Read the vocabulary from the tokenizer file.** It is a second parse of a file recipebook does not otherwise read, for a number the model's config already states. Rejected.
- **Estimate the width from the weights' sizes.** Quantization hides the width, so the estimate would be a guess. Rejected.
