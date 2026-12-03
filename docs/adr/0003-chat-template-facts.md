---
number: 0003
title: "Chat-template facts, and whether a model is an embedding model"
type: decision
status: Approved
date: 2026-12-03
amends: [0001, 0002]
needs: [0001, 0002]
---
# ADR 0003: Chat-template facts, and whether a model is an embedding model

## Context

[ADR 0001](0001-recipebook-product.md) lists a model's chat-template rules as a later fact, "added when a product needs them, in their own ADR". Another product needs them now. What a model's file says about its template decides how a prompt is built and whether a request can be sent:

- whether the template has a switch for the model's thinking mode, so a request can ask the model not to think;
- whether the template handles the tools a request offers, so the model can call them;
- whether the template refuses a prompt whose user and assistant turns do not alternate;
- whether the template refuses a system message that is not the first message.

Whether a model is an embedding model is also a fact of its file: it states how it pools token vectors.

Facts found by reading real files:

- A GGUF file keeps the template as one string, `tokenizer.chat_template`, from a few hundred bytes to some tens of KiB, and the pooling as `<architecture>.pooling_type`.
- An MLX folder keeps the template in `tokenizer_config.json` under `chat_template`, either as a string or as a list of named templates (such as `default` and `tool_use`), or in a file `chat_template.jinja` beside it. The folder says nothing of pooling.
- A template is a program in the Jinja language, and it comes from a download. It is untrusted: it can be searched, and it must never be run.
- The templates of different models say the same things in the same words: `enable_thinking`, `tools`, and a `raise_exception` with a message that roles must alternate, or that a system message must be at the beginning.

## Decision

### Facts

Five facts, all flags, of the file layer:

| Fact | True when |
|---|---|
| `thinking_switch` | the template mentions `enable_thinking` |
| `tool_calling` | the template mentions `tools` |
| `roles_alternate` | the template calls `raise_exception` and its text says, in any letter case, that roles `must alternate` |
| `system_first` | the template calls `raise_exception` and its text says, in any letter case, that a system message `must be at the beginning` |
| `embedding_model` | the file states a pooling type |

- **They are what the template says,** found by searching its text. A template that does the same in other words is not detected. A recommended profile can override a flag, as any fact of the file.
- **A file with no template, or one over 1 MiB, has no template facts.** They are absent, not false, so a caller can tell "does not say" from "says no". A caller that needs a flag takes its own default.
- **`embedding_model` is present for a GGUF file,** true or false. It is absent for an MLX folder, which does not say.

### Where the rules are

- **One function in the core** takes a template's text and gives the four flags. It is the only place that knows the phrases. The adapters find the text, and the core decides what it says, so every format gets the same answer.
- **The structure of a model** gets a `chat` part, the four flags or none, and an `embedding` part, a flag or none. The store keeps them with the rest of the file's facts.

### What each format reads

- **GGUF:** `tokenizer.chat_template` when it is a string of at most 1 MiB, and `<architecture>.pooling_type`. A template over the limit is skipped without being held, as any value the reader does not keep.
- **MLX:** `chat_template.jinja` when the folder has one, else `chat_template` in `tokenizer_config.json`. A list of named templates is searched as one text, and a template named `tool_use` makes `tool_calling` true. `tokenizer_config.json` is read with a limit of 16 MiB and a depth of 8, and a file over it gives no template facts and is not an error.

### Files of a folder that are read again

- **The stamp of an MLX folder** also covers `tokenizer_config.json` and `chat_template.jinja`, so it changes when the template does. **The identity does not:** a change of template keeps the model's identity, as ADR 0002 says of the tokenizer's files.
- **A file's facts are read again whenever its identity had to be worked out again,** that is, when its stamp is new. Before, they were read once for an identity. This amends ADR 0001, and lets a changed template reach the facts under the same identity.

### Tests

- **Contract:** every `ModelFile` adapter passes a case with a template that has all four, one with none, and one over the limit.
- **The phrases:** a table of templates, with the words of the templates that real models ship, and what each must give, including near misses such as a comment that says "roles must alternate" without a `raise_exception`.
- **Real files:** the opt-in tests check the flags of the real GGUF files and of the real MLX model against what their templates are known to say. The MLX test downloads `tokenizer_config.json` of the pinned revision too.
- **Fuzz:** the readers of a template string and of `tokenizer_config.json` survive mutated input.

## Consequences

**Positive**
- Every product that needs a template's facts asks one component, and one reader of the file serves them all.
- A product that read these facts itself can drop its own reader.
- Both formats give the same answer for the same template.

**Negative**
- The flags are found by searching text, so a template that says the same in other words is missed.
- A GGUF header with a long template is read through, where a seek would skip it, when it is read from a stream that cannot seek.
- Facts are read again when a stamp is new, which costs one read of the header.

## Alternatives considered

- **Parse the template as Jinja.** It would give an exact answer, but it needs a Jinja parser in a component every product uses, for a template that is untrusted. Rejected: searching is bounded and cannot run anything.
- **Keep the template in the store and search it on every lookup.** The template can be a megabyte, and the store would carry it for every model. Rejected: the flags are kept, the text is not.
- **Absent flags read as false.** A caller could not tell a template that says no from a file that has none. Rejected.
- **The embedding flag from the architecture's name.** Names change, and it is a guess. Rejected for the pooling the file states.

## Open questions

- **Embedding models in MLX:** whether the folder states anything that says a model is an embedding model, decided when one is checked.
- **A template that says the same in other words:** more phrases are added when a real model needs them, with the template as a test.
