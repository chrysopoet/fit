# State: src

Stage: public.

## Architecture
- `chrysopoet/fit/format-readers` [data]: GGUF and MLX Format Readers, Cache Layouts, and Metadata Extraction — `poet-fit` dispatches paths through `Formats` (an ordered collection of `ModelFile` adapters) using each adapter's cheap `accepts` check (GGUF magic bytes vs MLX folder containi...
- `chrysopoet/fit/model-facts` [product]: Model Facts, Layered Provenance, and File Store — `poet-fit` is a standalone library and CLI (`show`, `check`, `fit`, `record`, `import`, `list`, `schema`) that reports structural, recommended, and measured facts about local mo...

## Plan
- Ready: chrysopoet/fit/cpu-microarch-sizing-bounds, chrysopoet/fit/kv-cache-decode-roofline

## Open Questions
- Q1, Q2

