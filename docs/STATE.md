# State: src

Stage: public.

## Architecture
- `chrysopoet/recipebook/format-readers` [data]: GGUF and MLX Format Readers, Cache Layouts, and Metadata Extraction — `recipebook` dispatches paths through `Formats` (an ordered collection of `ModelFile` adapters) using each adapter's cheap `accepts` check (GGUF magic bytes vs MLX folder contai...
- `chrysopoet/recipebook/model-facts` [product]: Model Facts, Layered Provenance, and File Store — `recipebook` is a standalone library and CLI (`show`, `record`, `import`, `list`, `schema`) that reports structural, recommended, and measured facts about local model files (GGU...

## Open Questions
- Q1, Q2

