+++
id = "chrysopoet/recipebook/zq5g"
area = "quality"

[[claim]]
id = "c1"
text = "Layering, lookup order, import, storage and command behavior each have a claim linked to a passing check."
check = "test crates/recipebook-cli/tests/cli.rs::an_imported_profile_is_shown_with_its_source_and_a_new_one_from_the_source_replaces_it"
+++
# Make every model fact lookup rule independently verifiable

## Context

The work on “Every decision of ADR r3kq has a claim and a check” needs a clear condition for completion.

## Current State

Use the command import and withdrawal test as the end-to-end check of persistent lookup and fallback. Keep independent checks on r3kq for each layer, identity, matching order, import replacement, folder storage, library boundary and command contract. Verify both decisions together so one passing command cannot stand in for the individual rules.

## Consequences

Layering, lookup order, import, storage and command behavior each have a claim linked to a passing check.
