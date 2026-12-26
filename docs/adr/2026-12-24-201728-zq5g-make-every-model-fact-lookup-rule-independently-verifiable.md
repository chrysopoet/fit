# ADR chrysopoet/recipebook/zq5g: Make every model fact lookup rule independently verifiable

## Context

The work on “Every decision of ADR r3kq has a claim and a check” needs a clear condition for completion.

## Decision

Use the command import and withdrawal test as the end-to-end check of persistent lookup and fallback. Keep independent checks on r3kq for each layer, identity, matching order, import replacement, folder storage, library boundary and command contract. Verify both decisions together so one passing command cannot stand in for the individual rules.

## Consequences

Layering, lookup order, import, storage and command behavior each have a claim linked to a passing check.
