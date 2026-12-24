# ADR chrysopoet/recipebook/zq5g: Make every model fact lookup rule independently verifiable

## Context

The work on “Every decision of ADR r3kq has a claim and a check” needs a clear condition for completion.

## Decision

Map each reader decision to an observable result and regression check.

## Consequences

Layering, lookup order, import, storage and command behavior each have a claim linked to a passing check.
