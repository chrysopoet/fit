//! [`Proportion`]: the one place that adds up an estimate and decides whether it fits. It reads
//! through the ports and holds no format, engine or system of its own.

use crate::error::{Error, Result};
use crate::port::{EngineMemory, ModelFacts};
use crate::types::{
    Budget, CacheType, Estimate, Facts, FitRange, Request, Verdict, MAX_BYTES, MAX_CONTEXT,
    MAX_SEQUENCES,
};

/// Predicts the memory of a model on one engine, and holds it against a budget.
pub struct Proportion<M, E> {
    models: M,
    engine: E,
}

/// A request whose facts were read and whose parts were checked, ready to be added up for any
/// context.
struct Prepared<'a> {
    model_id: Option<String>,
    request: &'a Request,
    facts: Facts,
    cache_type: CacheType,
}

/// Inputs and boundary verdicts of a search, including one that found no fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    /// The identity returned by the source, if known.
    pub model_id: Option<String>,
    /// Model inputs used for every candidate.
    pub facts: Facts,
    /// Verdict at the lowest aligned context.
    pub minimum: Verdict,
    /// Highest aligned context considered, whether it fits or not.
    pub highest: u64,
    /// Distance between adjacent candidates in tokens.
    pub step: u64,
    /// The largest fitting candidate, absent when the minimum exceeds budget.
    pub largest: Option<Verdict>,
}

impl<M: ModelFacts, E: EngineMemory> Proportion<M, E> {
    /// Predicts with the facts from `models` and the buffers of `engine`.
    pub fn new(models: M, engine: E) -> Self {
        Proportion { models, engine }
    }

    /// The estimate for the request, term by term.
    pub fn estimate(&self, request: &Request) -> Result<Estimate> {
        let prepared = self.prepare(request)?;
        self.add_up(&prepared, request.context)
    }

    /// Whether the request fits the budget.
    pub fn check(&self, request: &Request, budget: &Budget) -> Result<Verdict> {
        let prepared = self.prepare(request)?;
        verdict(self.add_up(&prepared, request.context)?, budget)
    }

    /// Project the minimum and maximum additional evidence tokens per sequence
    /// against a single reading of the profile. A split verdict means the
    /// evidence size matters. An error leaves fit unknown. Neither grants admission.
    pub fn project(
        &self,
        request: &Request,
        budget: &Budget,
        extra: std::ops::RangeInclusive<u64>,
    ) -> Result<[Verdict; 2]> {
        if extra.is_empty() || request.context == 0 {
            return Err(Error::InvalidRequest {
                detail: "expected a positive base context and ordered token bounds".into(),
            });
        }
        let prepared = self.prepare(request)?;
        let endpoint = |tokens| {
            let context =
                request
                    .context
                    .checked_add(tokens)
                    .ok_or_else(|| Error::InvalidRequest {
                        detail: "projected context overflows".into(),
                    })?;
            verdict(self.add_up(&prepared, context)?, budget)
        };
        Ok([endpoint(*extra.start())?, endpoint(*extra.end())?])
    }

    /// The verdict at the largest context in `range` that fits the budget, or none when even the
    /// smallest does not. The request's own context is not read. The model is read once.
    pub fn fit(
        &self,
        request: &Request,
        budget: &Budget,
        range: &FitRange,
    ) -> Result<Option<Verdict>> {
        Ok(self.fit_decision(request, budget, range)?.largest)
    }

    /// Explain a single context with the same model inputs as [Self::check].
    pub fn check_decision(&self, request: &Request, budget: &Budget) -> Result<Decision> {
        let prepared = self.prepare(request)?;
        let minimum = verdict(self.add_up(&prepared, request.context)?, budget)?;
        Ok(Decision {
            model_id: prepared.model_id,
            facts: prepared.facts,
            largest: minimum.fits.then(|| minimum.clone()),
            minimum,
            highest: request.context,
            step: 1,
        })
    }

    /// Search once and retain the minimum even if it is too large.
    pub fn fit_decision(
        &self,
        request: &Request,
        budget: &Budget,
        range: &FitRange,
    ) -> Result<Decision> {
        let prepared = self.prepare(request)?;
        let (first, last) = steps(&prepared, range)?;
        let at = |k: u64| -> Result<Verdict> {
            verdict(self.add_up(&prepared, k * range.step)?, budget)
        };
        let minimum = at(first)?;
        let mut largest = minimum.fits.then(|| minimum.clone());
        // The estimate never falls as the context grows, so the contexts that fit are a prefix.
        let (mut fits, mut fails) = (first, last + 1);
        while minimum.fits && fails - fits > 1 {
            let middle = fits + (fails - fits) / 2;
            let current = at(middle)?;
            if current.fits {
                fits = middle;
                largest = Some(current);
            } else {
                fails = middle;
            }
        }
        Ok(Decision {
            model_id: prepared.model_id,
            facts: prepared.facts,
            minimum,
            highest: last * range.step,
            step: range.step,
            largest,
        })
    }

    fn prepare<'a>(&self, request: &'a Request) -> Result<Prepared<'a>> {
        if request.sequences == 0 || request.sequences > MAX_SEQUENCES {
            return Err(Error::InvalidRequest {
                detail: format!(
                    "{} sequences is not between 1 and {MAX_SEQUENCES}",
                    request.sequences
                ),
            });
        }
        if request.prompt_cache_bytes > MAX_BYTES {
            return Err(Error::InvalidRequest {
                detail: format!(
                    "a prompt cache of {} bytes is over {MAX_BYTES}",
                    request.prompt_cache_bytes
                ),
            });
        }
        let cache_type = request
            .cache_type
            .unwrap_or_else(|| self.engine.default_cache_type());
        if !self.engine.supports(cache_type) {
            return Err(Error::CacheTypeUnsupported {
                cache_type: cache_type.name().into(),
                engine: self.engine.name().into(),
            });
        }
        let (model_id, facts) = self.models.identified(&request.model, cache_type)?;
        let model = request.model.display().to_string();
        for (name, value) in [
            ("file_size_bytes", facts.weights_bytes),
            ("cache_bytes_per_token", facts.cache_bytes_per_token),
            ("recurrent_state_bytes", facts.recurrent_state_bytes),
        ] {
            if value > MAX_BYTES {
                return Err(Error::ModelUnreadable {
                    model,
                    detail: format!("its {name} of {value} is over {MAX_BYTES}"),
                });
            }
        }
        Ok(Prepared {
            model_id,
            request,
            facts,
            cache_type,
        })
    }

    fn add_up(&self, prepared: &Prepared, context: u64) -> Result<Estimate> {
        let request = prepared.request;
        let facts = &prepared.facts;
        check_context(context, highest_allowed(prepared), request.beyond_trained)?;
        let sequences = u64::from(request.sequences);
        let allocation =
            self.engine
                .allocation(prepared.cache_type, facts, context, request.sequences)?;
        let buffers = allocation.buffers;
        let over = || Error::InvalidRequest {
            detail: format!("the estimate is over {MAX_BYTES} bytes"),
        };
        if buffers > MAX_BYTES {
            return Err(over());
        }
        let cache = facts
            .cache_bytes_per_token
            .checked_mul(allocation.slots)
            .and_then(|b| b.checked_mul(sequences))
            .filter(|b| *b <= MAX_BYTES)
            .ok_or_else(over)?;
        let recurrent = facts.recurrent_state_bytes * sequences;
        let total = [recurrent, buffers, request.prompt_cache_bytes]
            .into_iter()
            .try_fold(facts.weights_bytes + cache, |sum, b| sum.checked_add(b))
            .filter(|b| *b <= MAX_BYTES)
            .ok_or_else(over)?;
        Ok(Estimate {
            context,
            cache_type: prepared.cache_type,
            sequences: request.sequences,
            weights_bytes: facts.weights_bytes,
            cache_bytes: cache,
            recurrent_state_bytes: recurrent,
            engine_buffers_bytes: buffers,
            prompt_cache_bytes: request.prompt_cache_bytes,
            total_bytes: total,
            assumptions: allocation.assumptions,
        })
    }
}

/// The largest context the model allows without `beyond_trained`: its trained context when known.
fn highest_allowed(prepared: &Prepared) -> Option<u64> {
    prepared.facts.trained_context.filter(|t| *t > 0)
}

fn check_context(context: u64, trained: Option<u64>, beyond_trained: bool) -> Result<()> {
    let out = |detail: String| Err(Error::ContextOutOfRange { context, detail });
    if context == 0 {
        return out("a context has at least one token".into());
    }
    if context > MAX_CONTEXT {
        return out(format!("the largest context is {MAX_CONTEXT} tokens"));
    }
    match trained {
        Some(trained) if context > trained && !beyond_trained => out(format!(
            "the model was trained for {trained} tokens; ask beyond it explicitly"
        )),
        _ => Ok(()),
    }
}

/// The first and last multiple of the step, as multipliers, that the range allows.
fn steps(prepared: &Prepared, range: &FitRange) -> Result<(u64, u64)> {
    let invalid = |detail: String| Err(Error::InvalidRequest { detail });
    if range.step == 0 {
        return invalid("the step of a range is at least one token".into());
    }
    if range.lowest == 0 {
        return invalid("the lowest context of a range is at least one token".into());
    }
    let trained = highest_allowed(prepared);
    let highest = match range.highest {
        Some(highest) => {
            check_context(highest, trained, prepared.request.beyond_trained)?;
            highest
        }
        None => trained.unwrap_or(MAX_CONTEXT).min(MAX_CONTEXT),
    };
    let first = range.lowest.div_ceil(range.step);
    let last = highest / range.step;
    if first == 0 || first > last {
        return Err(Error::ContextOutOfRange {
            context: range.lowest,
            detail: format!(
                "no multiple of {} lies between {} and {highest}",
                range.step, range.lowest
            ),
        });
    }
    Ok((first, last))
}

fn verdict(estimate: Estimate, budget: &Budget) -> Result<Verdict> {
    if budget.bytes == 0 || budget.bytes > MAX_BYTES {
        return Err(Error::InvalidBudget {
            detail: format!("{} bytes is not between 1 and {MAX_BYTES}", budget.bytes),
        });
    }
    // Both are at most MAX_BYTES, which is far below i64::MAX.
    let margin = budget.capacity().margin(estimate.allocated()) as i64;
    Ok(Verdict {
        fits: margin >= 0,
        estimate,
        budget: *budget,
        margin_bytes: margin,
    })
}
