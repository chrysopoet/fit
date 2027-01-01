//! Pre-load memory fit (`check` and `fit`) command composition and output formatting.

use std::path::{Path, PathBuf};

use clap::Args;
use poet_fit::Formats;
use poet_fit_calc::facts::RecipebookFacts;
use poet_fit_calc::llamacpp::LlamaCpp;
use poet_fit_calc::machine::{self, BudgetSource};
use poet_fit_calc::mlx::Mlx;
use poet_fit_calc::{
    Budget, CacheType, Decision, EngineMemory, Estimate, FitRange, Proportion, Request, Verdict,
};
use poet_fit_fs::FsStore;
use serde_json::{json, Value};

use crate::error::Failure;
use crate::{out, supplied_options, units};

/// Shared options for `poet-fit check` and `poet-fit fit`.
#[derive(Args)]
pub struct FitShared {
    /// The model: a GGUF file or an MLX folder.
    pub model: PathBuf,
    /// The engine that is to run the model: llama.cpp or mlx.
    #[arg(long, default_value = "llama.cpp")]
    pub engine: String,
    /// Cache layout. GGUF supports f16, q8_0 and q4_0. MLX supports f16, mlx_q8_g64 and mlx_q4_g64.
    #[arg(long)]
    pub cache_type: Option<String>,
    /// MLX only: the prefill step, in tokens, which MLX's figure is for. 2048 when not given.
    #[arg(long, value_name = "TOKENS")]
    pub prefill_step: Option<String>,
    /// The sequences the engine runs at once, each with its own cache.
    #[arg(long, default_value_t = 1)]
    pub sequences: u32,
    /// The memory the engine may keep saved prompts in, such as 256MiB (llama-server's --cache-ram).
    #[arg(long, default_value = "0B", value_name = "SIZE")]
    pub prompt_cache: String,
    /// The memory the model may take, such as 12GiB. Else this machine's: the GPU's limit on macOS,
    /// the total memory on Linux and Windows, where a separate GPU's memory is not read.
    #[arg(long, value_name = "SIZE")]
    pub budget: Option<String>,
    /// Allow a context larger than the model was trained for.
    #[arg(long)]
    pub beyond_trained: bool,
    /// Include resolved inputs, budget source and minimum estimate. Exit zero means estimation succeeded even if no context fits.
    #[arg(long)]
    pub explain: bool,
}

#[derive(Args)]
pub struct CheckArgs {
    #[command(flatten)]
    pub shared: FitShared,
    /// The context, in tokens, such as 32768 or 32k (k is 1,024).
    #[arg(long, value_name = "TOKENS")]
    pub context: String,
}

#[derive(Args)]
pub struct FitArgs {
    #[command(flatten)]
    pub shared: FitShared,
    /// The contexts are multiples of this, in tokens.
    #[arg(long, default_value = "1k", value_name = "TOKENS")]
    pub step: String,
    /// The smallest context to consider, in tokens.
    #[arg(long, default_value = "1k", value_name = "TOKENS")]
    pub lowest: String,
    /// The largest context to consider, in tokens. The model's trained context when not given.
    #[arg(long, value_name = "TOKENS")]
    pub highest: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EngineKind {
    LlamaCpp,
    Mlx,
}

impl EngineKind {
    const ALL: [Self; 2] = [Self::LlamaCpp, Self::Mlx];

    fn cli_name(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Mlx => "mlx",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Mlx => "MLX",
        }
    }

    fn parse(name: &str) -> Result<Self, Failure> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.cli_name() == name)
            .ok_or_else(|| {
                let names = Self::ALL.map(Self::cli_name).join(", ");
                Failure::usage(format!(
                    "the engine {name:?} is not supported; the engines are: {names}"
                ))
            })
    }

    fn build(self, prefill_step: Option<u32>) -> Result<Box<dyn EngineMemory>, Failure> {
        match (self, prefill_step) {
            (Self::LlamaCpp, None) => Ok(Box::new(LlamaCpp)),
            (Self::LlamaCpp, Some(_)) => Err(Failure::usage(
                "--prefill-step applies to --engine mlx only",
            )),
            (Self::Mlx, None) => Ok(Box::new(Mlx::default())),
            (Self::Mlx, Some(step)) => Mlx::new(step)
                .map(|mlx| Box::new(mlx) as Box<dyn EngineMemory>)
                .map_err(|e| Failure::from_fit(&e)),
        }
    }

    fn narrower_caches(self, current: CacheType) -> &'static [CacheType] {
        match (self, current) {
            (Self::LlamaCpp, CacheType::F16) => &[CacheType::Q8_0, CacheType::Q4_0],
            (Self::LlamaCpp, CacheType::Q8_0) => &[CacheType::Q4_0],
            (Self::Mlx, CacheType::F16) => &[CacheType::MlxQ8G64, CacheType::MlxQ4G64],
            (Self::Mlx, CacheType::MlxQ8G64) => &[CacheType::MlxQ4G64],
            _ => &[],
        }
    }
}

pub fn engine_names() -> Vec<&'static str> {
    EngineKind::ALL
        .into_iter()
        .map(EngineKind::display_name)
        .collect()
}

type Composed = Proportion<RecipebookFacts<Formats, FsStore>, Box<dyn EngineMemory>>;

struct Setup {
    service: Composed,
    engine: EngineKind,
    request: Request,
    budget: Budget,
    source: BudgetSource,
}

impl Setup {
    fn alternative(&self, decision: &Decision) -> Option<(u32, u64)> {
        if self.engine == EngineKind::Mlx {
            Mlx::fitting_step(decision)
        } else {
            None
        }
    }

    fn max_fitting_context(&self, upper_exclusive: u64) -> Option<u64> {
        let highest = upper_exclusive.checked_sub(1)?;
        if highest == 0 {
            return None;
        }
        let ranges = [
            (highest >= 1024).then_some(FitRange {
                step: 1024,
                lowest: 1024,
                highest: Some(highest),
            }),
            (highest >= 256).then_some(FitRange {
                step: 256,
                lowest: 256,
                highest: Some(highest),
            }),
            Some(FitRange {
                step: 1,
                lowest: 1,
                highest: Some(highest),
            }),
        ];
        for range in ranges.into_iter().flatten() {
            if let Ok(Some(verdict)) = self.service.fit(&self.request, &self.budget, &range) {
                return Some(verdict.estimate.context);
            }
        }
        None
    }

    fn advice(&self, decision: &Decision, search: bool) -> Option<String> {
        let active = if search {
            decision.largest.as_ref()
        } else {
            Some(&decision.minimum)
        };
        if let Some(v) = active.filter(|v| v.fits) {
            let margin_u64 = u64::try_from(v.margin_bytes).ok()?;
            if margin_u64.saturating_mul(10) >= v.budget.bytes {
                return None;
            }
            let pct = (margin_u64 as f64) * 100.0 / (v.budget.bytes as f64);
            for &cache in self.engine.narrower_caches(v.estimate.cache_type) {
                let alt = Request {
                    cache_type: Some(cache),
                    context: v.estimate.context,
                    ..self.request.clone()
                };
                if let Ok(alt_v) = self.service.check(&alt, &self.budget) {
                    if alt_v.estimate.total_bytes < v.estimate.total_bytes {
                        let saved = v.estimate.total_bytes - alt_v.estimate.total_bytes;
                        return Some(format!(
                            "suggestion: tight margin ({} left, {pct:.1}% of budget); consider --cache-type {} (saves {}) or a smaller --context for OS headroom.",
                            size(margin_u64),
                            cache.name(),
                            size(saved),
                        ));
                    }
                }
            }
            return Some(format!(
                "suggestion: tight margin ({} left, {pct:.1}% of budget); consider a smaller --context or larger --budget for OS headroom.",
                size(margin_u64),
            ));
        }

        let minimum = &decision.minimum;
        let e = &minimum.estimate;
        let mut actions = Vec::new();
        if search {
            let range = FitRange {
                step: decision.step,
                lowest: e.context,
                highest: Some(decision.highest),
            };
            for &cache in self.engine.narrower_caches(e.cache_type) {
                let alt = Request {
                    cache_type: Some(cache),
                    ..self.request.clone()
                };
                if let Ok(Some(alt_v)) = self.service.fit(&alt, &self.budget, &range) {
                    actions.push(format!(
                        "use --cache-type {} (fits up to {} tokens)",
                        cache.name(),
                        alt_v.estimate.context
                    ));
                    break;
                }
            }
            if let Some(ctx) = self.max_fitting_context(e.context) {
                actions.push(format!("lower --lowest to {ctx} tokens"));
            }
            if let Some((step, total)) = self.alternative(decision) {
                actions.push(format!(
                    "set --prefill-step {step} (fits {} tokens at {})",
                    e.context,
                    size(total)
                ));
            }
        } else {
            for &cache in self.engine.narrower_caches(e.cache_type) {
                let alt = Request {
                    cache_type: Some(cache),
                    ..self.request.clone()
                };
                if let Ok(alt_v) = self.service.check(&alt, &self.budget) {
                    if alt_v.fits {
                        actions.push(format!(
                            "use --cache-type {} (fits at {})",
                            cache.name(),
                            size(alt_v.estimate.total_bytes)
                        ));
                        break;
                    }
                }
            }
            if let Some(ctx) = self.max_fitting_context(e.context) {
                actions.push(format!("reduce --context to {ctx} tokens"));
            }
            if let Some((step, total)) = self.alternative(decision) {
                actions.push(format!(
                    "set --prefill-step {step} (fits at {})",
                    size(total)
                ));
            }
        }

        if !actions.is_empty() {
            if e.cache_bytes > 0 && e.weights_bytes <= self.budget.bytes {
                return Some(format!(
                    "suggestion: weights fit, but KV cache exceeds budget; {}.",
                    actions.join(" or ")
                ));
            }
            return Some(format!("suggestion: {}.", actions.join(" or ")));
        }

        Some(format!(
            "suggestion: model weights and engine overhead exceed the {} budget; try a smaller quantization or increase --budget.",
            size(self.budget.bytes)
        ))
    }

    fn print(
        &self,
        json_out: bool,
        explain: bool,
        decision: &Decision,
        search: bool,
    ) -> Result<(), Failure> {
        let minimum = &decision.minimum;
        let engine = self.engine.display_name();
        if json_out {
            let result = if search {
                fit_json(
                    &self.request,
                    engine,
                    &self.budget,
                    decision.largest.as_ref(),
                )
            } else {
                check_json(&self.request, engine, minimum)
            };
            if explain {
                return out(&details(self, decision, result).to_string());
            }
            return out(&result.to_string());
        }
        if search {
            out(&fit_text(engine, &self.budget, decision.largest.as_ref()))?;
            if decision.largest.is_none() {
                out(&format!(
                    "minimum {} tokens, shortfall {} bytes",
                    minimum.estimate.context,
                    minimum.margin_bytes.unsigned_abs()
                ))?;
                out(&check_text(engine, minimum))?;
            }
        } else {
            out(&check_text(engine, minimum))?;
        }
        if let Some(tip) = self.advice(decision, search) {
            out(&tip)?;
        }
        if search || explain {
            out(&format!(
                "aligned range {}..={} tokens, step {}",
                minimum.estimate.context, decision.highest, decision.step
            ))?;
        }
        if explain {
            out(&format!(
                "model {}  trained context {}  cache {} bytes/token  options {}",
                decision.model_id.as_deref().unwrap_or("unknown"),
                json!(decision.facts.trained_context),
                decision.facts.cache_bytes_per_token,
                supplied_options().join(" ")
            ))?;
            if let Some((step, total)) = self.alternative(decision) {
                out(&format!(
                    "At {} tokens, --prefill-step {step} would fit at {total} bytes. Set MLX --prefill-step-size {step} to match.",
                    minimum.estimate.context
                ))?;
            }
        }
        if explain || self.budget.gpu_limit_unknown() {
            out(budget_reason(self.source))?;
        }
        Ok(())
    }
}

fn compose(
    store: Option<&Path>,
    args: &FitShared,
    context: Option<&str>,
) -> Result<Setup, Failure> {
    let engine_kind = EngineKind::parse(&args.engine)?;
    let prefill_step = args
        .prefill_step
        .as_deref()
        .map(|s| {
            let tokens = units::tokens(s, "--prefill-step")?;
            u32::try_from(tokens).map_err(|_| {
                Failure::usage(format!(
                    "--prefill-step {s} is too large for a prefill step"
                ))
            })
        })
        .transpose()?;
    let engine = engine_kind.build(prefill_step)?;
    let request = Request {
        cache_type: args
            .cache_type
            .as_deref()
            .map(CacheType::parse)
            .transpose()
            .map_err(|e| Failure::from_fit(&e))?,
        sequences: args.sequences,
        prompt_cache_bytes: units::bytes(&args.prompt_cache, "--prompt-cache")?,
        beyond_trained: args.beyond_trained,
        ..Request::new(
            &args.model,
            context
                .map(|c| units::tokens(c, "--context"))
                .transpose()?
                .unwrap_or(1),
        )
    };
    let bytes = args
        .budget
        .as_deref()
        .map(|size| units::bytes(size, "--budget"))
        .transpose()?;
    let (budget, source) = machine::budget(bytes).map_err(|e| Failure::from_fit(&e))?;
    let book = crate::open_book(store, false).map_err(|e| {
        Failure::from_fit(&poet_fit_calc::Error::ModelUnreadable {
            model: args.model.display().to_string(),
            detail: format!("poet-fit's store cannot be opened: {e}"),
        })
    })?;
    Ok(Setup {
        service: Proportion::new(RecipebookFacts::new(book), engine),
        engine: engine_kind,
        request,
        budget,
        source,
    })
}

pub fn run_check(store: Option<&Path>, json_out: bool, args: &CheckArgs) -> Result<(), Failure> {
    let setup = compose(store, &args.shared, Some(&args.context))?;
    let decision = setup
        .service
        .check_decision(&setup.request, &setup.budget)
        .map_err(|e| Failure::from_fit(&e))?;
    setup.print(json_out, args.shared.explain, &decision, false)
}

pub fn run_fit(store: Option<&Path>, json_out: bool, args: &FitArgs) -> Result<(), Failure> {
    let setup = compose(store, &args.shared, None)?;
    let range = FitRange {
        step: units::tokens(&args.step, "--step")?,
        lowest: units::tokens(&args.lowest, "--lowest")?,
        highest: args
            .highest
            .as_deref()
            .map(|h| units::tokens(h, "--highest"))
            .transpose()?,
    };
    let decision = setup
        .service
        .fit_decision(&setup.request, &setup.budget, &range)
        .map_err(|e| Failure::from_fit(&e))?;
    setup.print(json_out, args.shared.explain, &decision, true)
}

pub fn budget_reason(source: BudgetSource) -> &'static str {
    match source {
        BudgetSource::Explicit => "Explicit byte budget. No machine probe ran.",
        BudgetSource::WorkingSet => {
            "The smaller of the stated GPU working set and total physical memory."
        }
        BudgetSource::NoDevice => "No GPU device was available. Using total physical memory.",
        BudgetSource::Unreadable => {
            "The GPU gave no usable working set. Using total physical memory."
        }
        BudgetSource::PhysicalOnly => "The machine adapter reads total physical memory only.",
    }
}

fn details(setup: &Setup, d: &Decision, result: Value) -> Value {
    let e = &d.minimum.estimate;
    let mut details = json!({
        "result": result,
        "model_id": d.model_id,
        "supplied_options": supplied_options(),
        "budget_reason": budget_reason(setup.source),
        "trained_context": d.facts.trained_context,
        "cache_bytes_per_token": d.facts.cache_bytes_per_token,
        "recurrent_bytes_per_sequence": d.facts.recurrent_state_bytes,
        "beyond_trained": setup.request.beyond_trained,
        "minimum": estimate_json(e),
        "highest": d.highest,
        "step": d.step,
        "shortfall_bytes": if d.minimum.fits { 0 } else { d.minimum.margin_bytes.unsigned_abs() },
    });
    if let Some((step, total)) = setup.alternative(d) {
        details["mlx_alternative"] = json!({"prefill_step": step, "total_bytes": total});
    }
    details
}

fn estimate_json(e: &Estimate) -> Value {
    json!({
        "context": e.context,
        "cache_type": e.cache_type.name(),
        "sequences": e.sequences,
        "weights_bytes": e.weights_bytes,
        "cache_bytes": e.cache_bytes,
        "recurrent_state_bytes": e.recurrent_state_bytes,
        "engine_buffers_bytes": e.engine_buffers_bytes,
        "prompt_cache_bytes": e.prompt_cache_bytes,
        "total_bytes": e.total_bytes,
        "assumptions": e.assumptions.iter().map(|(name, value)| json!({"name": name, "value": value})).collect::<Vec<_>>(),
    })
}

fn budget_json(b: &Budget) -> Value {
    json!({
        "bytes": b.bytes,
        "source": if b.machine.is_some() { "machine" } else { "given" },
        "total_bytes": b.machine.map(|m| m.total_bytes),
        "gpu_limit_bytes": b.machine.and_then(|m| m.gpu_limit_bytes),
        "gpu_limit_unknown": b.gpu_limit_unknown(),
    })
}

fn check_json(request: &Request, engine: &str, v: &Verdict) -> Value {
    json!({
        "model": request.model.display().to_string(),
        "engine": engine,
        "fits": v.fits,
        "margin_bytes": v.margin_bytes,
        "estimate": estimate_json(&v.estimate),
        "budget": budget_json(&v.budget),
    })
}

fn fit_json(request: &Request, engine: &str, budget: &Budget, v: Option<&Verdict>) -> Value {
    json!({
        "model": request.model.display().to_string(),
        "engine": engine,
        "context": v.map(|v| v.estimate.context),
        "margin_bytes": v.map(|v| v.margin_bytes),
        "estimate": v.map(|v| estimate_json(&v.estimate)),
        "budget": budget_json(budget),
    })
}

/// A size for people: GiB from one GiB up, else MiB, else bytes.
fn size(bytes: u64) -> String {
    const MIB: f64 = 1048576.0;
    let b = bytes as f64;
    if b >= 1024.0 * MIB {
        format!("{:.2} GiB", b / (1024.0 * MIB))
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else {
        format!("{bytes} B")
    }
}

fn breakdown(engine: &str, e: &Estimate) -> String {
    let sequences = if e.sequences == 1 {
        "1 sequence".to_string()
    } else {
        format!("{} sequences", e.sequences)
    };
    [
        format!("  weights          {}", size(e.weights_bytes)),
        format!(
            "  cache            {}  ({} tokens, {}, {sequences})",
            size(e.cache_bytes),
            e.context,
            e.cache_type.name()
        ),
        format!("  recurrent state  {}", size(e.recurrent_state_bytes)),
        format!(
            "  engine buffers   {}  ({engine})",
            size(e.engine_buffers_bytes)
        ),
        format!("  prompt cache     {}", size(e.prompt_cache_bytes)),
    ]
    .join("\n")
}

fn budget_text(b: &Budget) -> String {
    match b.machine {
        None => "budget: given".into(),
        Some(m) => match m.gpu_limit_bytes {
            Some(limit) => format!(
                "budget: the GPU's limit, {} of {} in total",
                size(limit.min(m.total_bytes)),
                size(m.total_bytes)
            ),
            None => format!(
                "budget: the total memory, {}; a separate GPU's memory is not read",
                size(m.total_bytes)
            ),
        },
    }
}

fn margin(v: &Verdict) -> String {
    let amount = size(v.margin_bytes.unsigned_abs());
    if v.fits {
        format!("{amount} left")
    } else {
        format!("{amount} missing")
    }
}

fn check_text(engine: &str, v: &Verdict) -> String {
    format!(
        "{}: {} of {} ({})\n{}\n{}",
        if v.fits { "fits" } else { "does not fit" },
        size(v.estimate.total_bytes),
        size(v.budget.bytes),
        margin(v),
        breakdown(engine, &v.estimate),
        budget_text(&v.budget)
    )
}

fn fit_text(engine: &str, budget: &Budget, v: Option<&Verdict>) -> String {
    match v {
        Some(v) => format!(
            "largest context that fits: {} tokens, {} of {} ({})\n{}\n{}",
            v.estimate.context,
            size(v.estimate.total_bytes),
            size(v.budget.bytes),
            margin(v),
            breakdown(engine, &v.estimate),
            budget_text(budget)
        ),
        None => format!(
            "no context in the range fits {}\n{}",
            size(budget.bytes),
            budget_text(budget)
        ),
    }
}
