//! The `poet-fit` command. It parses arguments, calls the libraries and prints the answer; every
//! rule is in the library crates. The shape of its output is in `poet-fit schema`.

mod error;
mod fit;
mod schema;
mod units;

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{ArgGroup, Args, Parser, Subcommand};
use poet_fit::{
    Condition, Conditions, Fact, FactName, Formats, ModelId, ModelRef, Profile, Recipebook, Record,
    Value, ValueKind,
};
use poet_fit_fs::FsStore;
use poet_fit_gguf::GgufFiles;
use poet_fit_mlx::MlxFiles;
use serde_json::{json, Value as Json};

use error::Failure;

const START_HERE: &str = "\
Start here:
  poet-fit show model.gguf                       what is known about a model, read from its file
  poet-fit show model.gguf --json                the same, as JSON
  poet-fit check model.gguf --context 4k         whether a model fits this machine, with the breakdown
  poet-fit fit model.gguf --budget 12GiB         the largest context that fits in 12 GiB
  poet-fit record --input speed.json             add a measured value (see `poet-fit schema` for the input)
  poet-fit import --input profile.json           keep a recommended profile (see `poet-fit schema` for the input)
  poet-fit list                                  the models something is kept for

poet-fit inspects local model facts and predicts pre-load RAM and KV-cache fit. `poet-fit schema`
prints the JSON Schema of the input and of every --json output, with the name, unit and conditions of each fact.";

#[derive(Parser)]
#[command(
    name = "poet-fit",
    version,
    about = "Local model fact database and pre-load RAM/KV-cache fit predictor.",
    after_help = START_HERE
)]
struct Cli {
    /// Print JSON on standard output, and JSON errors on standard error.
    #[arg(long, global = true)]
    json: bool,
    /// The folder of the store. Else the environment variable POET_FIT_DIR, else ~/.chrysopoet/poet-fit.
    #[arg(long, global = true, value_name = "DIR")]
    store: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show what is known about a model: the facts of its file, recommended values and measurements.
    Show(Box<ShowArgs>),
    /// Whether a model with a context fits the budget, with the memory estimate term by term.
    Check(fit::CheckArgs),
    /// The largest context that fits the budget: a multiple of --step from --lowest to --highest.
    Fit(fit::FitArgs),
    /// Add a measured value. The input is JSON, from --input or standard input; see `poet-fit schema`.
    Record(RecordArgs),
    /// Keep a recommended profile for a model. The input is JSON, from --input or standard input;
    /// see `poet-fit schema`.
    Import(ImportArgs),
    /// List the models something is kept for.
    List,
    /// Print the JSON Schema of the input and of every --json output.
    Schema,
}

#[derive(Args)]
#[command(group(ArgGroup::new("model").required(true).args(["file", "id"])))]
struct ShowArgs {
    /// Read source facts without creating or changing cache files.
    #[arg(long, conflicts_with = "refresh")]
    inspect: bool,
    /// Rebuild derived data even if the file stamp has not changed.
    #[arg(long, requires = "file")]
    refresh: bool,
    /// Explain a named fact, including matching entries in precedence order.
    #[arg(long, value_name = "FACT")]
    explain: Option<String>,
    /// The model: a GGUF file or an MLX folder. Its facts are read from it, and kept for later.
    file: Option<PathBuf>,
    /// A model already known, by the SHA-256 of its file.
    #[arg(long, value_name = "SHA256")]
    id: Option<String>,
    /// Only facts that hold under this engine.
    #[arg(long)]
    engine: Option<String>,
    /// Only facts that hold under this engine version.
    #[arg(long)]
    engine_version: Option<String>,
    /// Only facts measured on this machine.
    #[arg(long)]
    machine: Option<String>,
    /// Cache layout (f16 by default), q8_0 or q4_0 for GGUF, mlx_q8_g64 or mlx_q4_g64 for MLX.
    #[arg(long)]
    cache_type: Option<String>,
    /// Only speeds measured at this depth of context, in tokens.
    #[arg(long)]
    context: Option<String>,
    /// Only effective contexts found by testing this context size, in tokens.
    #[arg(long)]
    tested_context: Option<String>,
    /// Only effective contexts found by this probe.
    #[arg(long)]
    probe: Option<String>,
    /// Only effective contexts found by this version of the probe.
    #[arg(long)]
    probe_version: Option<String>,
}

#[derive(Args)]
struct ImportArgs {
    /// Review the replacement. Save the JSON output for --expect.
    #[arg(long, conflicts_with = "expect")]
    dry_run: bool,
    /// Apply only the replacement in a saved JSON preview.
    #[arg(long, value_name = "PREVIEW")]
    expect: Option<PathBuf>,
    /// The JSON file to read. Without it, standard input.
    #[arg(long, value_name = "FILE")]
    input: Option<PathBuf>,
}

#[derive(Args)]
struct RecordArgs {
    /// The JSON file to read. Without it, standard input.
    #[arg(long, value_name = "FILE")]
    input: Option<PathBuf>,
}

fn main() -> ExitCode {
    let json = wants_json(std::env::args());
    let fit_explain = is_fit_subcommand_with_explain(std::env::args());
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) if e.use_stderr() => {
            let first = e.to_string();
            let first = first
                .lines()
                .next()
                .unwrap_or("")
                .trim_start_matches("error: ")
                .to_string();
            return fail(&Failure::usage(first), json, fit_explain);
        }
        Err(e) => {
            // Help and version go to standard output and are not errors.
            let _ = e.print();
            return ExitCode::SUCCESS;
        }
    };
    let explain = match &cli.command {
        Command::Check(args) => args.shared.explain,
        Command::Fit(args) => args.shared.explain,
        _ => false,
    };
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => fail(&failure, cli.json, explain),
    }
}

/// Whether `--json` is given before the command's own arguments end.
fn wants_json(args: impl Iterator<Item = String>) -> bool {
    args.skip(1)
        .take_while(|a| a != "--")
        .any(|a| a == "--json")
}

/// Whether the invocation targets `check` or `fit` with `--explain` before `--`.
fn is_fit_subcommand_with_explain(args: impl Iterator<Item = String>) -> bool {
    let items: Vec<String> = args.skip(1).take_while(|a| a != "--").collect();
    let is_fit = items.iter().any(|a| a == "check" || a == "fit");
    is_fit && items.iter().any(|a| a == "--explain")
}

pub(crate) fn supplied_options() -> Vec<String> {
    std::env::args()
        .skip(1)
        .take_while(|s| s != "--")
        .filter(|s| s.starts_with("--") && s != "--json" && s != "--explain")
        .map(|s| s.split('=').next().unwrap_or_default().to_owned())
        .collect()
}

fn fail(failure: &Failure, json: bool, explain: bool) -> ExitCode {
    let text = if json {
        let mut report = json!({"error": {"code": failure.code, "message": failure.message}});
        if explain {
            report["context"] = json!({
                "exit": failure.exit,
                "arguments": supplied_options(),
                "size_units": units::sizes(),
                "token_units": ["tokens", "k", "K"],
                "fact": failure.fact,
            });
        }
        report.to_string()
    } else {
        format!("poet-fit: {}", failure.message)
    };
    let _ = writeln!(std::io::stderr(), "{text}");
    ExitCode::from(failure.exit)
}

/// Prints a line of the result. A closed output is the end of the command, not a failure to report.
pub(crate) fn out(line: &str) -> Result<(), Failure> {
    match writeln!(std::io::stdout(), "{line}") {
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => std::process::exit(141),
        Err(e) => Err(Failure {
            fact: None,
            code: error::OUTPUT,
            message: format!("cannot write the result: {e}"),
            exit: 1,
        }),
        Ok(()) => Ok(()),
    }
}

pub(crate) fn open_book(
    store: Option<&Path>,
    inspect: bool,
) -> poet_fit::Result<Recipebook<Formats, FsStore>> {
    let dir = poet_fit_fs::location(store, &|name| std::env::var(name).ok())?;
    let store = if inspect {
        FsStore::inspect(&dir)
    } else {
        FsStore::open(&dir)?
    };
    Ok(Recipebook::new(
        Formats::new().with(GgufFiles).with(MlxFiles),
        store,
    ))
}

fn book(cli: &Cli) -> Result<Recipebook<Formats, FsStore>, Failure> {
    let inspect = matches!(&cli.command, Command::Show(args) if args.inspect)
        || matches!(&cli.command, Command::Import(args) if args.dry_run);
    open_book(cli.store.as_deref(), inspect).map_err(|e| Failure::from_core(&e))
}

fn run(cli: &Cli) -> Result<(), Failure> {
    match &cli.command {
        Command::Schema => {
            out(&serde_json::to_string_pretty(&schema::document()).expect("a schema is JSON"))
        }
        Command::Show(args) => show(cli, args),
        Command::Check(args) => fit::run_check(cli.store.as_deref(), cli.json, args),
        Command::Fit(args) => fit::run_fit(cli.store.as_deref(), cli.json, args),
        Command::Record(args) => record(cli, args),
        Command::Import(args) => import(cli, args),
        Command::List => {
            let ids = book(cli)?.list().map_err(|e| Failure::from_core(&e))?;
            if cli.json {
                out(
                    &json!({"models": ids.iter().map(ModelId::as_str).collect::<Vec<_>>()})
                        .to_string(),
                )
            } else {
                ids.iter().try_for_each(|id| out(id.as_str()))
            }
        }
    }
}

fn conditions_of(args: &ShowArgs) -> Result<Conditions, Failure> {
    let given = [
        (Condition::Engine, &args.engine),
        (Condition::EngineVersion, &args.engine_version),
        (Condition::Machine, &args.machine),
        (Condition::CacheType, &args.cache_type),
        (Condition::Context, &args.context),
        (Condition::TestedContext, &args.tested_context),
        (Condition::Probe, &args.probe),
        (Condition::ProbeVersion, &args.probe_version),
    ];
    let mut conditions = Conditions::none();
    for (condition, value) in given {
        if let Some(v) = value {
            conditions = conditions
                .with(condition, v)
                .map_err(|e| Failure::from_core(&e))?;
        }
    }
    Ok(conditions)
}

fn show(cli: &Cli, args: &ShowArgs) -> Result<(), Failure> {
    let conditions = conditions_of(args)?;
    let model = match (&args.file, &args.id) {
        (Some(file), _) => ModelRef::File(file.clone()),
        (None, Some(id)) => ModelRef::Id(ModelId::parse(id).map_err(|e| Failure::from_core(&e))?),
        (None, None) => unreachable!("clap model ArgGroup requires file or --id"),
    };
    let mode = if args.inspect {
        poet_fit::LookupMode::Inspect
    } else if args.refresh {
        poet_fit::LookupMode::Refresh
    } else {
        poet_fit::LookupMode::Cached
    };
    let trace = args
        .explain
        .as_deref()
        .map(FactName::parse)
        .transpose()
        .map_err(|e| Failure::from_core(&e))?;
    let answer = book(cli)?
        .lookup_with(&model, &conditions, mode, trace)
        .map_err(|e| Failure::from_core(&e))?;
    if let Some(name) = trace {
        return explain(cli.json, &answer, name, &conditions);
    }
    let profile = answer.profile;
    if cli.json {
        out(&profile_json(&profile).to_string())
    } else {
        out(&format!("model {}", profile.id))?;
        profile.facts.iter().try_for_each(|f| out(&fact_line(f)))
    }
}

fn explain(
    json: bool,
    answer: &poet_fit::Explanation,
    name: FactName,
    asked: &Conditions,
) -> Result<(), Failure> {
    let status = if !answer.matching.is_empty() {
        "selected"
    } else if answer.excluded > 0 {
        "conditions_unmatched"
    } else {
        "missing_metadata"
    };
    let cache = asked.cache_type().unwrap_or_default().name();
    let id = answer.profile.id.as_str();
    let next = match status {
        "selected" => None,
        "conditions_unmatched" => Some(format!("poet-fit show --id {id} --explain {}", name.key())),
        _ => Some("poet-fit schema".to_string()),
    };
    let rule = "File, recommendation, measurement. Newest time within a layer wins, then last stored entry. Winner appears last.";
    if json {
        return out(&json!({
            "model": id, "fact": name.key(), "status": status, "conditions": conditions_json(asked),
            "file_cache_type": cache, "cached_file": answer.cached_file, "excluded": answer.excluded,
            "matching": answer.matching.iter().map(fact_json).collect::<Vec<_>>(), "precedence": rule, "next": next,
        }).to_string());
    }
    out(&format!("model {id}  {}  {status}", name.key()))?;
    out(&format!(
        "conditions {}  file cache type {cache}  cached file {}  excluded {}",
        conditions_json(asked),
        answer.cached_file,
        answer.excluded
    ))?;
    out(rule)?;
    for fact in &answer.matching {
        out(&fact_line(fact))?;
        out(&format!(
            "  time_ms {}  source {}",
            json!(fact.measured_at_ms),
            json!(fact.source)
        ))?;
    }
    if let Some(command) = next {
        out(&format!("Try {command}"))?;
    }
    Ok(())
}

fn value_json(value: &Value) -> Json {
    match value {
        Value::Integer(n) => json!(n),
        Value::Float(x) => json!(x),
        Value::Text(t) => json!(t),
        Value::Flag(b) => json!(b),
    }
}

fn conditions_json(conditions: &Conditions) -> Json {
    Json::Object(
        conditions
            .iter()
            .map(|(c, v)| (c.name().to_string(), json!(v)))
            .collect(),
    )
}

fn fact_json(f: &Fact) -> Json {
    json!({
        "fact": f.name.key(), "value": value_json(&f.value), "unit": f.name.spec().unit, "layer": f.layer.name(),
        "conditions": conditions_json(&f.conditions), "measured_at_ms": f.measured_at_ms,
        "source": f.source,
    })
}

fn profile_json(profile: &Profile) -> Json {
    let facts: Vec<Json> = profile.facts.iter().map(fact_json).collect();
    json!({"model": profile.id.as_str(), "facts": facts})
}

fn fact_line(f: &Fact) -> String {
    let value = match &f.value {
        Value::Integer(n) => n.to_string(),
        Value::Float(x) => x.to_string(),
        Value::Text(t) => t.clone(),
        Value::Flag(b) => b.to_string(),
    };
    let unit = f.name.spec().unit;
    let from = f
        .source
        .as_ref()
        .map_or(String::new(), |s| format!(": {s}"));
    format!(
        "{} = {value}{}{} ({}{from})",
        f.name.key(),
        if unit.is_empty() { "" } else { " " },
        unit,
        f.layer.name()
    )
}

fn unreadable(what: String) -> Failure {
    Failure {
        fact: None,
        code: "unreadable_file",
        message: what,
        exit: 1,
    }
}

/// The most a command reads as input, from a file or standard input, in bytes.
const MAX_INPUT_BYTES: u64 = poet_fit_profile::MAX_DOCUMENT_BYTES as u64;

fn read_input(input: &Option<PathBuf>) -> Result<String, Failure> {
    let mut text = String::new();
    let read = match input {
        Some(path) => std::fs::File::open(path)
            .and_then(|f| f.take(MAX_INPUT_BYTES + 1).read_to_string(&mut text))
            .map_err(|e| unreadable(format!("cannot read {}: {e}", path.display())))?,
        None if std::io::stdin().is_terminal() => {
            return Err(Failure::usage(
                "give the input with --input FILE, or on standard input",
            ))
        }
        None => std::io::stdin()
            .take(MAX_INPUT_BYTES + 1)
            .read_to_string(&mut text)
            .map_err(|e| unreadable(format!("cannot read standard input: {e}")))?,
    };
    if read as u64 > MAX_INPUT_BYTES {
        return Err(invalid(format!(
            "the input is over {MAX_INPUT_BYTES} bytes"
        )));
    }
    Ok(text)
}

fn invalid(detail: impl Into<String>) -> Failure {
    Failure::from_core(&poet_fit::Error::InvalidInput {
        detail: detail.into(),
    })
}

/// The record in `record`'s input, and the model it is for.
fn parse_record(text: &str, now_ms: u64) -> Result<(ModelId, Record), Failure> {
    let json: Json =
        serde_json::from_str(text).map_err(|e| invalid(format!("the input is not JSON: {e}")))?;
    let object = json
        .as_object()
        .ok_or_else(|| invalid("the input is not a JSON object"))?;
    for key in object.keys() {
        if !["model", "fact", "value", "conditions", "measured_at_ms"].contains(&key.as_str()) {
            return Err(invalid(format!("the input has an unknown field {key:?}")));
        }
    }
    let text_of = |key: &str| {
        object
            .get(key)
            .and_then(Json::as_str)
            .ok_or_else(|| invalid(format!("{key} is missing or is not text")))
    };
    let model = ModelId::parse(text_of("model")?).map_err(|e| Failure::from_core(&e))?;
    let fact = FactName::parse(text_of("fact")?).map_err(|e| Failure::from_core(&e))?;
    let raw = object
        .get("value")
        .ok_or_else(|| invalid("value is missing"))?;
    let value = match (fact.spec().kind, raw) {
        (ValueKind::Integer, Json::Number(n)) => Value::Integer(
            n.as_u64()
                .ok_or_else(|| invalid("value is not a whole number"))?,
        ),
        (ValueKind::Float, Json::Number(n)) => {
            Value::Float(n.as_f64().ok_or_else(|| invalid("value is not a number"))?)
        }
        (ValueKind::Text, Json::String(t)) => Value::Text(t.clone()),
        (ValueKind::Flag, Json::Bool(b)) => Value::Flag(*b),
        _ => {
            return Err(invalid(format!(
                "the value of {} has the wrong kind",
                fact.key()
            )))
        }
    };
    let mut conditions = Conditions::none();
    for (key, v) in object
        .get("conditions")
        .and_then(Json::as_object)
        .ok_or_else(|| invalid("conditions is missing or is not an object"))?
    {
        let condition = Condition::parse(key).map_err(|e| Failure::from_core(&e))?;
        let v = v
            .as_str()
            .ok_or_else(|| invalid(format!("the condition {key} is not text")))?;
        conditions = conditions
            .with(condition, v)
            .map_err(|e| Failure::from_core(&e))?;
    }
    let measured_at_ms = match object.get("measured_at_ms") {
        None => now_ms,
        Some(t) => t
            .as_u64()
            .ok_or_else(|| invalid("measured_at_ms is not a whole number"))?,
    };
    Ok((
        model,
        Record {
            fact,
            value,
            conditions,
            measured_at_ms,
        },
    ))
}

fn record(cli: &Cli, args: &RecordArgs) -> Result<(), Failure> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    let (id, record) = parse_record(&read_input(&args.input)?, now)?;
    book(cli)?
        .record(&id, &record)
        .map_err(|e| Failure::from_core(&e))?;
    if cli.json {
        out(&json!({"model": id.as_str(), "record": {
            "fact": record.fact.key(), "value": value_json(&record.value),
            "conditions": conditions_json(&record.conditions), "measured_at_ms": record.measured_at_ms}})
        .to_string())
    } else {
        out(&format!("recorded {} for {id}", record.fact.key()))
    }
}

fn import(cli: &Cli, args: &ImportArgs) -> Result<(), Failure> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    let expected = args
        .expect
        .as_ref()
        .map(|path| {
            let file = std::fs::File::open(path)
                .map_err(|e| unreadable(format!("cannot read {}: {e}", path.display())))?;
            serde_json::from_reader::<_, Json>(file.take(MAX_INPUT_BYTES * 8))
                .map_err(|e| invalid(format!("invalid preview: {e}")))
        })
        .transpose()?;
    let issued = expected
        .as_ref()
        .and_then(|v| v["issued_at_ms"].as_u64())
        .unwrap_or(now);
    let profile = poet_fit_profile::parse(read_input(&args.input)?.as_bytes(), issued)
        .map_err(|e| Failure::from_core(&e))?;
    let book = book(cli)?;
    let done = if args.dry_run || expected.is_some() {
        let preview = book
            .preview_import(&profile)
            .map_err(|e| Failure::from_core(&e))?;
        let review = json!({
            "model": preview.model().as_str(), "source": preview.source(), "issued_at_ms": profile.issued_at_ms,
            "before": preview.before().iter().map(fact_json).collect::<Vec<_>>(),
            "after": preview.after().iter().map(fact_json).collect::<Vec<_>>(),
            "added": preview.added().map(fact_json).collect::<Vec<_>>(),
            "removed": preview.removed().map(fact_json).collect::<Vec<_>>(),
            "changed": preview.changed().map(|(_, new)| fact_json(new)).collect::<Vec<_>>(),
        });
        if args.dry_run {
            if cli.json {
                return out(&review.to_string());
            }
            out(&format!("{} for {}", preview.source(), preview.model()))?;
            for f in preview.added() {
                out(&format!("+ {}", fact_line(f)))?;
            }
            for f in preview.removed() {
                out(&format!("- {}", fact_line(f)))?;
            }
            for (old, new) in preview.changed() {
                out(&format!("{} -> {}", fact_json(old), fact_json(new)))?;
            }
            return Ok(());
        }
        if expected.as_ref() != Some(&review) {
            return Err(invalid(
                "input or recommendations changed. Run --dry-run again",
            ));
        }
        book.apply_import(&preview)
    } else {
        book.import(&profile)
    }
    .map_err(|e| Failure::from_core(&e))?;
    if cli.json {
        out(
            &json!({"model": profile.model.as_str(), "source": profile.source,
            "kept": done.kept, "replaced": done.replaced})
            .to_string(),
        )
    } else {
        out(&format!(
            "imported {} facts from {} for {} ({} replaced)",
            done.kept, profile.source, profile.model, done.replaced
        ))
    }
}
