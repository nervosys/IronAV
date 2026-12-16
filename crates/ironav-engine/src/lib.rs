//! The IronAV engine: job specs, planning, threaded execution, and the agent tool registry.
//!
//! Every surface (CLI subcommands, MCP server, `ironav tools` schema dump) is generated
//! from [`tools::tools`], so they cannot drift apart.

pub mod analyze;
pub mod audit;
pub mod chunk;
mod codecmem;
// Rodeo's device probe, kept as it was (see its module documentation): parts the telemetry does
// not call stay, so that it can be compared with Rodeo's.
#[allow(dead_code, clippy::trim_split_whitespace)]
mod hwprobe;
pub mod desktop;
pub mod job;
mod limits;
pub mod live;
pub mod plan;
pub mod policy;
pub mod publish;
pub mod record;
pub mod run;
mod sessions;
pub mod sidecar;
pub mod tap;
pub mod telemetry;
pub mod tools;
pub mod transcode;
pub mod untrusted;

pub use job::{FilterCall, Job, Latency, OpusJob, OpusMode, OpusSignal, ProResProfile, StreamOpts};
pub use plan::{plan, Plan};
pub use run::{run, Progress, Report};
pub use analyze::{analyze, AnalyzeJob};
pub use tools::{call_tool, call_tool_with, compact_inline_media, ontology, tool_args_from_pairs, tool_args_from_text, tools, Ctx, Tool};
