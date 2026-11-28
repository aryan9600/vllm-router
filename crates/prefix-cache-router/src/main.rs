//! Prefix-cache router executable.
//!
//! The command initializes structured logging, loads one YAML configuration, starts
//! [`RouterServer`], and keeps it active until it receives an interrupt signal.

use std::path::PathBuf;

use clap::Parser;
use prefix_cache_router::{RouterConfig, RouterServer};
use tracing::info;
use tracing_subscriber::EnvFilter;

/// Command-line settings for the router process.
#[derive(Debug, Parser)]
#[command(about = "Route OpenAI-compatible requests across vLLM replicas")]
struct Arguments {
    /// YAML configuration file.
    #[arg(long, default_value = "config/router.yaml")]
    config: PathBuf,
}

/// Loads configuration and owns the complete router process lifecycle.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .try_init()?;
    let arguments = Arguments::parse();
    let config = RouterConfig::load(arguments.config)?;
    let server = RouterServer::start(config).await?;
    info!(address = %server.address(), "prefix-cache-router started");
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        tokio::select! { result = tokio::signal::ctrl_c() => result?, _ = terminate.recv() => {} }
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c().await?;
    info!("shutdown requested");
    server.shutdown().await?;
    Ok(())
}
