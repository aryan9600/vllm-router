//! Local mock-cluster executable.
//!
//! The command starts a requested number of replicas on consecutive HTTP, event, and replay ports,
//! then keeps them active until it receives an interrupt signal.

use clap::Parser;
use pcr_mock::MockCluster;

/// Command-line settings for the local mock cluster.
#[derive(Debug, Parser)]
#[command(about = "Run a local cluster of controllable mock vLLM replicas")]
struct Arguments {
    /// Number of replicas.
    #[arg(long, default_value_t = 8)]
    replicas: usize,
    /// First HTTP port.
    #[arg(long, default_value_t = 8100)]
    http_port: u16,
    /// First event PUB port.
    #[arg(long, default_value_t = 6100)]
    event_port: u16,
    /// First replay port.
    #[arg(long, default_value_t = 7100)]
    replay_port: u16,
}

/// Parses cluster settings and owns the cluster lifecycle.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments = Arguments::parse();
    let cluster = MockCluster::start_local(
        arguments.replicas,
        arguments.http_port,
        arguments.event_port,
        arguments.replay_port,
    )
    .await?;
    tokio::signal::ctrl_c().await?;
    cluster.shutdown().await?;
    Ok(())
}
