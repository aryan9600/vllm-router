//! Command-line tools for captured KV-cache event publications.
//!
//! `capture` records live ZMQ frames, `inspect` validates and summarizes a YAML corpus, and
//! `replay` exposes corpus payloads through the same publication and replay sockets as a replica.

use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand};
use pcr_kv_events::{
    EventCorpus, EventServer, EventServerConfig, EventSubscriber, decode_event_batch,
};

/// Command-line selection for one corpus operation.
#[derive(Debug, Parser)]
#[command(about = "Capture, inspect, and replay vLLM KV-cache events")]
struct Arguments {
    /// The event-corpus operation to run.
    #[command(subcommand)]
    command: Command,
}

/// Operations supported by the event-corpus tool.
#[derive(Debug, Subcommand)]
enum Command {
    /// Captures a fixed number of live publications into YAML.
    Capture {
        /// The vLLM PUB endpoint.
        #[arg(long)]
        endpoint: String,
        /// The UTF-8 topic prefix.
        #[arg(long, default_value = "")]
        topic: String,
        /// The publication count to capture.
        #[arg(long)]
        count: usize,
        /// The output YAML file.
        #[arg(long)]
        output: PathBuf,
    },
    /// Decodes and summarizes a YAML corpus.
    Inspect {
        /// The input YAML file.
        #[arg(long)]
        input: PathBuf,
    },
    /// Publishes and serves replay for a YAML corpus.
    Replay {
        /// The input YAML file.
        #[arg(long)]
        input: PathBuf,
        /// The PUB bind endpoint.
        #[arg(long, default_value = "tcp://127.0.0.1:5557")]
        publish_endpoint: String,
        /// The replay ROUTER bind endpoint.
        #[arg(long, default_value = "tcp://127.0.0.1:5558")]
        replay_endpoint: String,
    },
}

/// Parses the command line and runs the selected corpus operation.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Arguments::parse().command {
        Command::Capture {
            endpoint,
            topic,
            count,
            output,
        } => capture(&endpoint, &topic, count, output).await?,
        Command::Inspect { input } => inspect(input)?,
        Command::Replay {
            input,
            publish_endpoint,
            replay_endpoint,
        } => replay(input, publish_endpoint, replay_endpoint).await?,
    }
    Ok(())
}

/// Receives the requested number of live publications and writes one YAML corpus.
async fn capture(
    endpoint: &str,
    topic: &str,
    count: usize,
    output: PathBuf,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut subscriber = EventSubscriber::connect(endpoint, topic).await?;
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        frames.push(subscriber.receive().await?);
    }
    EventCorpus::from_frames(&frames).write(output)?;
    Ok(())
}

/// Decodes every corpus frame and prints one summary line for each batch.
fn inspect(input: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let corpus = EventCorpus::read(input)?;
    for frame in &corpus.frames {
        let publication = frame.decode()?;
        let batch = decode_event_batch(&publication.payload)?;
        println!(
            "sequence={} timestamp={} events={}",
            publication.sequence,
            batch.timestamp,
            batch.events.len()
        );
    }
    Ok(())
}

/// Publishes corpus payloads and keeps their replay service active until interruption.
async fn replay(
    input: PathBuf,
    publish_endpoint: String,
    replay_endpoint: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let corpus = EventCorpus::read(input)?;
    let topic = corpus
        .frames
        .first()
        .map(pcr_kv_events::EventCorpusFrame::decode)
        .transpose()?
        .map_or_else(String::new, |frame| {
            String::from_utf8_lossy(&frame.topic).into_owned()
        });
    let server = EventServer::start(EventServerConfig {
        publish_endpoint,
        replay_endpoint,
        topic,
        buffer_steps: corpus.frames.len(),
        high_water_mark: corpus.frames.len().max(1),
    })
    .await?;
    tokio::time::sleep(Duration::from_millis(250)).await;
    for frame in &corpus.frames {
        server
            .handle()
            .publish_payload(frame.decode()?.payload.into_vec())
            .await?;
    }
    tokio::signal::ctrl_c().await?;
    server.shutdown().await?;
    Ok(())
}
