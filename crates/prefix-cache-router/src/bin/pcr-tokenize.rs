//! Batch tokenizer parity helper: completion JSONL on stdin, token IDs JSONL on stdout.
use clap::Parser;
use prefix_cache_router::{supports_qwen_chat, tokenize_completion, tokenize_qwen_chat};
use std::io::{self, BufRead};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Exact tokenizer artifact used by the gateway.
    #[arg(long)]
    tokenizer: PathBuf,
    /// Read chat request bodies using the pinned Qwen template.
    #[arg(long)]
    chat: bool,
}
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Args::parse();
    let compatible = args.chat && supports_qwen_chat(&args.tokenizer);
    let tokenizer = tokenizers::Tokenizer::from_file(args.tokenizer)?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let tokens = match (args.chat, compatible) {
            (false, _) => tokenize_completion(&tokenizer, line.as_bytes()),
            (true, true) => tokenize_qwen_chat(&tokenizer, line.as_bytes()),
            (true, false) => Ok(None),
        }
        .map_err(io::Error::other)?;
        println!("{}", serde_json::json!({"tokens": tokens}));
    }
    Ok(())
}
