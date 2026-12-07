//! Strict YAML loading and conversion into validated runtime configuration.
//!
//! [`RouterConfig::load`] reads a file and [`RouterConfig::parse`] accepts an in-memory document.
//! Both paths reject unknown fields, empty identities, invalid URLs, and unsafe zero limits before
//! any listener or background task starts.

use std::collections::HashSet;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use serde::de;
use thiserror::Error;

use crate::endpoint::Endpoint;

/// Router configuration loading or validation error.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// The YAML file could not be read.
    #[error("configuration I/O failed: {0}")]
    Io(
        /// The file-system failure.
        #[from]
        std::io::Error,
    ),
    /// The YAML document is invalid.
    #[error("configuration YAML failed: {0}")]
    Yaml(
        /// The YAML syntax or schema failure.
        #[from]
        serde_yaml::Error,
    ),
    /// No endpoints were configured.
    #[error("configuration must contain at least one endpoint")]
    NoEndpoints,
    /// An endpoint identifier occurs more than once.
    #[error("duplicate endpoint ID: {0}")]
    DuplicateEndpoint(
        /// The repeated endpoint identifier.
        String,
    ),
    /// An endpoint URL is invalid.
    #[error("endpoint {id} has an invalid base URL: {source}")]
    InvalidEndpointUrl {
        /// The configured endpoint ID.
        id: String,
        /// The URI parser failure.
        source: http::uri::InvalidUri,
    },
    /// Only plain HTTP upstream endpoints are supported.
    #[error("endpoint {0} must use an http URL with an authority")]
    UnsupportedEndpointUrl(
        /// The endpoint with an unsupported URL.
        String,
    ),
    /// A numeric setting is zero.
    #[error("configuration value {0} must be greater than zero")]
    ZeroValue(
        /// The invalid configuration field name.
        &'static str,
    ),
    /// A required text setting is empty.
    #[error("configuration value {0} must not be empty")]
    EmptyValue(
        /// The invalid configuration field name.
        &'static str,
    ),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigDocument {
    listen: SocketAddr,
    health: HealthDocument,
    #[serde(default)]
    telemetry: TelemetryConfig,
    retry: RetryDocument,
    #[serde(default)]
    routing: RoutingConfig,
    #[serde(default)]
    limits: LimitsConfig,
    served_model: String,
    state: StatePlaneDocument,
    cache_namespace: CacheNamespaceDocument,
    endpoints: Vec<EndpointDocument>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HealthDocument {
    #[serde(deserialize_with = "deserialize_duration")]
    interval: Duration,
    #[serde(deserialize_with = "deserialize_duration")]
    timeout: Duration,
    failure_threshold: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RetryDocument {
    max_attempts: usize,
    #[serde(default = "default_retry_statuses")]
    statuses: Vec<u16>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StatePlaneDocument {
    #[serde(deserialize_with = "deserialize_duration")]
    replay_timeout: Duration,
    replay_max_events: usize,
    #[serde(deserialize_with = "deserialize_duration")]
    reconnect_delay: Duration,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheNamespaceDocument {
    model_revision: String,
    tokenizer_revision: String,
    tokenizer_path: PathBuf,
    block_size: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EndpointDocument {
    id: String,
    base_url: String,
    #[serde(default = "default_health_path")]
    health_path: String,
    kv_events: String,
    kv_replay: String,
    kv_topic: String,
}

/// Bounds for independent worker Prometheus scrapes.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TelemetryConfig {
    /// Time between scrapes per worker.
    #[serde(deserialize_with = "deserialize_duration")]
    pub interval: Duration,
    /// Total deadline including response body collection.
    #[serde(deserialize_with = "deserialize_duration")]
    pub timeout: Duration,
    /// Maximum age of a usable observation, measured from scrape start.
    #[serde(deserialize_with = "deserialize_duration")]
    pub stale_after: Duration,
    /// Maximum decoded HTTP body bytes per scrape.
    pub max_body_bytes: usize,
}
impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(1),
            timeout: Duration::from_millis(500),
            stale_after: Duration::from_secs(3),
            max_body_bytes: 4 * 1024 * 1024,
        }
    }
}

/// Cache-aware placement and an operational load-only fallback.
#[derive(Clone, Copy, Debug, Default, Deserialize, serde::Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum RoutingPolicy {
    /// Choose the smallest router-local outstanding request count.
    LeastOutstanding,
    /// Filter by reconciled request counts before preferring the longest confirmed prefix.
    #[default]
    LoadAware,
}

/// Scheduling knobs; a zero load slack intentionally means only minimum-load replicas survive.
#[derive(Clone, Copy, Debug, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoutingConfig {
    /// Active policy.
    pub policy: RoutingPolicy,
    /// Maximum reconciled request count above the least-loaded candidate.
    pub load_slack: usize,
    /// Maximum estimated unfinished prefill tokens admitted by this gateway on each worker.
    pub max_prefill_tokens_per_worker: Option<std::num::NonZeroUsize>,
}
impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            policy: RoutingPolicy::LoadAware,
            load_slack: 2,
            max_prefill_tokens_per_worker: None,
        }
    }
}

/// Bounds apply across retries and remain active through response streaming.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimitsConfig {
    /// Maximum buffered request bytes.
    pub max_body_bytes: usize,
    /// Maximum accepted requests; excess requests receive 503 without an internal queue.
    pub max_in_flight: usize,
    /// TCP connect timeout.
    #[serde(deserialize_with = "deserialize_duration")]
    pub connect_timeout: Duration,
    /// Request upload deadline.
    #[serde(deserialize_with = "deserialize_duration")]
    pub request_body_timeout: Duration,
    /// Per-attempt deadline through the first nonempty upstream data frame.
    #[serde(deserialize_with = "deserialize_duration")]
    pub first_response_timeout: Duration,
    /// Time without an upstream response frame.
    #[serde(deserialize_with = "deserialize_duration")]
    pub stream_idle_timeout: Duration,
    /// Total request lifetime including upload, retries, and streaming.
    #[serde(deserialize_with = "deserialize_duration")]
    pub request_timeout: Duration,
    /// Maximum graceful drain time.
    #[serde(deserialize_with = "deserialize_duration")]
    pub shutdown_timeout: Duration,
}
impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_body_bytes: 4 * 1024 * 1024,
            max_in_flight: 256,
            connect_timeout: Duration::from_secs(3),
            request_body_timeout: Duration::from_secs(10),
            first_response_timeout: Duration::from_mins(2),
            stream_idle_timeout: Duration::from_secs(30),
            request_timeout: Duration::from_mins(5),
            shutdown_timeout: Duration::from_secs(10),
        }
    }
}
fn default_retry_statuses() -> Vec<u16> {
    vec![502, 503, 504]
}

/// Validated health-check settings.
#[derive(Clone, Copy, Debug)]
pub struct HealthConfig {
    /// Time between health cycles.
    pub interval: Duration,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Consecutive failures needed to mark an endpoint unhealthy.
    pub failure_threshold: u32,
}

/// Validated retry settings.
#[derive(Clone, Debug)]
pub struct RetryConfig {
    /// Maximum distinct upstream attempts for one request.
    pub max_attempts: usize,
    /// Retryable upstream status codes, only before commitment.
    pub statuses: Vec<u16>,
}

/// Event recovery and background state settings.
#[derive(Clone, Copy, Debug)]
pub struct StatePlaneConfig {
    /// Maximum time for one replay operation.
    pub replay_timeout: Duration,
    /// Maximum number of events accepted from one replay operation.
    pub replay_max_events: usize,
    /// Delay before an event worker reconnects.
    pub reconnect_delay: Duration,
}

/// Stable model and tokenizer identity for router cache keys.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CacheNamespaceConfig {
    /// Model revision shared by all endpoints.
    pub model_revision: Box<str>,
    /// Tokenizer revision shared by all endpoints.
    pub tokenizer_revision: Box<str>,
    /// Local `tokenizer.json` used for request canonicalization.
    pub tokenizer_path: PathBuf,
    /// Number of tokens in each engine cache block.
    pub block_size: u32,
}

/// Complete validated startup configuration.
#[derive(Clone, Debug)]
pub struct RouterConfig {
    /// Router HTTP listen address.
    pub listen: SocketAddr,
    /// Health-check settings.
    pub health: HealthConfig,
    /// Engine metric collection settings.
    pub telemetry: TelemetryConfig,
    /// Retry settings.
    pub retry: RetryConfig,
    /// Scheduling policy and load guard.
    pub routing: RoutingConfig,
    /// Proxy resource and time bounds.
    pub limits: LimitsConfig,
    /// Exact model name accepted by the homogeneous fleet.
    pub served_model: String,
    /// State-plane settings.
    pub state: StatePlaneConfig,
    /// Cache-key namespace identity.
    pub cache_namespace: CacheNamespaceConfig,
    /// Configured endpoints.
    pub endpoints: Vec<Endpoint>,
}

impl RouterConfig {
    /// Reads and validates one YAML file.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if the file cannot be read, parsed, or validated.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::parse(&fs::read_to_string(path)?)
    }

    /// Parses and validates one YAML document.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if the document is not valid.
    pub fn parse(document: &str) -> Result<Self, ConfigError> {
        let document: ConfigDocument = serde_yaml::from_str(document)?;
        validate(document)
    }
}

/// Validates cross-field constraints and creates endpoint domain objects.
fn validate(document: ConfigDocument) -> Result<RouterConfig, ConfigError> {
    if document.endpoints.is_empty() {
        return Err(ConfigError::NoEndpoints);
    }
    if document.health.failure_threshold == 0 {
        return Err(ConfigError::ZeroValue("health.failure_threshold"));
    }
    if document.health.interval.is_zero() {
        return Err(ConfigError::ZeroValue("health.interval"));
    }
    if document.health.timeout.is_zero() {
        return Err(ConfigError::ZeroValue("health.timeout"));
    }
    if document.retry.max_attempts == 0 {
        return Err(ConfigError::ZeroValue("retry.max_attempts"));
    }
    validate_state_plane(&document.state)?;
    if document.served_model.trim().is_empty() {
        return Err(ConfigError::EmptyValue("served_model"));
    }
    validate_limits(&document)?;
    let cache_namespace = validate_cache_namespace(document.cache_namespace)?;

    let mut identifiers = HashSet::with_capacity(document.endpoints.len());
    let mut endpoints = Vec::with_capacity(document.endpoints.len());
    for endpoint in document.endpoints {
        if endpoint.id.trim().is_empty() {
            return Err(ConfigError::EmptyValue("endpoints[].id"));
        }
        if endpoint.kv_events.trim().is_empty() {
            return Err(ConfigError::EmptyValue("endpoints[].kv_events"));
        }
        if endpoint.kv_replay.trim().is_empty() {
            return Err(ConfigError::EmptyValue("endpoints[].kv_replay"));
        }
        if endpoint.kv_topic.is_empty() {
            return Err(ConfigError::EmptyValue("endpoints[].kv_topic"));
        }
        if !identifiers.insert(endpoint.id.clone()) {
            return Err(ConfigError::DuplicateEndpoint(endpoint.id));
        }
        let base_url: http::Uri =
            endpoint
                .base_url
                .parse()
                .map_err(|source| ConfigError::InvalidEndpointUrl {
                    id: endpoint.id.clone(),
                    source,
                })?;
        if base_url.scheme_str() != Some("http") || base_url.authority().is_none() {
            return Err(ConfigError::UnsupportedEndpointUrl(endpoint.id));
        }
        endpoints.push(Endpoint::new(
            endpoint.id,
            base_url,
            endpoint.health_path,
            endpoint.kv_events,
            endpoint.kv_replay,
            endpoint.kv_topic,
        ));
    }

    Ok(RouterConfig {
        listen: document.listen,
        telemetry: document.telemetry,
        health: HealthConfig {
            interval: document.health.interval,
            timeout: document.health.timeout,
            failure_threshold: document.health.failure_threshold,
        },
        retry: RetryConfig {
            max_attempts: document.retry.max_attempts,
            statuses: document.retry.statuses,
        },
        state: StatePlaneConfig {
            replay_timeout: document.state.replay_timeout,
            replay_max_events: document.state.replay_max_events,
            reconnect_delay: document.state.reconnect_delay,
        },
        cache_namespace,
        routing: document.routing,
        limits: document.limits,
        served_model: document.served_model,
        endpoints,
    })
}

/// Validates and converts the cache-key namespace.
fn validate_cache_namespace(
    config: CacheNamespaceDocument,
) -> Result<CacheNamespaceConfig, ConfigError> {
    if config.model_revision.trim().is_empty() {
        return Err(ConfigError::EmptyValue("cache_namespace.model_revision"));
    }
    if config.tokenizer_revision.trim().is_empty() {
        return Err(ConfigError::EmptyValue(
            "cache_namespace.tokenizer_revision",
        ));
    }
    if config.tokenizer_path.as_os_str().is_empty() {
        return Err(ConfigError::EmptyValue("cache_namespace.tokenizer_path"));
    }
    if config.block_size == 0 {
        return Err(ConfigError::ZeroValue("cache_namespace.block_size"));
    }
    Ok(CacheNamespaceConfig {
        model_revision: config.model_revision.into_boxed_str(),
        tokenizer_revision: config.tokenizer_revision.into_boxed_str(),
        tokenizer_path: config.tokenizer_path,
        block_size: config.block_size,
    })
}

/// Rejects zero time and replay limits that could disable state recovery.
fn validate_state_plane(config: &StatePlaneDocument) -> Result<(), ConfigError> {
    let durations = [
        ("state.replay_timeout", config.replay_timeout),
        ("state.reconnect_delay", config.reconnect_delay),
    ];
    for (name, value) in durations {
        if value.is_zero() {
            return Err(ConfigError::ZeroValue(name));
        }
    }
    if config.replay_max_events == 0 {
        return Err(ConfigError::ZeroValue("state.replay_max_events"));
    }
    Ok(())
}

/// Deserializes a duration string with an `ms`, `s`, or `m` suffix.
fn deserialize_duration<'de, D>(deserializer: D) -> Result<Duration, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    parse_duration(&value).ok_or_else(|| de::Error::custom("duration must use ms, s, or m"))
}

/// Parses supported duration units and returns `None` for any other form.
fn parse_duration(value: &str) -> Option<Duration> {
    if let Some(number) = value.strip_suffix("ms") {
        return number.parse().ok().map(Duration::from_millis);
    }
    if let Some(number) = value.strip_suffix('s') {
        return number.parse().ok().map(Duration::from_secs);
    }
    if let Some(number) = value.strip_suffix('m') {
        return number
            .parse::<u64>()
            .ok()
            .map(|minutes| Duration::from_secs(minutes.saturating_mul(60)));
    }
    None
}

fn default_health_path() -> String {
    "/health".to_owned()
}

fn validate_limits(document: &ConfigDocument) -> Result<(), ConfigError> {
    for (name, duration) in [
        ("telemetry.interval", document.telemetry.interval),
        ("telemetry.timeout", document.telemetry.timeout),
        ("telemetry.stale_after", document.telemetry.stale_after),
        ("limits.connect_timeout", document.limits.connect_timeout),
        (
            "limits.request_body_timeout",
            document.limits.request_body_timeout,
        ),
        (
            "limits.first_response_timeout",
            document.limits.first_response_timeout,
        ),
        (
            "limits.stream_idle_timeout",
            document.limits.stream_idle_timeout,
        ),
        ("limits.request_timeout", document.limits.request_timeout),
        ("limits.shutdown_timeout", document.limits.shutdown_timeout),
    ] {
        if duration.is_zero() {
            return Err(ConfigError::ZeroValue(name));
        }
    }
    for (name, value) in [
        (
            "telemetry.max_body_bytes",
            document.telemetry.max_body_bytes,
        ),
        ("limits.max_body_bytes", document.limits.max_body_bytes),
        ("limits.max_in_flight", document.limits.max_in_flight),
    ] {
        if value == 0 {
            return Err(ConfigError::ZeroValue(name));
        }
    }
    if document
        .retry
        .statuses
        .iter()
        .any(|s| !(500..=599).contains(s))
    {
        return Err(ConfigError::Yaml(serde::de::Error::custom(
            "retry.statuses must be 5xx codes",
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r"
listen: 127.0.0.1:3000
served_model: Qwen/Qwen2.5-0.5B-Instruct
health:
  interval: 1s
  timeout: 500ms
  failure_threshold: 2
retry:
  max_attempts: 2
state:
  replay_timeout: 2s
  replay_max_events: 4096
  reconnect_delay: 250ms
cache_namespace:
  model_revision: Qwen/Qwen2.5-0.5B-Instruct
  tokenizer_revision: main
  tokenizer_path: /models/qwen/tokenizer.json
  block_size: 16
endpoints:
  - id: qwen-0
    base_url: http://127.0.0.1:8001
    health_path: /health
    kv_events: tcp://127.0.0.1:5557
    kv_replay: tcp://127.0.0.1:5558
    kv_topic: qwen
";

    #[test]
    fn parses_the_documented_yaml_shape() {
        let config = RouterConfig::parse(CONFIG).expect("configuration must be valid");
        assert_eq!(config.listen, SocketAddr::from(([127, 0, 0, 1], 3000)));
        assert_eq!(config.health.timeout, Duration::from_millis(500));
        assert_eq!(config.retry.max_attempts, 2);
        assert_eq!(config.state.replay_max_events, 4096);
        assert_eq!(
            config.cache_namespace.model_revision.as_ref(),
            "Qwen/Qwen2.5-0.5B-Instruct"
        );
        assert_eq!(config.cache_namespace.block_size, 16);
        assert_eq!(config.endpoints[0].id().as_str(), "qwen-0");
    }

    #[test]
    fn prefill_budget_is_optional_and_requires_a_positive_limit() {
        let parse = |limit| {
            RouterConfig::parse(&format!(
                "{CONFIG}\nrouting:\n  max_prefill_tokens_per_worker: {limit}\n"
            ))
        };
        assert!(
            RouterConfig::parse(CONFIG)
                .unwrap()
                .routing
                .max_prefill_tokens_per_worker
                .is_none()
        );
        assert_eq!(
            parse(4096)
                .unwrap()
                .routing
                .max_prefill_tokens_per_worker
                .unwrap()
                .get(),
            4096
        );
        assert!(parse(0).is_err());
    }

    #[test]
    fn telemetry_defaults_overrides_and_invalid_bounds() {
        let defaults = RouterConfig::parse(CONFIG).unwrap().telemetry;
        assert_eq!(defaults.stale_after, Duration::from_secs(3));
        let explicit = format!(
            "{CONFIG}\ntelemetry:\n  interval: 2s\n  timeout: 250ms\n  stale_after: 5s\n  max_body_bytes: 1024\n"
        );
        let configured = RouterConfig::parse(&explicit).unwrap().telemetry;
        assert_eq!(configured.interval, Duration::from_secs(2));
        assert_eq!(configured.timeout, Duration::from_millis(250));
        assert_eq!(configured.max_body_bytes, 1024);
        for field in ["interval", "timeout", "stale_after"] {
            assert!(
                RouterConfig::parse(&format!("{CONFIG}\ntelemetry:\n  {field}: 0s\n")).is_err()
            );
        }
        assert!(
            RouterConfig::parse(&format!("{CONFIG}\ntelemetry:\n  max_body_bytes: 0\n")).is_err()
        );
        assert!(RouterConfig::parse(&format!("{CONFIG}\ntelemetry:\n  unknown: 1\n")).is_err());
    }
}
