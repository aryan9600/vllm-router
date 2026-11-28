//! Cache-locality-aware request routing for a homogeneous vLLM replica pool.
//!
//! [`RouterConfig`] loads the complete YAML contract. [`RouterServer`] then owns endpoint health,
//! cache-event ingestion, request forwarding, metrics, and ordered shutdown. Domain types exported
//! here let callers inspect endpoint identity and state without accessing transport internals.

#![forbid(unsafe_code)]

mod app;
mod canonicalize;
mod config;
mod endpoint;
mod metrics;
mod proxy;
mod routing;
mod state;
mod telemetry;

pub use app::{RouterServer, RouterServerError};
pub use canonicalize::{supports_qwen_chat, tokenize_completion, tokenize_qwen_chat};
pub use config::{
    CacheNamespaceConfig, ConfigError, HealthConfig, LimitsConfig, RetryConfig, RouterConfig,
    RoutingConfig, RoutingPolicy, StatePlaneConfig, TelemetryConfig,
};
pub use endpoint::{
    Endpoint, EndpointId, EndpointRegistry, EndpointSnapshot, EndpointView, EventState,
    HealthChecker, HealthState,
};
pub use metrics::RouterMetrics;
