//! Top-level HTTP router lifecycle and route assembly.
//!
//! [`RouterServer::start`] creates the endpoint registry, health checker, cache-event state plane,
//! proxy state, and Axum listener. [`RouterServer::shutdown`] stops these owned components in a
//! defined order.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{Response, StatusCode, header};
use axum::routing::{get, post};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::canonicalize::CompletionCanonicalizer;
use crate::config::RouterConfig;
use crate::endpoint::{EndpointRegistry, HealthChecker};
use crate::metrics::RouterMetrics;
use crate::proxy::{ProxyState, forward};
use crate::state::{ConfirmedResidencyIndex, StatePlane};
use crate::telemetry::{TelemetryCollector, TelemetryStore};

/// Router startup or shutdown error.
#[derive(Debug, Error)]
pub enum RouterServerError {
    /// The configured request tokenizer could not be loaded.
    #[error("router tokenizer initialization failed: {0}")]
    Tokenizer(
        /// Tokenizer initialization error text.
        String,
    ),
    /// The listener or HTTP server failed.
    #[error("router HTTP server failed: {0}")]
    Http(
        /// The listener or server I/O failure.
        #[from]
        std::io::Error,
    ),
    /// The server task failed.
    #[error("router HTTP task failed: {0}")]
    Join(
        /// The HTTP task join failure.
        #[from]
        tokio::task::JoinError,
    ),
}

/// A running router server.
///
/// Owns the HTTP server task and the worker health, telemetry, and cache-event tasks.
pub struct RouterServer {
    /// Address selected by the HTTP listener.
    address: SocketAddr,
    /// Graceful-shutdown signal for the HTTP task.
    cancellation: CancellationToken,
    /// Owned Axum server task.
    http_task: JoinHandle<Result<(), std::io::Error>>,
    /// Owned endpoint health task.
    health: HealthChecker,
    telemetry: TelemetryCollector,
    /// Owned per-endpoint event workers.
    state_plane: StatePlane,
    shutdown_timeout: std::time::Duration,
}

impl RouterServer {
    /// Binds the listener, loads the tokenizer, starts the worker collectors, and serves requests.
    ///
    /// # Errors
    ///
    /// Returns [`RouterServerError`] for listener setup, tokenizer loading, or manifest I/O errors.
    pub async fn start(config: RouterConfig) -> Result<Self, RouterServerError> {
        let listener = TcpListener::bind(config.listen).await?;
        let address = listener.local_addr()?;
        let canonicalizer = CompletionCanonicalizer::load(&config.cache_namespace)
            .map_err(|error| RouterServerError::Tokenizer(error.to_string()))?;
        let tokenizer_bytes = std::fs::read(&config.cache_namespace.tokenizer_path)?;
        let manifest = serde_json::json!({
            "gateway_binary_sha256": format!("{:x}", Sha256::digest(std::fs::read(std::env::current_exe()?)?)),
            "limits": {"max_body_bytes": config.limits.max_body_bytes, "max_in_flight": config.limits.max_in_flight,
                "connect_timeout_s": config.limits.connect_timeout.as_secs_f64(), "first_response_timeout_s": config.limits.first_response_timeout.as_secs_f64(),
                "request_body_timeout_s": config.limits.request_body_timeout.as_secs_f64(),
                "shutdown_timeout_s": config.limits.shutdown_timeout.as_secs_f64(),
                "stream_idle_timeout_s": config.limits.stream_idle_timeout.as_secs_f64(), "request_timeout_s": config.limits.request_timeout.as_secs_f64()},
            "telemetry": {"interval_s": config.telemetry.interval.as_secs_f64(),
                "timeout_s": config.telemetry.timeout.as_secs_f64(), "stale_after_s": config.telemetry.stale_after.as_secs_f64(),
                "max_body_bytes": config.telemetry.max_body_bytes},
            "routing_parameters": {"load_slack": config.routing.load_slack},
            "health": {"interval_s": config.health.interval.as_secs_f64(), "timeout_s": config.health.timeout.as_secs_f64(), "failure_threshold": config.health.failure_threshold},
            "state": {"replay_timeout_s": config.state.replay_timeout.as_secs_f64(), "replay_max_events": config.state.replay_max_events, "reconnect_delay_s": config.state.reconnect_delay.as_secs_f64()},
            "event_sources": config.endpoints.iter().map(|e| serde_json::json!({
                "id": e.id().as_str(), "events": e.event_address(), "replay": e.replay_address(), "topic": e.event_topic(),
            })).collect::<Vec<_>>(),
            "retry": {"max_attempts": config.retry.max_attempts, "statuses": config.retry.statuses},
            "qwen_chat_affinity": canonicalizer.chat_enabled,
            "tokenizer_sha256": format!("{:x}", Sha256::digest(&tokenizer_bytes)),
            "model_revision": config.cache_namespace.model_revision,
            "tokenizer_revision": config.cache_namespace.tokenizer_revision,
            "block_size": config.cache_namespace.block_size,
            "version": env!("CARGO_PKG_VERSION"),
        });
        let residency = Arc::new(ConfirmedResidencyIndex::new(&config.cache_namespace));
        let registry = EndpointRegistry::new(config.endpoints, config.health);
        let telemetry_store =
            TelemetryStore::new(registry.endpoints().len(), config.telemetry.stale_after);
        let telemetry = TelemetryCollector::start(
            &registry,
            &telemetry_store,
            config.telemetry,
            &config.served_model,
        );
        let health = HealthChecker::start(Arc::clone(&registry));
        let metrics = Arc::new(RouterMetrics::default());
        let state_plane = StatePlane::start(&registry, config.state, &residency, &metrics);
        let proxy = ProxyState::new(
            Arc::clone(&registry),
            Arc::clone(&residency),
            canonicalizer,
            telemetry_store,
            config.retry,
            config.limits,
            config.routing,
            config.served_model,
            manifest,
            metrics,
        );
        let app = Router::new()
            .route("/health", get(router_health))
            .route("/metrics", get(router_metrics))
            .route("/ready", get(router_ready))
            .route("/status", get(router_status))
            .route("/v1/completions", post(forward))
            .route("/v1/chat/completions", post(forward))
            .with_state(proxy);
        let cancellation = CancellationToken::new();
        let shutdown = cancellation.child_token();
        let http_task = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown.cancelled_owned())
                .await
        });
        Ok(Self {
            address,
            cancellation,
            http_task,
            health,
            telemetry,
            state_plane,
            shutdown_timeout: config.limits.shutdown_timeout,
        })
    }

    /// Returns the bound router address.
    #[must_use]
    pub const fn address(&self) -> SocketAddr {
        self.address
    }

    /// Signals HTTP shutdown and joins the telemetry, cache-event, and health tasks. Then waits
    /// up to the configured shutdown timeout for the HTTP server task before aborting it.
    ///
    /// # Errors
    ///
    /// Returns [`RouterServerError`] if the HTTP task failed.
    pub async fn shutdown(mut self) -> Result<(), RouterServerError> {
        self.cancellation.cancel();
        self.telemetry.shutdown().await;
        self.state_plane.shutdown().await;
        self.health.shutdown().await;
        if let Ok(result) = tokio::time::timeout(self.shutdown_timeout, &mut self.http_task).await {
            result??;
        } else {
            self.http_task.abort();
            let _ = self.http_task.await;
        }
        Ok(())
    }
}

/// Process liveness probe. Answering this route requires only a running HTTP server.
async fn router_health() -> StatusCode {
    StatusCode::OK
}

/// Returns the current router counters in Prometheus text format.
async fn router_metrics(State(state): State<Arc<ProxyState>>) -> Response<Body> {
    Response::builder()
        .header(header::CONTENT_TYPE, "text/plain; version=0.0.4")
        .body(Body::from(state.render_metrics()))
        .expect("valid router metrics response")
}

/// Returns 503 until the configured workers meet the active policy's readiness conditions.
async fn router_ready(State(state): State<Arc<ProxyState>>) -> StatusCode {
    if state.ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}
async fn router_status(State(state): State<Arc<ProxyState>>) -> axum::Json<serde_json::Value> {
    axum::Json(state.status().await)
}
