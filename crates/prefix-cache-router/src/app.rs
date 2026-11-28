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
/// It owns the proxy listener, health checker, and cache-event state plane.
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
}

impl RouterServer {
    /// Starts endpoint health, cache-event ingestion, and the proxy listener.
    ///
    /// # Errors
    ///
    /// Returns [`RouterServerError`] if the listener cannot bind.
    pub async fn start(config: RouterConfig) -> Result<Self, RouterServerError> {
        let listener = TcpListener::bind(config.listen).await?;
        let address = listener.local_addr()?;
        let canonicalizer = CompletionCanonicalizer::load(&config.cache_namespace)
            .map_err(|error| RouterServerError::Tokenizer(error.to_string()))?;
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
        let proxy = ProxyState::new(registry, residency, canonicalizer, config.retry, metrics);
        let app = Router::new()
            .route("/health", get(router_health))
            .route("/metrics", get(router_metrics))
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
        })
    }

    /// Returns the bound router address.
    #[must_use]
    pub const fn address(&self) -> SocketAddr {
        self.address
    }

    /// Stops cache-event ingestion, health checks, and the HTTP listener.
    ///
    /// # Errors
    ///
    /// Returns [`RouterServerError`] if the HTTP task failed.
    pub async fn shutdown(self) -> Result<(), RouterServerError> {
        self.cancellation.cancel();
        self.telemetry.shutdown().await;
        self.state_plane.shutdown().await;
        self.health.shutdown().await;
        self.http_task.await??;
        Ok(())
    }
}

/// Reports that the router HTTP process is ready.
async fn router_health() -> StatusCode {
    StatusCode::OK
}

/// Returns the current router counters in Prometheus text format.
async fn router_metrics(State(state): State<Arc<ProxyState>>) -> Response<Body> {
    Response::builder()
        .header(header::CONTENT_TYPE, "text/plain; version=0.0.4")
        .body(Body::from(state.metrics().render()))
        .expect("valid router metrics response")
}
