//! Periodic HTTP health checks for configured upstream endpoints.
//!
//! [`HealthChecker::start`] owns one task that probes each endpoint with the configured interval,
//! timeout, and failure threshold. Results update [`EndpointRegistry`] snapshots used by routing.

use std::sync::Arc;

use bytes::Bytes;
use http::Request;
use http_body_util::Empty;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use tokio::task::JoinHandle;
use tokio::time::{MissedTickBehavior, interval, timeout};
use tokio_util::sync::CancellationToken;

use super::EndpointRegistry;

/// The owned endpoint health-check task.
pub struct HealthChecker {
    /// Shutdown signal for the health loop.
    cancellation: CancellationToken,
    /// Owned health-loop task.
    task: JoinHandle<()>,
}

impl HealthChecker {
    /// Starts periodic checks for every configured endpoint.
    #[must_use]
    pub fn start(registry: Arc<EndpointRegistry>) -> Self {
        let cancellation = CancellationToken::new();
        let task = tokio::spawn(run_checks(registry, cancellation.child_token()));
        Self { cancellation, task }
    }

    /// Stops the health task.
    pub async fn shutdown(self) {
        self.cancellation.cancel();
        let _ = self.task.await;
    }
}

/// Probes endpoints in stable order and records each HTTP result in the registry.
async fn run_checks(registry: Arc<EndpointRegistry>, cancellation: CancellationToken) {
    let client: Client<HttpConnector, Empty<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let config = registry.health_config();
    let mut ticker = interval(config.interval);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            () = cancellation.cancelled() => return,
            _ = ticker.tick() => {
                for (index, endpoint) in registry.endpoints().iter().enumerate() {
                    let succeeded = match endpoint.health_uri() {
                        Ok(uri) => {
                            let request = Request::get(uri).body(Empty::new());
                            match request {
                                Ok(request) => timeout(config.timeout, client.request(request))
                                    .await
                                    .ok()
                                    .and_then(Result::ok)
                                    .is_some_and(|response| response.status().is_success()),
                                Err(_) => false,
                            }
                        }
                        Err(_) => false,
                    };
                    registry.record_health(index, succeeded).await;
                }
            }
        }
    }
}
