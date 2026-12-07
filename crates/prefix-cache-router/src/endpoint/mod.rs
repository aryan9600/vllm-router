//! Endpoint configuration, mutable status, and request-path snapshots.
//!
//! [`Endpoint`] holds stable connection data. [`EndpointRegistry`] accepts asynchronous HTTP and
//! event-state updates, then publishes an immutable [`EndpointSnapshot`] through `ArcSwap`. Request
//! routing reads that snapshot without acquiring endpoint status locks.

mod health;

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

use arc_swap::ArcSwap;
use http::Uri;
use http::uri::{Authority, Scheme};
use tokio::sync::Mutex;

pub use health::HealthChecker;

use crate::config::HealthConfig;

/// A stable configured endpoint identity.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct EndpointId(
    /// The configured stable identifier.
    Arc<str>,
);

impl EndpointId {
    /// Returns the configured text identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for EndpointId {
    /// Stores an owned identifier in shared immutable storage.
    fn from(value: String) -> Self {
        Self(value.into())
    }
}

/// One configured upstream endpoint.
#[derive(Clone, Debug)]
pub struct Endpoint {
    /// Stable identity used in state and metrics.
    id: EndpointId,
    /// Validated upstream base URI.
    base_url: Uri,
    /// Cached URI scheme used to build request URIs.
    scheme: Scheme,
    /// Cached authority used for request URIs and the Host header.
    authority: Authority,
    /// Relative path used by HTTP health checks.
    health_path: Arc<str>,
    /// ZMQ publication endpoint.
    event_address: Arc<str>,
    /// ZMQ replay endpoint.
    replay_address: Arc<str>,
    /// Exact publication topic accepted by the state plane.
    event_topic: Arc<str>,
}

impl Endpoint {
    /// Creates an endpoint from values that passed configuration validation.
    pub(crate) fn new(
        id: String,
        base_url: Uri,
        health_path: String,
        event_address: String,
        replay_address: String,
        event_topic: String,
    ) -> Self {
        let scheme = base_url
            .scheme()
            .expect("validated endpoint has a scheme")
            .clone();
        let authority = base_url
            .authority()
            .expect("validated endpoint has an authority")
            .clone();
        Self {
            id: id.into(),
            base_url,
            scheme,
            authority,
            health_path: health_path.into(),
            event_address: event_address.into(),
            replay_address: replay_address.into(),
            event_topic: event_topic.into(),
        }
    }

    /// Returns the stable endpoint ID.
    #[must_use]
    pub const fn id(&self) -> &EndpointId {
        &self.id
    }

    /// Returns the event address.
    #[must_use]
    pub fn event_address(&self) -> &str {
        &self.event_address
    }

    /// Returns the replay address.
    #[must_use]
    pub fn replay_address(&self) -> &str {
        &self.replay_address
    }

    /// Returns the exact event subscription topic.
    #[must_use]
    pub fn event_topic(&self) -> &str {
        &self.event_topic
    }

    /// Builds an upstream URI from a request path and query.
    ///
    /// # Errors
    ///
    /// Returns [`http::Error`] if the combined URI is invalid.
    pub fn request_uri(&self, path_and_query: &str) -> Result<Uri, http::Error> {
        let base_path = self.base_url.path().trim_end_matches('/');
        let request_path = if path_and_query.starts_with('/') {
            Cow::Borrowed(path_and_query)
        } else {
            Cow::Owned(format!("/{path_and_query}"))
        };
        let combined = format!("{base_path}{request_path}");
        Uri::builder()
            .scheme(self.scheme.clone())
            .authority(self.authority.clone())
            .path_and_query(combined)
            .build()
    }

    /// Builds the complete URI used by the health checker.
    pub(crate) fn health_uri(&self) -> Result<Uri, http::Error> {
        self.request_uri(&self.health_path)
    }

    /// Returns the upstream authority for the forwarded Host header.
    pub(crate) fn authority(&self) -> &str {
        self.authority.as_str()
    }
}

/// Current endpoint health.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HealthState {
    /// No health result is available.
    Unknown,
    /// The endpoint most recently met the health threshold.
    Healthy,
    /// The endpoint exceeded its failure threshold.
    Unhealthy,
}

/// Current validity of one endpoint's cache-event state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventState {
    /// No synchronized event stream is available.
    Disconnected,
    /// The worker is restoring a contiguous event sequence.
    Recovering,
    /// Live events can update cache residency.
    Synchronized,
}

/// Mutable health and connection-generation state for one endpoint.
#[derive(Debug)]
struct EndpointRuntime {
    /// Generation assigned to the active event connection.
    event_epoch: u64,
    /// Whether cache-event state can be trusted.
    event_state: EventState,
    /// Latest thresholded HTTP health state.
    health: HealthState,
    /// HTTP failures since the most recent success.
    consecutive_failures: u32,
    /// Completion time of the most recent HTTP health check.
    last_check: Option<Instant>,
}

/// One endpoint and its connection epoch in a request snapshot.
#[derive(Clone, Debug)]
pub struct EndpointView {
    /// Stable endpoint configuration.
    endpoint: Arc<Endpoint>,
    /// Event generation captured with the snapshot.
    event_epoch: u64,
    /// Event-state validity captured with the snapshot.
    event_state: EventState,
}

impl EndpointView {
    /// Creates one immutable endpoint view.
    #[must_use]
    pub const fn new(endpoint: Arc<Endpoint>, event_epoch: u64, event_state: EventState) -> Self {
        Self {
            endpoint,
            event_epoch,
            event_state,
        }
    }

    /// Returns the configured endpoint.
    #[must_use]
    pub const fn endpoint(&self) -> &Arc<Endpoint> {
        &self.endpoint
    }

    /// Returns the connection epoch.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.event_epoch
    }

    /// Returns the cache-event state captured by this snapshot.
    #[must_use]
    pub const fn event_state(&self) -> EventState {
        self.event_state
    }
}

/// An immutable request-path view of healthy endpoints.
#[derive(Clone, Debug, Default)]
pub struct EndpointSnapshot {
    /// HTTP-healthy endpoints in configuration order.
    healthy: Arc<[EndpointView]>,
}

impl EndpointSnapshot {
    /// Creates a snapshot from already filtered endpoints.
    #[must_use]
    pub fn new(healthy: Vec<EndpointView>) -> Self {
        Self {
            healthy: healthy.into(),
        }
    }

    /// Returns healthy endpoints.
    #[must_use]
    pub fn healthy(&self) -> &[EndpointView] {
        &self.healthy
    }
}

/// Mutable endpoint health state that publishes lock-free request snapshots.
///
/// Health checks update per-endpoint runtime state. The proxy reads immutable snapshots and does
/// not take the health-state locks on its request path.
pub struct EndpointRegistry {
    /// Stable endpoint configurations in their slot order.
    endpoints: Arc<[Arc<Endpoint>]>,
    /// Independently locked mutable status for each endpoint slot.
    runtime: Vec<Mutex<EndpointRuntime>>,
    /// Lock-free immutable view consumed by request routing.
    snapshot: ArcSwap<EndpointSnapshot>,
    /// Serializes snapshot construction so an older builder cannot overwrite a newer view.
    publication: Mutex<()>,
    /// Thresholds and timing used by the health checker.
    health_config: HealthConfig,
}

impl EndpointRegistry {
    /// Creates a registry with every endpoint in the unknown state.
    #[must_use]
    pub fn new(endpoints: Vec<Endpoint>, health_config: HealthConfig) -> Arc<Self> {
        let endpoints: Arc<[Arc<Endpoint>]> = endpoints.into_iter().map(Arc::new).collect();
        let runtime = endpoints
            .iter()
            .map(|_| {
                Mutex::new(EndpointRuntime {
                    event_epoch: 0,
                    event_state: EventState::Disconnected,
                    health: HealthState::Unknown,
                    consecutive_failures: 0,
                    last_check: None,
                })
            })
            .collect();
        Arc::new(Self {
            endpoints,
            runtime,
            snapshot: ArcSwap::from_pointee(EndpointSnapshot::default()),
            publication: Mutex::new(()),
            health_config,
        })
    }

    /// Returns per-endpoint diagnostics without exposing token data.
    pub(crate) async fn status(&self) -> Vec<serde_json::Value> {
        let mut output = Vec::new();
        for (endpoint, runtime) in self.endpoints.iter().zip(&self.runtime) {
            let runtime = runtime.lock().await;
            output.push(serde_json::json!({"id": endpoint.id().as_str(),
                "healthy": runtime.health == HealthState::Healthy,
                "base_url": endpoint.request_uri("/").expect("validated URL").to_string(),
                "event_state": format!("{:?}", runtime.event_state), "epoch": runtime.event_epoch}));
        }
        output
    }

    /// Loads the current immutable snapshot.
    #[must_use]
    pub fn snapshot(&self) -> Arc<EndpointSnapshot> {
        self.snapshot.load_full()
    }

    /// Returns endpoint configurations in stable slot order.
    pub(crate) fn endpoints(&self) -> &[Arc<Endpoint>] {
        &self.endpoints
    }

    /// Returns the validated health-check settings.
    pub(crate) fn health_config(&self) -> HealthConfig {
        self.health_config
    }

    /// Applies one HTTP health result and publishes a new routing snapshot.
    pub(crate) async fn record_health(&self, index: usize, succeeded: bool) {
        let mut runtime = self.runtime[index].lock().await;
        runtime.last_check = Some(Instant::now());
        if succeeded {
            runtime.health = HealthState::Healthy;
            runtime.consecutive_failures = 0;
        } else {
            runtime.consecutive_failures = runtime.consecutive_failures.saturating_add(1);
            if runtime.consecutive_failures >= self.health_config.failure_threshold {
                if runtime.health != HealthState::Unhealthy {
                    runtime.event_epoch = runtime.event_epoch.wrapping_add(1);
                    runtime.event_state = EventState::Disconnected;
                }
                runtime.health = HealthState::Unhealthy;
            }
        }
        drop(runtime);
        self.publish_snapshot().await;
    }

    /// Starts event recovery with a new generation and returns that generation.
    pub(crate) async fn begin_event_epoch(&self, index: usize) -> u64 {
        let mut runtime = self.runtime[index].lock().await;
        runtime.event_epoch = runtime.event_epoch.wrapping_add(1);
        runtime.event_state = EventState::Recovering;
        let epoch = runtime.event_epoch;
        drop(runtime);
        self.publish_snapshot().await;
        epoch
    }

    /// Lets an idle subscriber detect a health transition even when no cache events arrive.
    pub(crate) async fn event_session_current(&self, index: usize, epoch: u64) -> bool {
        let runtime = self.runtime[index].lock().await;
        runtime.event_epoch == epoch && runtime.health != HealthState::Unhealthy
    }

    /// Updates event validity when the supplied generation is still current.
    pub(crate) async fn record_event_state(&self, index: usize, epoch: u64, state: EventState) {
        let mut runtime = self.runtime[index].lock().await;
        if runtime.event_epoch != epoch {
            return;
        }
        runtime.event_state = state;
        drop(runtime);
        self.publish_snapshot().await;
    }

    /// Rebuilds the request view from all current HTTP-healthy endpoint states.
    async fn publish_snapshot(&self) {
        // Serialize both collection and publication. Otherwise a slower caller could finish last
        // and replace a newer view with endpoint states it read before the health transition.
        let _publication = self.publication.lock().await;
        let mut healthy = Vec::new();
        for (endpoint, runtime) in self.endpoints.iter().zip(&self.runtime) {
            let runtime = runtime.lock().await;
            if runtime.health == HealthState::Healthy {
                healthy.push(EndpointView::new(
                    Arc::clone(endpoint),
                    runtime.event_epoch,
                    runtime.event_state,
                ));
            }
        }
        self.snapshot
            .store(Arc::new(EndpointSnapshot::new(healthy)));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[tokio::test]
    async fn keeps_http_health_separate_from_event_epochs() {
        let endpoint = Endpoint::new(
            "test".to_owned(),
            "http://127.0.0.1:8000"
                .parse()
                .expect("endpoint URI must be valid"),
            "/health".to_owned(),
            "inproc://events".to_owned(),
            "inproc://replay".to_owned(),
            "test".to_owned(),
        );
        let registry = EndpointRegistry::new(
            vec![endpoint],
            HealthConfig {
                interval: Duration::from_secs(1),
                timeout: Duration::from_secs(1),
                failure_threshold: 1,
            },
        );

        registry.record_health(0, true).await;
        let snapshot = registry.snapshot();
        let view = &snapshot.healthy()[0];
        assert_eq!(view.epoch(), 0);
        assert_eq!(view.event_state(), EventState::Disconnected);

        let epoch = registry.begin_event_epoch(0).await;
        assert_eq!(epoch, 1);
        registry
            .record_event_state(0, epoch, EventState::Synchronized)
            .await;
        let snapshot = registry.snapshot();
        let view = &snapshot.healthy()[0];
        assert_eq!(view.epoch(), 1);
        assert_eq!(view.event_state(), EventState::Synchronized);

        registry.record_health(0, false).await;
        assert!(registry.snapshot().healthy().is_empty());
        assert!(!registry.event_session_current(0, epoch).await);
        registry
            .record_event_state(0, epoch, EventState::Synchronized)
            .await;
        registry.record_health(0, true).await;
        let recovered = registry.snapshot();
        assert_ne!(recovered.healthy()[0].epoch(), epoch);
        assert_eq!(
            recovered.healthy()[0].event_state(),
            EventState::Disconnected
        );
    }
}
