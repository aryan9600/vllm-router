//! Lifecycle management for a local mock replica cluster.
//!
//! [`MockCluster::start`] accepts complete replica configurations. [`MockCluster::start_local`]
//! builds the common local arrangement with consecutive HTTP, event, and replay ports.

use thiserror::Error;

use crate::replica::{MockReplica, MockReplicaConfig, MockReplicaError, MockReplicaHandle};

/// A mock cluster configuration or replica error.
#[derive(Debug, Error)]
pub enum MockClusterError {
    /// A port range overflowed.
    #[error("mock cluster port range overflow")]
    PortOverflow,
    /// One replica failed.
    #[error(transparent)]
    Replica(
        /// The replica startup or shutdown failure.
        #[from]
        MockReplicaError,
    ),
}

/// Several independent mock replicas in one process.
pub struct MockCluster {
    /// Independently running replicas owned by the cluster.
    replicas: Vec<MockReplica>,
}

impl MockCluster {
    /// Starts one replica for every configuration.
    ///
    /// # Errors
    ///
    /// Returns [`MockClusterError`] if any replica cannot start.
    pub async fn start(configs: Vec<MockReplicaConfig>) -> Result<Self, MockClusterError> {
        let mut replicas = Vec::with_capacity(configs.len());
        for config in configs {
            match MockReplica::start(config).await {
                Ok(replica) => replicas.push(replica),
                Err(error) => {
                    for replica in replicas {
                        let _ = replica.shutdown().await;
                    }
                    return Err(error.into());
                }
            }
        }
        Ok(Self { replicas })
    }

    /// Starts a local cluster with consecutive port ranges.
    ///
    /// # Errors
    ///
    /// Returns [`MockClusterError`] if a port overflows or a replica cannot start.
    pub async fn start_local(
        count: usize,
        first_http_port: u16,
        first_event_port: u16,
        first_replay_port: u16,
    ) -> Result<Self, MockClusterError> {
        let configs = (0..count)
            .map(|offset| {
                let offset = u16::try_from(offset).map_err(|_| MockClusterError::PortOverflow)?;
                let http = first_http_port
                    .checked_add(offset)
                    .ok_or(MockClusterError::PortOverflow)?;
                let event = first_event_port
                    .checked_add(offset)
                    .ok_or(MockClusterError::PortOverflow)?;
                let replay = first_replay_port
                    .checked_add(offset)
                    .ok_or(MockClusterError::PortOverflow)?;
                Ok::<_, MockClusterError>(MockReplicaConfig::local(http, event, replay))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::start(configs).await
    }

    /// Returns controls for every replica.
    #[must_use]
    pub fn handles(&self) -> Vec<MockReplicaHandle> {
        self.replicas.iter().map(MockReplica::handle).collect()
    }

    /// Stops every replica.
    ///
    /// # Errors
    ///
    /// Returns the first replica shutdown error.
    pub async fn shutdown(self) -> Result<(), MockClusterError> {
        for replica in self.replicas {
            replica.shutdown().await?;
        }
        Ok(())
    }
}
