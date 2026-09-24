//! Portable storage for captured event publications.
//!
//! [`EventCorpus`] reads and writes reviewable YAML files. Each [`EventCorpusFrame`] preserves the
//! exact three ZMQ frames as Base64 so tests can reproduce engine publications byte for byte.
//!
//! All public APIs in this module are development and test support. They are not used by the
//! production router.

use std::fs;
use std::path::Path;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::PublishedEventFrame;

/// A corpus file read, write, or data error.
#[derive(Debug, Error)]
pub enum CorpusError {
    /// The corpus file could not be read or written.
    #[error("corpus I/O failed: {0}")]
    Io(
        /// The underlying file-system error.
        #[from]
        std::io::Error,
    ),
    /// The YAML document is not valid.
    #[error("corpus YAML failed: {0}")]
    Yaml(
        /// The YAML encoding or decoding error.
        #[from]
        serde_yaml::Error,
    ),
    /// A Base64 frame is not valid.
    #[error("corpus Base64 failed: {0}")]
    Base64(
        /// The invalid Base64 input error.
        #[from]
        base64::DecodeError,
    ),
    /// A sequence frame did not contain eight bytes.
    #[error("corpus sequence frame must contain eight bytes")]
    SequenceSize,
    /// The decoded and documented sequence values differ.
    #[error("corpus sequence mismatch: documented {documented}, decoded {decoded}")]
    SequenceMismatch {
        /// The integer field in the corpus.
        documented: u64,
        /// The value in the raw sequence frame.
        decoded: u64,
    },
    /// The corpus uses an unknown storage schema.
    #[error("unsupported corpus format version: {0}")]
    UnsupportedVersion(
        /// The unsupported format version.
        u32,
    ),
}

/// One raw three-part event publication stored as text.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct EventCorpusFrame {
    /// The decoded monotonic sequence value.
    pub sequence: u64,
    /// The exact topic frame encoded as Base64.
    pub topic_base64: String,
    /// The exact eight-byte sequence frame encoded as Base64.
    pub sequence_base64: String,
    /// The exact `MessagePack` payload frame encoded as Base64.
    pub payload_base64: String,
}

impl From<&PublishedEventFrame> for EventCorpusFrame {
    /// Encodes all three publication frames without changing their bytes.
    fn from(frame: &PublishedEventFrame) -> Self {
        Self {
            sequence: frame.sequence,
            topic_base64: STANDARD.encode(&frame.topic),
            sequence_base64: STANDARD.encode(frame.sequence.to_be_bytes()),
            payload_base64: STANDARD.encode(&frame.payload),
        }
    }
}

impl EventCorpusFrame {
    /// Restores the raw wire frames.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError`] if a frame is not valid Base64.
    pub fn decode(&self) -> Result<PublishedEventFrame, CorpusError> {
        let sequence_bytes: [u8; 8] = decode_base64(&self.sequence_base64)?
            .try_into()
            .map_err(|_| CorpusError::SequenceSize)?;
        let sequence = u64::from_be_bytes(sequence_bytes);
        if sequence != self.sequence {
            return Err(CorpusError::SequenceMismatch {
                documented: self.sequence,
                decoded: sequence,
            });
        }
        Ok(PublishedEventFrame {
            topic: decode_base64(&self.topic_base64)?.into_boxed_slice(),
            sequence,
            payload: decode_base64(&self.payload_base64)?.into_boxed_slice(),
        })
    }
}

/// Decodes Base64 after removing whitespace used for readable YAML wrapping.
fn decode_base64(value: &str) -> Result<Vec<u8>, base64::DecodeError> {
    let compact = value
        .chars()
        .filter(|character| !character.is_ascii_whitespace())
        .collect::<String>();
    STANDARD.decode(compact)
}

/// A reviewable collection of raw vLLM event publications.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct EventCorpus {
    /// The storage schema version.
    pub format_version: u32,
    /// Captured publications in wire order.
    pub frames: Vec<EventCorpusFrame>,
}

impl EventCorpus {
    /// Creates a version-one corpus.
    #[must_use]
    pub fn from_frames(frames: &[PublishedEventFrame]) -> Self {
        Self {
            format_version: 1,
            frames: frames.iter().map(EventCorpusFrame::from).collect(),
        }
    }

    /// Reads a YAML corpus file.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError`] if the file cannot be read or parsed.
    pub fn read(path: impl AsRef<Path>) -> Result<Self, CorpusError> {
        let corpus: Self = serde_yaml::from_str(&fs::read_to_string(path)?)?;
        if corpus.format_version != 1 {
            return Err(CorpusError::UnsupportedVersion(corpus.format_version));
        }
        Ok(corpus)
    }

    /// Writes a YAML corpus file.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError`] if the document cannot be encoded or written.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), CorpusError> {
        let document = serde_yaml::to_string(self)?;
        fs::write(path, document)?;
        Ok(())
    }
}
