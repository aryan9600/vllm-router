//! Response-body adapter for the proxy commitment boundary.
//!
//! [`CommittedBody`] owns the first upstream frame that the proxy read before selecting a response.
//! It yields that frame once, then delegates all body operations to the remaining upstream body.

use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};

/// An HTTP body composed from one committed frame and the remaining upstream body.
pub(crate) struct CommittedBody<B> {
    /// First upstream frame, present until the first poll.
    first: Option<Frame<Bytes>>,
    /// Upstream body that follows the committed frame.
    remaining: B,
}

impl<B> CommittedBody<B> {
    /// Creates a body that yields `first` before polling `remaining`.
    pub(crate) const fn new(first: Frame<Bytes>, remaining: B) -> Self {
        Self {
            first: Some(first),
            remaining,
        }
    }
}

impl<B> Body for CommittedBody<B>
where
    B: Body<Data = Bytes> + Unpin,
{
    type Data = Bytes;
    type Error = B::Error;

    /// Yields the saved first frame once, then polls the upstream body.
    fn poll_frame(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        if let Some(first) = this.first.take() {
            return Poll::Ready(Some(Ok(first)));
        }
        Pin::new(&mut this.remaining).poll_frame(context)
    }

    /// Reports completion only after the saved frame and upstream body are exhausted.
    fn is_end_stream(&self) -> bool {
        self.first.is_none() && self.remaining.is_end_stream()
    }

    /// Combines the saved data-frame length with the upstream size bounds.
    fn size_hint(&self) -> SizeHint {
        let first_length = self
            .first
            .as_ref()
            .and_then(Frame::data_ref)
            .map_or(0, |data| u64::try_from(data.len()).unwrap_or(u64::MAX));
        let remaining = self.remaining.size_hint();
        let mut combined = SizeHint::new();
        combined.set_lower(first_length.saturating_add(remaining.lower()));
        if let Some(upper) = remaining.upper() {
            combined.set_upper(first_length.saturating_add(upper));
        }
        combined
    }
}

#[cfg(test)]
mod tests {
    use http_body_util::Full;

    use super::*;

    #[test]
    fn size_hint_includes_the_committed_frame() {
        let body = CommittedBody::new(
            Frame::data(Bytes::from_static(b"first")),
            Full::new(Bytes::new()),
        );
        assert_eq!(body.size_hint().exact(), Some(5));
    }
}
