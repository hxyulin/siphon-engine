//! Per-slot bookkeeping of the `DFlash-2` drafter context.
//!
//! The drafter needs the target's hidden taps for every token of a request. Solo steps commit them
//! right away. Batched steps append one row per slot to that slot's backlog instead, which is
//! committed in one pass once it is full or the drafter context is needed.

pub(super) use siphon::muse_glimmer::MG_DFLASH_BACKLOG_ROWS as DFLASH_BACKLOG_ROWS;

/// Which positions of one slot the drafter context covers, and how many still wait in the backlog.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DflashSlotCtx {
    /// Exclusive end position of the covered context, including the backlog.
    len: usize,
    /// Trailing positions of `len` whose taps still wait in the backlog.
    backlog: usize,
}

impl DflashSlotCtx {
    /// Exclusive end position of the covered context.
    #[inline]
    pub(super) const fn len(self) -> usize {
        self.len
    }

    /// Records a reset, a rewind, or a restored snapshot. A rewind drops only the backlog rows
    /// past `len`.
    pub(super) const fn set_len(&mut self, len: usize) {
        self.backlog = if len > self.len {
            0
        } else {
            self.backlog.saturating_sub(self.len - len)
        };
        self.len = len;
    }

    /// Records taps that reached the KV rings directly. The backlog must be empty.
    pub(super) const fn committed(&mut self, end: usize) {
        debug_assert!(self.backlog == 0, "backlog must be taken before a commit");
        self.len = end;
    }

    /// Whether the backlog must be taken before the row for `pos` can be added.
    pub(super) const fn must_flush_before(self, pos: usize) -> bool {
        self.backlog == DFLASH_BACKLOG_ROWS || (self.backlog > 0 && pos != self.len)
    }

    /// Adds the row for `pos` and returns its index in the backlog.
    pub(super) const fn push(&mut self, pos: usize) -> usize {
        debug_assert!(!self.must_flush_before(pos), "backlog must be taken first");
        let row = self.backlog;
        self.backlog += 1;
        self.len = pos + 1;
        row
    }

    /// Empties the backlog and returns its `(first position, rows)`, or `None` if it is empty.
    pub(super) const fn take_backlog(&mut self) -> Option<(usize, usize)> {
        if self.backlog == 0 {
            return None;
        }
        let rows = self.backlog;
        self.backlog = 0;
        Some((self.len - rows, rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backlog_collects_consecutive_rows_until_full() {
        let mut ctx = DflashSlotCtx::default();
        ctx.committed(100);
        assert_eq!(ctx.take_backlog(), None);
        for i in 0..DFLASH_BACKLOG_ROWS {
            assert!(!ctx.must_flush_before(100 + i));
            assert_eq!(ctx.push(100 + i), i);
        }
        let end = 100 + DFLASH_BACKLOG_ROWS;
        assert!(ctx.must_flush_before(end));
        assert_eq!(ctx.take_backlog(), Some((100, DFLASH_BACKLOG_ROWS)));
        assert_eq!(ctx.push(end), 0);
        assert_eq!(ctx.len(), end + 1);
    }

    #[test]
    fn rewind_keeps_backlog_rows_below_the_new_length() {
        let mut ctx = DflashSlotCtx::default();
        ctx.committed(10);
        for pos in 10..15 {
            ctx.push(pos);
        }
        let mut rewound = ctx;
        rewound.set_len(12);
        assert_eq!(rewound.take_backlog(), Some((10, 2)));

        rewound = ctx;
        rewound.set_len(4);
        assert_eq!((rewound.len(), rewound.take_backlog()), (4, None));

        // A restored snapshot may be longer than the live context; its rings already hold it.
        rewound = ctx;
        rewound.set_len(40);
        assert_eq!((rewound.len(), rewound.take_backlog()), (40, None));
    }

    #[test]
    fn position_gap_starts_a_new_run() {
        let mut ctx = DflashSlotCtx::default();
        ctx.push(0);
        assert!(!ctx.must_flush_before(1));
        assert!(ctx.must_flush_before(5));
        assert_eq!(ctx.take_backlog(), Some((0, 1)));
        assert_eq!(ctx.push(5), 0);
        assert_eq!(ctx.take_backlog(), Some((5, 1)));
    }
}
