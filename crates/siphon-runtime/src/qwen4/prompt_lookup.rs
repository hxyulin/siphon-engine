//! Re-exports the shared generic [`PromptLookup`] drafter for Qwen 4 MTP with zero
//! behavioral change.

pub use crate::prompt_lookup::PromptLookupStats;
pub(crate) use crate::prompt_lookup::{MAX_LOOKUP_DRAFT as MAX_QWEN4_LOOKUP_DRAFT, PromptLookup};
