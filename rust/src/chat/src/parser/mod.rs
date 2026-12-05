// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

pub mod reasoning;
pub mod tool;
pub mod unified;

use std::convert::Infallible;
use std::fmt;
use std::str::FromStr;

use serde_with::{DeserializeFromStr, SerializeDisplay};

pub use vllm_parser::output_grammar::ToolStrictLevel;

use crate::registry::{ModelRegistry, Registry};

/// Specify which reasoning or tool-call parser implementation to use.
#[derive(Debug, Clone, PartialEq, Eq, Default, DeserializeFromStr, SerializeDisplay)]
pub enum ParserSelection {
    /// Use model-based auto-detection.
    #[default]
    Auto,
    /// Disable the parser entirely.
    None,
    /// Force one specific parser implementation by name.
    Explicit(String),
}

impl ParserSelection {
    pub const AUTO_LITERAL: &str = "auto";
    pub const NONE_LITERAL: &str = "none";

    /// Resolve a reasoning parser name, preferring a matching unified parser.
    pub fn resolve_reasoning_name<'a>(
        &'a self,
        model_id: &str,
        registry: &'a ModelRegistry,
    ) -> Option<&'a str> {
        self.resolve_name(model_id, registry, &registry.reasoning_parsers)
    }

    /// Resolve a tool parser name, preferring a matching unified parser.
    pub fn resolve_tool_name<'a>(
        &'a self,
        model_id: &str,
        registry: &'a ModelRegistry,
    ) -> Option<&'a str> {
        self.resolve_name(model_id, registry, &registry.tool_parsers)
    }

    /// Parsers resolve `auto` by model ID only: `vllm-cmd` resolves the managed
    /// engine's reasoning parser before the model config is read.
    fn resolve_name<'a, C>(
        &'a self,
        model_id: &str,
        registry: &'a ModelRegistry,
        kind: &'a Registry<C>,
    ) -> Option<&'a str> {
        match self {
            Self::Auto => registry
                .unified_parsers
                .resolve_auto(None, model_id)
                .or_else(|| kind.resolve_auto(None, model_id)),
            Self::None => None,
            Self::Explicit(name) => Some(name),
        }
    }
}

/// Validate explicit parser override names without starting request processing.
pub fn validate_parser_overrides(
    tool_call_parser: &ParserSelection,
    reasoning_parser: &ParserSelection,
    registry: &ModelRegistry,
) -> crate::Result<()> {
    validate_selection(
        tool_call_parser,
        "tool",
        &registry.tool_parsers,
        &registry.unified_parsers,
    )?;
    validate_selection(
        reasoning_parser,
        "reasoning",
        &registry.reasoning_parsers,
        &registry.unified_parsers,
    )
}

fn validate_selection<C, U>(
    selection: &ParserSelection,
    kind: &'static str,
    parsers: &Registry<C>,
    unified: &Registry<U>,
) -> crate::Result<()> {
    if let ParserSelection::Explicit(name) = selection
        && !parsers.contains(name)
        && !unified.contains(name)
    {
        let mut available_names = parsers.list();
        available_names.extend(unified.list());
        available_names.sort_unstable();
        available_names.dedup();
        return Err(crate::Error::ParserUnavailableByName {
            kind,
            name: name.clone(),
            available_names,
        });
    }
    Ok(())
}

impl FromStr for ParserSelection {
    type Err = Infallible;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Ok(if value.eq_ignore_ascii_case(Self::AUTO_LITERAL) {
            Self::Auto
        } else if value.eq_ignore_ascii_case(Self::NONE_LITERAL) {
            Self::None
        } else {
            Self::Explicit(value.to_owned())
        })
    }
}

impl fmt::Display for ParserSelection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str(Self::AUTO_LITERAL),
            Self::None => f.write_str(Self::NONE_LITERAL),
            Self::Explicit(name) => f.write_str(name),
        }
    }
}

/// The creator registered as `name` in a parser registry of `kind`.
pub(crate) fn registered<'a, C>(
    registry: &'a Registry<C>,
    kind: &'static str,
    name: &str,
) -> crate::Result<&'a C> {
    registry.get(name).ok_or_else(|| crate::Error::ParserUnavailableByName {
        kind,
        name: name.to_string(),
        available_names: registry.list(),
    })
}
