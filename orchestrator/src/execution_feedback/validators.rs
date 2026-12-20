#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationKind {
    Compile,
    Test,
    Lint,
    TypeCheck,
    Schema,
    StaticAnalysis,
    Other,
}

pub const VALIDATOR_TYPES: [&str; 7] = [
    "compile",
    "test",
    "lint",
    "type_check",
    "schema",
    "static_analysis",
    "other",
];

pub fn validate_validator_type(value: Option<&str>) -> Result<(), String> {
    if let Some(value) = value {
        if !VALIDATOR_TYPES.contains(&value) {
            return Err(format!("invalid validator_type `{value}`"));
        }
    }
    Ok(())
}

pub(crate) fn validator_type_str(kind: ValidationKind) -> &'static str {
    match kind {
        ValidationKind::Compile => "compile",
        ValidationKind::Test => "test",
        ValidationKind::Lint => "lint",
        ValidationKind::TypeCheck => "type_check",
        ValidationKind::Schema => "schema",
        ValidationKind::StaticAnalysis => "static_analysis",
        ValidationKind::Other => "other",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatorSpec {
    pub validator: &'static str,
    pub kind: ValidationKind,
}

pub fn classify_validator(tool_name: &str, command: &str, content: &str) -> Option<ValidatorSpec> {
    // Validator names are intentionally bounded for metrics cardinality. Match
    // by substring because tool names often arrive as full shell commands.
    // `command` carries the shell command for generic wrappers (e.g. `bash`),
    // so `cargo test` inside a bash call is still recognized.
    let name = tool_name.to_ascii_lowercase();
    let command = command.to_ascii_lowercase();
    let body = content.to_ascii_lowercase();
    // Tool names match by substring (names often arrive as full commands).
    // The command side matches only on the LEADING subcommand: `cat
    // Cargo.toml` must not classify as a cargo build, or any post-edit `cat`
    // of a validator config would emit a spurious successful validation.
    let name_matches = |needle: &str| name.contains(needle);
    let command_starts = |binary: &str| {
        command == binary || command.starts_with(&format!("{binary} "))
    };
    let matches = |needle: &str| name_matches(needle) || command_starts(needle);
    if matches("pytest") {
        return Some(ValidatorSpec {
            validator: "pytest",
            kind: ValidationKind::Test,
        });
    }
    if matches("npm test") || name == "npm-test" || matches("jest") {
        return Some(ValidatorSpec {
            validator: "npm test",
            kind: ValidationKind::Test,
        });
    }
    if matches("cargo") {
        // On the command side only build/test/lint/check subcommands are
        // validation; `cargo install` or `cargo publish` are not (same rule
        // as tool_mediation/shell.rs::is_shell_validation).
        let cargo_command_is_validation = command_starts("cargo test")
            || command_starts("cargo build")
            || command_starts("cargo check")
            || command_starts("cargo clippy")
            || command_starts("cargo fmt");
        if name_matches("cargo") || cargo_command_is_validation {
            let kind = if matches("test") || body.contains("test result:") {
                ValidationKind::Test
            } else if matches("clippy") {
                ValidationKind::Lint
            } else {
                ValidationKind::Compile
            };
            return Some(ValidatorSpec {
                validator: "cargo",
                kind,
            });
        }
    }
    if matches("eslint") {
        return Some(ValidatorSpec {
            validator: "eslint",
            kind: ValidationKind::Lint,
        });
    }
    if matches("tsc") {
        return Some(ValidatorSpec {
            validator: "tsc",
            kind: ValidationKind::TypeCheck,
        });
    }
    if matches("mypy") {
        return Some(ValidatorSpec {
            validator: "mypy",
            kind: ValidationKind::TypeCheck,
        });
    }
    if matches("ruff") {
        return Some(ValidatorSpec {
            validator: "ruff",
            kind: ValidationKind::Lint,
        });
    }
    if matches("terraform") {
        return Some(ValidatorSpec {
            validator: "terraform",
            kind: ValidationKind::Schema,
        });
    }
    if matches("kubectl") {
        return Some(ValidatorSpec {
            validator: "kubectl",
            kind: ValidationKind::Schema,
        });
    }
    None
}
