#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedToolResult {
    pub tool_name: String,
    /// Shell command that produced this result, when the tool is a shell
    /// wrapper (e.g. `bash`). Used for validator classification; empty for
    /// non-shell tools. Kept separate from `tool_name` so capability matching
    /// (exact-name) still works.
    pub command: String,
    pub content: String,
    pub exit_code: i32,
    pub duration_ms: u64,
    pub stdout_summary: String,
    pub stderr_summary: String,
}
