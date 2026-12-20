use super::*;
use serde_json::json;

#[test]
fn tool_result_parser_finds_synthetic_block() {
    let value = json!({
        "content": [{
            "type": "tool_result",
            "tool_name": "pytest",
            "exit_code": 1,
            "duration_ms": 12,
            "content": "1 failed, 2 passed in 0.3s"
        }]
    });
    let results = tool_results_from_value(&value);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].tool_name, "pytest");
    assert_eq!(results[0].exit_code, 1);
}

#[test]
fn sse_tool_result_parser_finds_synthetic_block() {
    let raw = concat!(
        "data: {\"content\":[{\"type\":\"tool_result\",\"tool_name\":\"cargo test\",\"content\":\"test result: FAILED. 2 passed; 1 failed; 0 ignored\",\"exit_code\":101}]}\n",
        "data: [DONE]\n"
    );
    let results = tool_results_from_sse(raw);
    assert_eq!(results.len(), 1);
    let events = events_for_tool_result(&ctx(), &results[0]);
    assert!(events
        .iter()
        .any(|event| event.event_type == EVENT_TYPE_TEST_RESULT));
    assert!(!events
        .iter()
        .any(|event| event.event_type == "failure_signature"));
    let test_event = events
        .iter()
        .find(|event| event.event_type == EVENT_TYPE_TEST_RESULT)
        .unwrap();
    assert_eq!(test_event.metadata["payload"]["signature"], "unknown");
    assert_eq!(
        test_event.metadata["payload"]["signature_category"],
        "unknown"
    );
    assert_eq!(
        test_event.metadata["payload"]["fingerprint_version"],
        FINGERPRINT_VERSION
    );
}

#[test]
fn validation_parser_recognizes_initial_validator_list() {
    for tool in [
        "cargo",
        "pytest",
        "npm test",
        "eslint",
        "tsc",
        "mypy",
        "ruff",
        "terraform",
        "kubectl",
    ] {
        assert!(classify_validator(tool, "", "").is_some(), "{tool}");
    }
    assert!(classify_validator("printf", "", "").is_none());
}

#[test]
fn unrecognized_tool_only_emits_generic_tool_result() {
    let result = CapturedToolResult {
        tool_name: "printf".to_string(),
        command: String::new(),
        content: "hello".to_string(),
        exit_code: 0,
        duration_ms: 1,
        stdout_summary: "hello".to_string(),
        stderr_summary: String::new(),
    };
    let events = events_for_tool_result(&ctx(), &result);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].event_type, EVENT_TYPE_TOOL_RESULT);
}

#[test]
fn successful_file_edit_emits_linked_patch_result() {
    let result = CapturedToolResult {
        tool_name: "edit".to_string(),
        command: String::new(),
        content: "File edited successfully".to_string(),
        exit_code: 0,
        duration_ms: 5,
        stdout_summary: "File edited successfully".to_string(),
        stderr_summary: String::new(),
    };
    let events = events_for_tool_result(&ctx(), &result);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].event_type, EVENT_TYPE_TOOL_RESULT);
    let patch = &events[1];
    assert_eq!(patch.event_type, "patch_result");
    assert_eq!(patch.metadata["payload"]["patch_applied"], true);
    assert_eq!(patch.metadata["payload"]["patch_reverted"], false);
    // Linked to the tool result via parent_event_id.
    assert_eq!(
        patch.parent_event_id,
        Some(Uuid::parse_str(&events[0].id).unwrap())
    );
}

#[test]
fn failed_file_edit_emits_no_patch_result() {
    let result = CapturedToolResult {
        tool_name: "write_file".to_string(),
        command: String::new(),
        content: "Permission denied".to_string(),
        exit_code: 1,
        duration_ms: 5,
        stdout_summary: String::new(),
        stderr_summary: "Permission denied".to_string(),
    };
    let events = events_for_tool_result(&ctx(), &result);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].event_type, EVENT_TYPE_TOOL_RESULT);
    assert!(!events.iter().any(|e| e.event_type == "patch_result"));
}

#[test]
fn non_edit_tool_emits_no_patch_result() {
    let result = CapturedToolResult {
        tool_name: "grep".to_string(),
        command: String::new(),
        content: "match found".to_string(),
        exit_code: 0,
        duration_ms: 1,
        stdout_summary: "match found".to_string(),
        stderr_summary: String::new(),
    };
    let events = events_for_tool_result(&ctx(), &result);
    assert_eq!(events.len(), 1);
    assert!(!events.iter().any(|e| e.event_type == "patch_result"));
}

#[test]
fn openai_tool_call_id_resolves_name_and_collects_trailing_run() {
    let request = json!({
        "messages": [
            {"role": "user", "content": "fix it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                {"id": "call_b", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_a", "content": "file contents"},
            {"role": "tool", "tool_call_id": "call_b", "content": "File updated successfully."}
        ]
    });
    let results = tool_results_from_request(&request);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].tool_name, "read");
    assert_eq!(results[1].tool_name, "edit");
}

#[test]
fn cat_mentioning_validator_does_not_classify() {
    // `cat Cargo.toml` merely mentions cargo; it must not emit a
    // compile_result, or any post-edit `cat` of a validator config would
    // count as a successful validation.
    assert!(classify_validator("bash", "cat Cargo.toml", "").is_none());
    assert!(classify_validator("bash", "cat tsconfig.json", "").is_none());
    assert!(classify_validator("bash", "grep -rn pytest .", "").is_none());
    assert!(classify_validator("bash", "cargo install ripgrep", "").is_none());
}

#[test]
fn bash_command_classifies_as_validator() {
    let request = json!({
        "messages": [
            {"role": "user", "content": "run tests"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_t", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"cargo test --lib\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_t", "content": "test result: ok. 622 passed; 0 failed"}
        ]
    });
    let results = tool_results_from_request(&request);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].tool_name, "bash");
    assert_eq!(results[0].command, "cargo test --lib");
    let events = events_for_tool_result(&ctx(), &results[0]);
    assert!(events.iter().any(|e| e.event_type == EVENT_TYPE_TEST_RESULT));
}

#[test]
fn anthropic_tool_use_id_resolves_name() {
    let request = json!({
        "messages": [
            {"role": "user", "content": "fix it"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "edit", "input": {}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "File updated successfully."}
            ]}
        ]
    });
    let results = tool_results_from_request(&request);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].tool_name, "edit");
}
