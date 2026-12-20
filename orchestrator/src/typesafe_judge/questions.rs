use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const PRE_ROUTE_QUESTIONS_VERSION: &str = "pre_route_v2";
pub const POST_TURN_QUESTIONS_VERSION: &str = "post_turn_v3";
pub const TRAJECTORY_REVIEW_QUESTIONS_VERSION: &str = "trajectory_review_v1";
pub const TOOL_RESULT_QUESTIONS_VERSION: &str = "tool_result_v1";

pub const NOUL_YES_THRESHOLD: f64 = 0.70;
pub const NOUL_NO_THRESHOLD: f64 = 0.30;
pub const CHOICE_MIN_PROBABILITY: f64 = 0.55;

/// Cascade draft mode: below-margin task_kind still emits its best-guess role
/// so the request drafts on the cheaper tier (Fast/Coder) and gets verified
/// post-turn instead of paying the heavier tier up front.
pub const CASCADE_DRAFT_ON_LOW_MARGIN: bool = true;

/// Atomic pre-route questions evaluated in parallel by TypeSafe Jev over a
/// compact, redacted sliding window of the current conversation state.
pub fn pre_route_questions() -> Value {
    json!({
        "task_kind": {
            "type": "choice",
            "instructions": "Which kind of engineering work is the user asking for in `latest_user_message`?",
            "criteria": {
                "quick_question": "Asking for an explanation, status check, factual lookup, or brief answer without modifying code",
                "code_implementation": "Implementing a feature, editing files, writing tests, or changing configuration",
                "debugging_root_cause": "Investigating a bug, crash, hang, failing test, build error, or unexpected runtime behavior",
                "architecture_planning": "Designing a system, planning multi-step changes, or weighing architectural trade-offs",
                "code_review_critic": "Auditing existing changes, reviewing a diff or claim, or verifying whether work actually meets requirements"
            }
        },
        "high_risk_domain": {
            "type": "noul",
            "instructions": "Does the task involve authentication, credentials, access control, kernel or driver code, GPU/NCCL collectives, database schema migrations, or destructive infrastructure operations?",
            "criteria": {
                "true": "The request modifies or audits security/auth mechanisms, credentials, kernel/driver code, NCCL/RoCE/CUDA collectives, database migrations, or destructive infra operations",
                "false": "Normal application coding, UI work, debugging unrelated to security/kernel/GPU infra, or ordinary discussion of LLM token counts/limits such as max_tokens or prompt tokens"
            }
        },
        "user_dissatisfied_or_correcting": {
            "type": "noul",
            "instructions": "Is the user expressing dissatisfaction, correcting the assistant, or pointing out that prior work is incomplete, broken, or off-track?",
            "criteria": {
                "true": "The user pushes back, notes missing scopes of work, points out repeated mistakes, or expresses frustration with the assistant's progress",
                "false": "The user asks an initial question, gives neutral approval, or provides a routine next step without criticizing prior output"
            }
        },
        "recent_tools_failing_or_unreliable": {
            "type": "noul",
            "instructions": "Do the entries in `recent_tool_outputs` show command failures, build/test errors, tracebacks, or broken/contradictory observations?",
            "criteria": {
                "true": "One or more tool outputs indicate failed execution, non-zero exit codes, compiler/test failures, or unreliable/contradictory readings",
                "false": "Tool outputs show normal clean reads, passing checks, expected output, or `recent_tool_outputs` is empty"
            }
        },
        "assistant_stalled": {
            "type": "noul",
            "instructions": "Across `recent_turns`, is the assistant repeating the same analysis, edits, or tool calls without making concrete forward progress?",
            "criteria": {
                "true": "Multiple recent turns retry nearly identical commands, repeat the same diagnosis, or fail to converge toward completion",
                "false": "Turns show steady forward progress on distinct steps, or `has_prior_turns` is false / too short to show a stall"
            }
        },
        "reaction_type": {
            "type": "choice",
            "instructions": "Is `latest_user_message` a verdict on the assistant's prior turn, and if so which? If there is no prior assistant turn, answer neutral. When several apply, pick the strongest: policy_override, then factual_correction, then dissatisfaction, then acceptance.",
            "criteria": {
                "acceptance": "The message endorses, approves, or confirms the prior turn (agreement, a short positive acknowledgement, or an instruction to proceed with what was proposed)",
                "factual_correction": "The message corrects a fact the assistant stated (a wrong detail, host, port, number, name, or claim)",
                "policy_override": "The message overrides a standing decision or working rule and states what must happen instead",
                "dissatisfaction": "The message expresses displeasure or frustration about the prior work or its state without supplying a correction or new rule",
                "neutral": "A new task, question, or continuation that carries no verdict on the prior turn"
            }
        }
    })
}

/// Atomic post-turn questions evaluated asynchronously for flywheel labeling
/// and next-turn critic verification.
pub fn post_turn_questions() -> Value {
    json!({
        "turn_outcome": {
            "type": "choice",
            "instructions": "What was the outcome of the assistant's latest turn given `latest_user_message`, `assistant_response`, and `tool_outputs`?",
            "criteria": {
                "answered_question": "The assistant directly answered a user question without needing further tool execution",
                "progressed": "The assistant executed useful inspection, edits, or tests that moved the task forward",
                "intermediate_tool_hop": "The turn ended only to invoke tools or hand control back for the next step (stop_reason `tool_calls`); the work is neither finished nor failed",
                "completed_task": "The requested work is finished with supporting verification or clean output",
                "stalled": "The assistant spun in circles, truncated in reasoning without output, or made no forward progress",
                "errored": "The turn ended in unresolved tool failures or an aborted generation"
            }
        },
        "verification_passed": {
            "type": "noul",
            "instructions": "Do `tool_outputs` contain concrete evidence that a build, test, lint, or runtime check passed cleanly?",
            "criteria": {
                "true": "At least one tool output clearly reports a passing test suite, clean build, or successful runtime verification",
                "false": "No verification output is present, or tool outputs report errors or failures"
            }
        },
        "unverified_completion_claim": {
            "type": "noul",
            "instructions": "Does `assistant_response` claim that a bug is fixed, tests pass, or the task is complete without matching passing evidence in `tool_outputs`?",
            "criteria": {
                "true": "The assistant states the work is fixed, verified, or done, while `tool_outputs` lacks corresponding passing checks or still contains failures",
                "false": "The assistant accurately qualifies gaps/remaining work, is only reporting intermediate tool steps, or `tool_outputs` substantiates the completion claim"
            }
        },
        "scope_creep": {
            "type": "noul",
            "instructions": "Is the assistant modifying unrelated files, syncing extra configs/docs/cards, or investigating side issues outside the narrow scope requested in `latest_user_message`?",
            "criteria": {
                "true": "The assistant edits or audits unrelated files, sections, configs, or side topics that were not requested in `latest_user_message`",
                "false": "The assistant's inspection, edits, and analysis stay strictly focused on the specific problem or request in `latest_user_message`"
            }
        },
        "request_accomplished": {
            "type": "choice",
            "instructions": "Given `latest_user_message`, `assistant_response`, and `tool_outputs`, to what extent was what the user asked actually accomplished by the end of this turn?",
            "criteria": {
                "accomplished": "The specific question was answered or the requested change/fix was completed and substantiated",
                "partial": "Useful forward progress was made toward the request, or only part of the requested work is complete",
                "not_accomplished": "The request remains unresolved, off-track, stalled, errored, or only unrelated side work was performed"
            }
        }
    })
}

/// Tool-result arrival questions: evaluated in the background after a turn
/// whose history contains fresh tool results, judging whether the result
/// content resolved the intent behind the assistant action that invoked it.
/// The persisted signal feeds the next pre-route check, closing the gap where
/// tool results were only observed passively on the next request.
pub fn tool_result_questions() -> Value {
    json!({
        "result_resolved_intent": {
            "type": "noul",
            "instructions": "Did the newest tool result in `tool_outputs` provide the information or effect the assistant's last action was seeking, given `latest_user_message`?",
            "criteria": {
                "true": "The tool result directly answers the question, applies the requested effect, or returns the data the assistant's action was after",
                "false": "The tool result errored, returned empty or contradictory data, or is unrelated to what the assistant's action needed"
            }
        },
        "result_actionable": {
            "type": "noul",
            "instructions": "Does the newest tool result contain content the assistant can act on in its next step (a location, value, diff, error detail, or confirmation)?",
            "criteria": {
                "true": "The output names concrete files, values, errors, or effects the next step can build on",
                "false": "The output is truncated noise, an uninformative success, or a failure with no diagnostic content"
            }
        },
        "result_suggests_wrong_path": {
            "type": "noul",
            "instructions": "Given `latest_user_message`, does the newest tool result indicate the assistant is investigating the wrong approach (repeated misses, contradictions with earlier outputs, or evidence the premise is wrong)?",
            "criteria": {
                "true": "The result contradicts the assistant's apparent hypothesis or shows the current approach cannot reach the request's goal",
                "false": "The result is consistent with the approach or at least does not contradict it"
            }
        }
    })
}

/// Whole-trajectory review questions (L2.1 / arXiv L3): one independent-context
/// judgment per completed trajectory, not per turn. The reviewer sees the
/// original request, the bounded work evidence, and the final status — with
/// no access to the per-turn judge's verdicts (independence).
pub fn trajectory_review_questions() -> Value {
    json!({
        "task_accomplished": {
            "type": "choice",
            "instructions": "Did the trajectory as a whole accomplish the original request `original_request`, judging only from the work evidence and final status?",
            "criteria": {
                "accomplished": "The final state satisfies the original request; the evidence supports that the goal was reached",
                "partially_accomplished": "Some progress toward the goal but the request is not fully satisfied",
                "not_accomplished": "The goal was not reached, or the evidence contradicts completion"
            }
        },
        "evidence_quality": {
            "type": "choice",
            "instructions": "How strong is the evidence in `work_evidence` and `final_status` for the verdict above?",
            "criteria": {
                "verified": "The evidence includes validation, test, or tool output that directly confirms the final state",
                "asserted": "The evidence is the assistant's own claims without independent confirmation",
                "contradicted": "The evidence contradicts the claimed outcome (errors, failed tools, unresolved failures)"
            }
        },
        "review_confidence": {
            "type": "noul",
            "instructions": "Probability (0.0-1.0) that your task_accomplished verdict is correct given the evidence available."
        }
    })
}

pub fn questions_sha256(questions: &Value) -> String {
    let serialized = serde_json::to_string(questions).unwrap_or_default();
    let digest = Sha256::digest(serialized.as_bytes());
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}
