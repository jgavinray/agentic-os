# Classification Corpus Labeling

## Export Low-Margin Cases

Run weekly or after any scorer change:

```bash
curl -s -H "Authorization: Bearer sk-agent-clean-002" \
  "http://localhost:8088/classification/low-margin-export?limit=50" \
  > /tmp/classification-low-margin.jsonl
```

## Hand-Label

Read each JSONL line and decide the correct intent. If the exported text contains sensitive data (tokens, paths, internal URLs), paraphrase it before storing.

## Append to Corpus

Add labeled cases to `orchestrator/tests_data/classification_corpus.json` as JSON objects:

```json
{
  "text": "the paraphrased or original request text",
  "expected_intent": "the intent string"
}
```

`expected_intent` must match a valid `RequestIntent::as_str()` string.

## Validate

```bash
cargo test --manifest-path orchestrator/Cargo.toml --lib corpus
```

Test failures mean either bad labels or real scorer gaps.

- **Bad labels**: fix the corpus entry.
- **Real scorer gaps**: make focused weight adjustments in `orchestrator/src/request_classification/rule_intent.rs`, keeping the new corpus case as a regression test.

## LLM-Assisted Classifier

At about 100 labeled cases, evaluate the deferred LLM-assisted classifier against this corpus before considering enabling it.
