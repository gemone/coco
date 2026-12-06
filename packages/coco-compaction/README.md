# coco-compaction

The compaction plugin for coco: the shipped implementation of the
session-context contract (`coco.api.hooks.SessionSpec.session_context`).

The contract lets any plugin rewrite a conversation's context; this plugin's
strategy is compaction. A model-written summary stands in for the old turns,
followed by the last `keep_turns` user turns verbatim.

The hook is async: it awaits the summarizing call itself, so the summary
streams to the UI as it is written. The answer is `None` only when there is
nothing to fold -- a conversation too short to be worth folding, or a reply
too empty to summarize. A provider failure raises: the drive reports it and
the conversation continues unmodified -- failure and decline are different
outcomes.

The contract is context modification, not compaction itself: the drive awaits
the implementations in the order pluggy delivers them and takes the first
answer that folds; a deployment swaps the strategy by registering a competing
implementation of the same hook.

## Configuration

```yaml
compaction:
  keep_turns: 2
```

`keep_turns` is the number of user turns kept verbatim after the summary;
the default is 2, and the value is at least 0 (0 folds everything). A
negative or non-numeric value is a configuration error naming the field, and
a conversation holding at most `keep_turns` turns is never folded.

Add `compaction` to a profile's plugin list to assemble it.
