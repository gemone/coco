# coco-compaction

The compaction plugin for coco: the shipped implementation of the
session-context contract (`coco.api.hooks.SessionSpec.session_context`).

The contract lets any plugin rewrite a conversation's context; this plugin's
strategy is compaction. A model-written summary stands in for the old turns,
followed by the last `keep_turns` user turns verbatim. Everything that can
fail declines -- the hook returns `None` and the conversation continues
unmodified: a provider error, an empty reply, a conversation too short to be
worth folding.

The contract is context modification, not compaction itself: a deployment
swaps the strategy by registering an earlier implementation of the same hook;
first result wins.

## Configuration

```yaml
compaction:
  keep_turns: 2
```

`keep_turns` is the number of user turns kept verbatim after the summary;
the default is 2. Junk or negative values fall back to the default, and a
conversation holding at most `keep_turns` turns is never folded.

Add `compaction` to a profile's plugin list to assemble it.
