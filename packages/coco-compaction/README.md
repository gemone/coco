# coco-compaction

The compaction plugin for coco: the shipped implementation of the
session-context contract (`coco.api.hooks.SessionSpec.session_context`).

The contract lets any plugin rewrite a conversation's context; this plugin's
strategy is compaction. A model-written summary stands in for the old turns,
followed by the last `keep_turns` user turns verbatim.

The hook is async: it awaits the summarizing call itself, so the summary
streams to the UI as it is written. The answer is `None` only when there is
nothing to fold -- a conversation too short to be worth folding, a reply
too empty to summarize, or an automatic trigger while `auto` is off. A provider
failure raises: the drive reports it and the conversation continues unmodified
-- failure and decline are different outcomes.

The contract is context modification, not compaction itself: the drive awaits
the implementations in the order pluggy delivers them and takes the first
answer that folds; a deployment swaps the strategy by registering a competing
implementation of the same hook.

The hook carries the trigger (`manual` from `/compact`, `pressure` from the
loop's pre-call token estimate, `overflow` when a provider refused a call for
exceeding the context limit) and the target prompt-token budget the folded
list must fit -- for `pressure` and for `overflow` when the model declares a
window; an `overflow` fold without a declared window passes no budget. A fold
after an earlier fold feeds the previous `[conversation summary]` back in as
input, so accumulated state survives repeated folds; the summary is never
counted as one of the kept user turns.

## Configuration

```yaml
compaction:
  keep_turns: 2
  auto: false
  reserve_tokens: 8192
```

`keep_turns` is the number of user turns kept verbatim after the summary;
the default is 2, and the value is at least 0 (0 folds everything). A turn
begins at a user message with human provenance and runs up to the next;
registered context messages and earlier summaries are not turns. A negative or
non-numeric value is a configuration error naming the field, and a
conversation holding at most `keep_turns` turns is never folded by a manual
`/compact`.

`auto` (default false) enables automatic folding: the shipped strategy answers
the `pressure` and `overflow` triggers and publishes `reserve_tokens` through
`session_reserve`; while off it declines those triggers and publishes no
reserve, leaving manual `/compact` as the only fold. `reserve_tokens` (at
least 0; default 8192) is the headroom the loop keeps below the model's
context window while `auto` is on: it triggers pressure when the estimated
prompt tokens cross `context_window - reserve_tokens` and passes that ceiling
as the fold budget. With a budget the fold starts from `keep_turns` and,
when the summary plus the kept tail still estimates over it -- measured from
the folded list's content alone, since a kept reply's usage describes the
pre-fold prompt -- folds the whole conversation so only the summary remains.
Without a budget an `overflow` fold with at most `keep_turns` turns folds the
whole conversation; the other triggers keep the `keep_turns` refusal.

Add `compaction` to a profile's plugin list to assemble it.
