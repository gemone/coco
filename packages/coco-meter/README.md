# coco-meter

Token usage, counted as it passes. This plugin is a `Model` facade: the driver
selects it through the provider's `type`, it calls the real adapter underneath
unchanged, and it adds up the usage each returned call reports. Beside the
facade it contributes one read-only tool, `meter`, so the model can ask what
the assembly has spent.

## The report

`meter` takes no arguments and answers one `key: value` line per value:

- `calls` -- returned calls the facade has seen;
- `input_tokens`, `output_tokens` -- cumulative totals; `input_tokens` counts
  the full prompt (uncached input plus prompt-cache reads and writes);
- `cache_read_input_tokens`, `cache_creation_input_tokens` -- cumulative prompt
  cache portions included in `input_tokens`;
- `last_input_tokens`, `peak_input_tokens` -- the latest and largest input
  counts for the most recent measured model (calls without usage do not
  change them); both count the full prompt size;
- `elapsed_seconds` -- since the assembly set the plugin up;
- `model` -- the most recent measured call's wire id;
- `context_window`, `headroom_tokens` -- the configured window for that model
  and that model's peak input's headroom against it, or `unknown` when
  `windows` has no entry.

The tool is `read_only`, so it stays out of the review and approval paths.

## Count scope

The facade counts the calls that pass through it: the loop's main calls, its
corrective calls and capilogue, the tool review, `/compact` and the
finish gate when they route through the selected adapter. A facade's own
extra calls go to that facade's inner adapter, so the monitor's review
reaches the meter when the meter is the monitor's inner adapter
(`monitor.inner: meter`) and misses it when the meter wraps the monitor
(`meter.inner: monitor`): nest the meter innermost to count the most. A
plugin that selects an adapter on its own -- `auto-learning`'s distillation,
a finish gate's own model -- is never counted.

The tally is process-cumulative, not per turn or per session: `Model.complete`
carries no conversation or turn identity, so the facade cannot split it
faithfully. Exact turn-scoped counts are the loop's `TurnSnapshot` and the
`GUARD`/`ASSISTANT_FINISHED` events. Token counts are exact; turning them into
money needs the deployment's own price table.

## Read-only access for resource projection

`MeterModel.usage_summary()` returns a frozen `UsageSummary` whose fields
mirror the `SessionUsage` status projection (`calls`, `input_tokens`,
`output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`,
`last_input_tokens`, `peak_input_tokens`, `model`, `context_window`,
`headroom_tokens`). `MeterModel.usage_calls()` returns a
frozen tuple of `UsageCall` entries (`call`, `model`, `input_tokens`,
`output_tokens`, `ts`, `cache_read_input_tokens`, `cache_creation_input_tokens`)
in call order, one per measured call, for `UsageRecord`
projection; calls without reported usage advance the call index but add no
entry. Both accessors are read-only and leave the tool report, cumulative
counts and headroom semantics unchanged. Session identities stay with the
loop, which owns the session-scoped resources.

## Configuration

```yaml
provider:
  agw:
    type: meter            # selects this adapter
    url: https://gateway.example/v1
    secret: gateway_key
meter:
  inner: openai            # the adapter this one wraps; not "meter" itself
  windows:                 # model id -> context window in tokens
    gpt-example: 128000
  enabled: true            # false makes the facade a pure passthrough
```

The profile must list `meter` in its `plugins` before a provider may select
`type: meter`; the shipped profiles do not. An `inner` naming the meter itself
is rejected at setup, and a cycle between two facades is rejected on the first
call instead of recursing.

The section is declared as a struct (`MeterConfig`, what `coco explain meter`
prints); a value that does not match the declared type fails with the field
named.

The plugin depends on `coco-api` alone: it is a wire facade and a counter, not
a fork of the loop.
