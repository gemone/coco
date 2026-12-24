# coco-monitor

A supervising role in front of a give-up reply. The agent, when it stops
short, says so -- "the task is not complete", "unable to finish" -- and the
turn ends there. This plugin holds that reply back for one review, asks a
supervising call what to do, and either releases the reply (the review
answered `ACCEPT`) or hands the agent a direction and lets it take another
step.

It is a `Model` adapter, not a second loop: the driver selects it through the
provider's `type`, it calls the real adapter underneath with every argument
untouched, and it only acts on a reply that carries no tool calls and reports
the work unfinished.

## The review session

The review is a session of its own: its own system prompt (judge, do not
work), a compressed view of the job -- the request, the latest tool calls and
what they returned, the reply under review -- and no tools. It can route to a
second model: `monitor.model` sets the wire id for the review,
`monitor.url` and `monitor.secret_name` move it to another endpoint.

The answer follows one of two shapes, read from its first line:

- `ACCEPT` -- the reply stands; nothing more is worth attempting.
- `CONTINUE: <one concrete next step>` -- the agent is handed that step as a
  human message and called again with the tools. An answer that follows
  neither shape is treated as a direction: the review was asked for one.

## Failure and budget

The monitor is a supervisor, never a blocker. Any failure in the review path
-- the call raises, the answer is unusable -- releases the original reply and
leaves a `guard` event naming the failure. Consecutive reviews stop at
`monitor.max_retries` per turn; each turn's count is keyed by its trace
identity, so a new turn or another session starts fresh, and a reply carrying
tool calls -- the agent made progress -- resets it within the turn, so a long
turn keeps its budget.

## Configuration

```yaml
provider:
  agw:
    type: monitor          # selects this adapter
    url: https://gateway.example/v1
    secret: gateway_key
monitor:
  inner: openai            # the adapter this one wraps
  model: another-model     # the review's wire id; empty keeps the turn's
  url: ""                  # a different endpoint for the review, if any
  secret_name: ""          # its credential, when the endpoint differs
  params: {}               # extra request parameters for the review
  max_retries: 2           # consecutive reviews per turn
  lookback: 12             # tool lines the review sees
  max_tokens: 512          # the review's answer budget
  enabled: true
```

The section is declared as a struct (`MonitorConfig`, what `coco explain
monitor` prints): `lookback` and `max_tokens` are at least 1, `max_retries`
at least 0, and a value that does not match the declared type fails with the
field named.

The plugin depends on `coco-api` alone: it is a wire adapter and a role
prompt, not a fork of the loop.
