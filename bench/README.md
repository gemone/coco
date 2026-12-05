# Benchmarks

Baselines for hand-run measurements. Nothing here is in CI and nothing asserts
a threshold: a number is only meaningful against the table recorded below and
the machine it was taken on.

## Bus

Baselines for the event bus.

```bash
uv run python bench/bus_bench.py
```

## What is measured

Every case emits `N` events and waits for `drain()` before stopping the clock,
so the rate counts events that were actually delivered, not events that were
accepted into the intake and rejected later.

| Case | Producers | Subscribers | Handler | Measures |
|:---|:---|:---|:---|:---|
| `emit_only` | 1 thread (the loop) | 0 | — | the cost of `emit` itself: stamping, locking, waking |
| `one_lane` | 1 thread | 1 | immediate `return` | intake → route → actor → handler, one lane |
| `one_lane_yield` | 1 thread | 1 | `await sleep(0)` | the same, with a scheduling point per event |
| `fanout` | 1 thread | 8 | immediate `return` | fan-out cost: one event, eight actors |
| `threads` | 6 threads | 4 | immediate `return` | contended producers; measures the intake lock |
| `traces` | 1 thread | 1 | immediate `return` | 64 concurrent lanes instead of one |

Reported per case: `emit/s`, `deliveries/s` (emit × subscribers), and
`p50`/`p99` per-event handler latency.

The intake capacity is raised per case via `EventBus(capacity=...)`. At the
default of 1024, a producer that outruns the dispatcher hits `BusOverflow` —
which is the bus working as designed, but it would measure rejection, not
delivery.

## Baseline

Recorded 2026-10-25, Linux x86_64, CPython 3.14, trio, one shared core.
Treat these as order-of-magnitude, not as a target.

```
                 emit/s  deliveries/s   p50      p99
emit_only        411,654            0     —        —
one_lane         178,019      178,019   0.5us   1.0us
one_lane_yield    91,143       91,143   5.6us  10.1us
fanout x8         37,732      301,857   0.5us   0.8us
traces x64       115,214      115,214   0.5us   1.1us
threads x6        51,308      205,233   0.5us   0.9us
```

Reading the table:

- `one_lane` vs `emit_only`: an actor per delivery costs ~2.3x over raw emit.
- `one_lane_yield` vs `one_lane`: one `sleep(0)` per event costs ~2x more.
- `fanout x8`: emit rate drops ~4.7x under fan-out, but total deliveries
  (302k/s) exceed the single-lane number -- the bus is not the bottleneck at
  8 lanes.
- `threads x6`: contended producers reach ~205k deliveries/s; the intake lock
  serializes them by design.
- The benchmarks raise the intake capacity (rejection is not throughput). At the
  default of 1024, a producer that outruns the dispatcher gets `BusOverflow`.

Two bounds found by writing this suite, both real behavior:

- A producer that never lets the bus settle is judged a cycle after the
  dispatch budget (`EventBus(budget=...)`, 10000 by default) is spent. The
  round resets on any idle observation, from wherever it comes -- including
  `drain()` between batches.
- The `threads x6` case hit the default intake capacity in 0.15s. Under a
  sustained burst, expect `BusOverflow` on the producer side. The same case can
  also hit the dispatch budget (~1 run in 4): its six threads emit 15000 events
  with no batch drains, more than one settling round's budget, and whether the
  bus observes an idle moment to start a fresh round is a race.

## TUI

Baselines for the chat front, run by hand:

```bash
uv run python bench/tui_bench.py
```

Each case mounts `ChatApp` under a headless Textual pilot and drives the same
entry points the event loop uses -- `show_tool` for the transcript,
`show_delta` / `show_reasoning` for live blocks -- timing the app thread's work
including the layout settle. The terminal is 120x40; the pilot's own `pause()`
costs about 21ms and is the measurement floor.

| Case | Measures |
|:---|:---|
| `append` | settled tool blocks mounted one by one, layout included |
| `resize` | full transcript relayout at 160x50 and 80x24 |
| `reply paint` | `_paint_live` at 10k/50k/120k/250k accumulated characters |
| `think paint` | the same for the plain-text thinking block |
| `tail` | a standalone Markdown renderable of the trailing 8k characters |
| `segments` | mounting one more 8k Markdown widget at each cumulative size |
| `finish` | the one full render closing a reply, at each size |
| `tick` | one `_tick()` with nothing pending, against the `pause` floor |

Baseline recorded 2026-12-03, Linux x86_64 (16 threads), CPython 3.14.10,
Textual 8.2.8. `update` is the call itself; `settle` is the following layout
and render.

Before the live blocks were bounded (whole buffer rendered per paint):

```
reply   10,000  update=  8.0ms  settle= 234.7ms
reply   50,000  update= 37.5ms  settle= 544.9ms
reply  120,000  update= 78.1ms  settle=1307.7ms
reply  250,000  update=152.3ms  settle=2770.0ms

think  250,000  update=  1.0ms  settle=1354.4ms
```

After (each live paint renders at most the trailing 12k characters):

```
reply   10,000  update=  6.6ms  settle= 274.4ms
reply   50,000  update=  8.1ms  settle= 143.3ms
reply  120,000  update=  7.9ms  settle= 108.7ms
reply  250,000  update=  7.5ms  settle= 103.0ms

think  250,000  update=  0.7ms  settle=  55.2ms
```

Reading the table:

- A whole-buffer paint costs grow with the reply; at 250k the settle (2.8s)
  blocked input for the duration. The 12k window keeps every live paint near
  the ~0.1s floor at any length. The finish still renders the full reply once.
- `tail` and `segments` show the same floor for the two alternatives that keep
  older streamed text visible mid-stream; the shipped window drops that text
  until the finish.
- Transcript growth is linear and cheap per block (`append` ~2.2ms); a
  500-block relayout costs ~0.5s and happens only on resize.
- `tick` matches the pause floor, so an idle front costs nothing measurable.
- `finish` stays a one-time O(n) render: 0.1s at 10k characters, 1.0s at 50k,
  3.9s at 250k (middle rows swing with machine load). Bounding it would trade
  either complexity (progressive segment mounts cost the same total) or
  fidelity (a clipped final render); left as is.
