# Bus benchmarks

Baselines for the event bus, run by hand. Nothing here is in CI and nothing
asserts a threshold: a number is only meaningful against the table recorded
below and the machine it was taken on.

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
