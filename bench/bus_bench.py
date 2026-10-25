"""Bus benchmarks. Run by hand: ``uv run python bench/bus_bench.py``.

Each case emits a fixed number of events, then waits for the bus to settle, so
the rates describe delivery rather than acceptance. See ``bench/README.md`` for
what each case is for and where the baseline lives.
"""

import statistics
import threading
import time
from collections.abc import Awaitable, Callable

import anyio
import anyio.lowlevel
from coco.api.models import Event, EventKind
from coco.core.bus import EventBus

N = 20_000


def _noop(event: Event) -> Awaitable[None]:
    async def handler() -> None:
        return None

    return handler()


def _yield(event: Event) -> Awaitable[None]:
    async def handler() -> None:
        await anyio.lowlevel.checkpoint()

    return handler()


async def run_case(
    *,
    handler: Callable[[Event], Awaitable[None]],
    subscribers: int,
    threads: int = 0,
    traces: int = 1,
    events: int = N,
) -> tuple[float, list[float]]:
    """Emit ``events`` (per thread) and return (seconds, per-handler latencies)."""
    latencies: list[float] = []

    def timed(fn: Callable[[Event], Awaitable[None]]) -> Callable[[Event], Awaitable[None]]:
        async def wrapped(event: Event) -> None:
            start = time.perf_counter()
            await fn(event)
            latencies.append(time.perf_counter() - start)

        return wrapped

    async with EventBus(capacity=events * 4 * max(threads, 1)) as bus:
        for i in range(subscribers):
            bus.subscribe(timed(handler), name=f"s{i}", capacity=events * 4 * max(threads, 1))

        def emit_batch(seed: int, start: int, stop: int) -> None:
            for i in range(start, stop):
                bus.emit(Event(kind=EventKind.TURN_STARTED, trace_id=f"t{(i + seed) % traces}"))

        async def produce(seed: int, batch: int = 512) -> None:
            # Drain between batches: an unbroken run never lets the bus settle,
            # so the dispatch budget would judge the producer a cycle. Real
            # producers wait on I/O between emits.
            for start in range(0, events, batch):
                emit_batch(seed, start, min(start + batch, events))
                if start + batch < events:
                    await bus.drain()

        started = time.perf_counter()
        if threads:
            def thread_body(seed: int) -> None:
                # A thread has no await: it emits straight through while the
                # loop-side dispatcher drains concurrently. The intake is sized
                # to hold the whole run, so nothing is rejected; the drain after
                # the join covers whatever is still queued.
                for start in range(0, events, 512):
                    emit_batch(seed, start, min(start + 512, events))

            workers = [threading.Thread(target=thread_body, args=(i,)) for i in range(threads)]
            for worker in workers:
                worker.start()
            await anyio.to_thread.run_sync(lambda: [w.join(30) for w in workers])
        else:
            await produce(0)
        await bus.drain()
        elapsed = time.perf_counter() - started

    return elapsed, latencies


def report(name: str, total_emits: int, subscribers: int, elapsed: float, lat: list[float]) -> str:
    per_emit = total_emits / elapsed
    deliveries = total_emits * subscribers
    lat_sorted = sorted(lat) if lat else [0.0]
    p50 = statistics.median(lat_sorted) * 1e6
    p99 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.99))] * 1e6
    return (
        f"{name:<16} emit/s={per_emit:>9,.0f}  deliveries/s={deliveries / elapsed:>10,.0f}  "
        f"p50={p50:>7.1f}us  p99={p99:>8.1f}us"
    )


CASES = [
    ("emit_only", {"subscribers": 0}),
    ("one_lane", {"subscribers": 1}),
    ("one_lane_yield", {"subscribers": 1, "yield_per_event": True}),
    ("fanout_x8", {"subscribers": 8, "events": N // 4}),
    ("traces_x64", {"subscribers": 1, "traces": 64}),
    ("threads_x6", {"subscribers": 4, "threads": 6, "events": N // 8}),
]


async def main() -> None:
    # Rejection is not throughput: with the default capacity of 1024, a
    # benchmark measures BusOverflow speed, not delivery. run_case raises the
    # intake per case, wide enough to hold the whole run.
    print(f"events per producer = {N:,}\n")
    for name, kwargs in CASES:
        events = kwargs.pop("events", N)
        yield_per_event = kwargs.pop("yield_per_event", False)
        elapsed, lat = await run_case(
            handler=_yield if yield_per_event else _noop,
            events=events,
            **kwargs,
        )
        total_emits = events * kwargs.get("threads", 1)
        print(report(name, total_emits, kwargs.get("subscribers", 0), elapsed, lat), flush=True)
    print("\n(default intake capacity is 1024; each case above raises it via EventBus(capacity=...))")


if __name__ == "__main__":
    anyio.run(main, backend="trio")
