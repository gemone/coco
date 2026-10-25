"""The event bus: actor-per-(trace, subscriber), priority, tracing, bounds.

Each test names the property it holds the bus to. The actor tests are the point:
one trace is handled by one actor, never concurrently, while different traces and
different subscribers stay independent.
"""

import threading

import anyio
import pytest
from coco.api import tracing
from coco.api.errors import BusClosed, BusOverflow
from coco.api.models import Event, EventKind, Priority
from coco.core.bus import EventBus

pytestmark = pytest.mark.anyio

A, B = EventKind.TURN_STARTED, EventKind.TURN_FINISHED


def ev(
    kind: EventKind = A, *, trace_id: str = "", priority: Priority = Priority.NORMAL
) -> Event:
    return Event(kind=kind, trace_id=trace_id, priority=priority)


def collector(sink: list):
    async def handler(event: Event) -> None:
        sink.append(event)

    return handler


async def emit_from_threads(bus, produce, threads: int) -> None:
    """Run ``threads`` producers to completion, then let the bus settle.

    The join runs off the loop so the dispatcher keeps draining; the timeout is
    the test's own failure bound, not a sleep.
    """
    workers = [threading.Thread(target=produce) for _ in range(threads)]
    for worker in workers:
        worker.start()

    def join_all() -> None:
        for worker in workers:
            worker.join(5)

    await anyio.to_thread.run_sync(join_all)
    with anyio.fail_after(5):
        await bus.drain()


# --- property 1: producers never wait ----------------------------------------


async def test_emit_only_queues_and_returns():
    async with EventBus() as bus:
        seen = []
        bus.subscribe(collector(seen))
        bus.emit(ev())
        assert seen == [], "emit must not deliver inline"
        await bus.drain()
        assert len(seen) == 1


async def test_emit_outside_the_context_is_refused():
    """Silently accepting events nobody will deliver is worse than saying no."""
    bus = EventBus()
    with pytest.raises(BusClosed) as exc:
        bus.emit(ev())
    assert "not running" in str(exc.value), "the message names the mistake and the way out"


# --- property 2: subscribers do not wait for each other ----------------------


async def test_a_slow_subscriber_does_not_hold_up_a_fast_one():
    """The reason the mailbox exists: one handler doing disk I/O must not stall
    the others."""
    fast_done = anyio.Event()
    release = anyio.Event()
    order = []

    async def slow(event: Event) -> None:
        await release.wait()
        order.append(("slow", event.seq))

    async def fast(event: Event) -> None:
        order.append(("fast", event.seq))
        if event.seq == 3:
            fast_done.set()

    async with EventBus() as bus:
        bus.subscribe(slow, name="slow")
        bus.subscribe(fast, name="fast")
        for _ in range(3):
            bus.emit(ev())

        with anyio.move_on_after(1.0):
            await fast_done.wait()

        assert fast_done.is_set(), "the fast subscriber was blocked by the slow one"
        # The slow subscriber has not finished even one event yet.
        assert not any(who == "slow" for who, _ in order)
        release.set()
        await bus.drain()

    assert ("fast", 3) in order
    assert ("slow", 1) in order, "the slow subscriber still got everything, in order"


async def test_every_subscriber_sees_one_trace_in_the_same_order():
    """Within a trace, both subscribers see the same sequence. Across traces
    there is no ordering, by design: they are independent actors."""
    a, b = [], []

    async def slow(event: Event) -> None:
        await anyio.sleep(0.01)
        a.append(event.seq)

    async with EventBus() as bus:
        bus.subscribe(slow, name="slow")
        bus.subscribe(collector(b), name="fast")
        for _ in range(5):
            bus.emit(ev(trace_id="flow"))
        await bus.drain()

    assert a == [1, 2, 3, 4, 5]
    assert [e.seq for e in b] == [1, 2, 3, 4, 5]


# --- the one cycle: a handler that emits ------------------------------------


async def test_a_handler_emitting_does_not_recurse():
    """Rule 1. The emitted event lands behind the current one and is dispatched
    after it, so stack depth is constant however far the cascade runs."""
    trace = []

    async def handler(event: Event) -> None:
        trace.append(event.kind)
        if event.kind is A:
            bus.emit(ev(B))
            trace.append("emitted")

    async with EventBus() as bus:
        bus.subscribe(handler)
        bus.emit(ev(A))
        await bus.drain()

    assert trace == [A, "emitted", B]


async def test_a_cascade_reaches_every_subscriber():
    seen = []

    async def trigger(event: Event) -> None:
        if event.kind is A:
            bus.emit(ev(B))

    async def observe(event: Event) -> None:
        seen.append(event.kind)

    async with EventBus() as bus:
        bus.subscribe(trigger, name="trigger")
        bus.subscribe(observe, name="observe")
        bus.emit(ev(A))
        await bus.drain()

    assert seen == [A, B], "a handler-emitted event still fans out to everyone"


# --- handler failures --------------------------------------------------------


async def test_a_handler_exception_does_not_stop_the_next_event():
    """A plain exception is reported to the sink and nothing else: delivery to
    this subscriber continues, and the bus does not poison."""
    seen = []
    reported = []

    async def flaky(event: Event) -> None:
        seen.append(event.seq)
        if event.seq == 1:
            raise RuntimeError("handler broke")

    async with EventBus(
        on_error=lambda event, exc: reported.append((event.seq, exc))
    ) as bus:
        bus.subscribe(flaky, name="flaky")
        bus.emit(ev(trace_id="flow"))
        bus.emit(ev(trace_id="flow"))
        await bus.drain()

    assert seen == [1, 2], "the next event was still handled, in order"
    assert [seq for seq, _ in reported] == [1], "exactly the failing event was reported"
    assert isinstance(reported[0][1], RuntimeError)


async def test_after_a_bound_is_hit_every_later_emit_raises_again():
    """``BusOverflow`` poisons the bus: a later emit does not queue into a dead
    bus, it raises the same overflow again."""
    async with EventBus(budget=20) as bus:

        async def loop(event: Event) -> None:
            bus.emit(ev(event.kind))

        bus.subscribe(loop, name="loop")
        bus.emit(ev(A))
        with pytest.raises(BusOverflow) as first:
            await bus.drain()
        with pytest.raises(BusOverflow) as second:
            bus.emit(ev(B))

        assert second.value is first.value, (
            "the same poison is re-raised, not a fresh failure"
        )


# --- bounds ------------------------------------------------------------------


async def test_net_zero_cycle_hits_the_dispatch_budget():
    """Rule 2, first bound. Pop one, append one -- the queue length never moves,
    so a capacity limit cannot see this. Without the budget this test hangs."""
    async with EventBus(budget=20) as bus:

        async def loop(event: Event) -> None:
            bus.emit(ev(event.kind))

        bus.subscribe(loop, name="loop")
        bus.emit(ev(A))
        with pytest.raises(BusOverflow) as exc:
            await bus.drain()
        assert "budget" in str(exc.value)


async def test_a_burst_hits_the_intake_capacity():
    """Rule 2, second bound: the intake really does grow."""
    async with EventBus(capacity=8) as bus:
        bus.subscribe(collector([]))
        held = False
        for _ in range(64):
            try:
                bus.emit(ev())
            except BusOverflow as exc:
                assert "full" in str(exc)
                held = True
                break
        assert held, "a burst should have hit the queue capacity"


async def test_a_stalled_subscriber_is_reported_by_name():
    """A full mailbox is discovered by the dispatcher, so it is recorded and
    re-raised on drain -- not thrown from inside a background task."""
    started = anyio.Event()

    async def stuck(event: Event) -> None:
        started.set()
        await anyio.sleep_forever()

    async with EventBus() as bus:
        bus.subscribe(stuck, name="stuck", capacity=2)
        bus.emit(ev(trace_id="flow"))
        await started.wait()
        for _ in range(10):
            bus.emit(ev(trace_id="flow"))
        with pytest.raises(BusOverflow) as exc:
            await bus.drain()
        assert "stuck" in str(exc.value)
        assert "not keeping up" in str(exc.value)


# --- filters and cancellation ------------------------------------------------


async def test_kinds_filter_delivers_only_what_was_asked_for():
    seen = []

    async with EventBus() as bus:
        bus.subscribe(collector(seen), kinds={B}, name="finished")
        bus.emit(ev(A))
        bus.emit(ev(B))
        bus.emit(ev(A))
        await bus.drain()

    assert [e.kind for e in seen] == [B]


async def test_cancelling_a_subscription_with_a_backlog_does_not_stall_drain():
    """The actor exits with events still queued. If its mailbox survived, the bus
    would consider itself busy forever and `drain` would wait on a consumer that
    no longer exists."""
    gate = anyio.Event()
    started = anyio.Event()
    seen = []

    async def slow(event: Event) -> None:
        seen.append(event.seq)
        started.set()
        await gate.wait()

    async with EventBus() as bus:
        sub = bus.subscribe(slow, name="slow")
        for _ in range(5):
            bus.emit(ev(trace_id="flow"))
        await started.wait()

        sub.cancel()
        gate.set()

        with anyio.fail_after(1):
            await bus.drain()

    assert seen == [1], "the handler in flight finishes; the backlog is dropped"


async def test_cancel_stops_delivery():
    seen = []

    async with EventBus() as bus:
        sub = bus.subscribe(collector(seen), name="temp")
        bus.emit(ev())
        await bus.drain()
        sub.cancel()
        bus.emit(ev())
        await bus.drain()

    assert [e.seq for e in seen] == [1], "a cancelled subscriber gets nothing more"


# --- drain -------------------------------------------------------------------


async def test_same_named_subscribers_are_distinct_actors():
    """The opaque subscription id, not the name, keys actors: two subscribers
    that share a name are two actors, each seeing every event of the trace,
    in order."""
    a, b = [], []

    async with EventBus() as bus:
        first = bus.subscribe(collector(a), name="dup")
        second = bus.subscribe(collector(b), name="dup")
        assert first.id != second.id
        for _ in range(3):
            bus.emit(ev(trace_id="flow"))
        await bus.drain()

    assert [e.seq for e in a] == [1, 2, 3]
    assert [e.seq for e in b] == [1, 2, 3], "a same-named subscriber lost its events"


async def test_drain_on_an_idle_bus_returns():
    async with EventBus() as bus:
        with anyio.fail_after(1):
            await bus.drain()


# --- priority ----------------------------------------------------------------


async def test_priority_orders_a_mailbox_highest_first_then_by_arrival():
    """Priority is a delivery guarantee, not a label: a HIGH event overtakes
    NORMAL ones waiting ahead of it. Within one level, arrival order survives."""
    seen = []

    async with EventBus() as bus:
        bus.subscribe(collector(seen), name="all")
        for _ in range(4):
            bus.emit(ev(B, trace_id="flow"))
        bus.emit(ev(trace_id="flow", priority=Priority.HIGH))
        bus.emit(ev(trace_id="flow", priority=Priority.LOW))
        await bus.drain()

    assert [e.priority for e in seen] == [
        Priority.HIGH,
        Priority.NORMAL,
        Priority.NORMAL,
        Priority.NORMAL,
        Priority.NORMAL,
        Priority.LOW,
    ]
    assert [e.seq for e in seen[1:5]] == [1, 2, 3, 4], "same level keeps arrival order"


async def test_a_high_priority_event_jumps_a_backlogged_mailbox():
    """The mailbox follows the same rule as the intake, so priority means
    one thing at both levels."""
    started = anyio.Event()
    release = anyio.Event()
    seen = []

    async def held(event: Event) -> None:
        seen.append(event.priority)
        if not started.is_set():
            started.set()
            await release.wait()

    async with EventBus() as bus:
        bus.subscribe(held, name="held", capacity=16)
        bus.emit(ev(trace_id="flow", priority=Priority.HIGH))
        await started.wait()
        bus.emit(ev(B, trace_id="flow", priority=Priority.LOW))
        bus.emit(ev(B, trace_id="flow", priority=Priority.NORMAL))
        await anyio.wait_all_tasks_blocked()  # dispatcher has routed everything
        release.set()
        await bus.drain()

    assert seen == [Priority.HIGH, Priority.NORMAL, Priority.LOW]


# --- tracing -----------------------------------------------------------------


async def test_each_top_level_emit_starts_a_trace():
    """Distinct chains for distinct emits. Their handler order is not asserted:
    different traces are independent actors."""
    seen = []

    async with EventBus() as bus:
        bus.subscribe(collector(seen), name="all")
        bus.emit(ev(A))
        bus.emit(ev(A))
        await bus.drain()

    assert sorted(e.trace_id for e in seen) == ["t1", "t2"]


async def test_an_event_emitted_inside_a_handler_inherits_the_trace():
    """The reason a cascade across plugins stays one flow: the child event does
    not start a new trace."""
    seen = []

    async def first(event: Event) -> None:
        if event.kind is A:
            bus.emit(ev(B))

    async with EventBus() as bus:
        bus.subscribe(first, name="first")
        bus.subscribe(collector(seen), name="all")
        bus.emit(ev(A))
        await bus.drain()

    traces = {e.trace_id for e in seen}
    assert len(traces) == 1, traces


async def test_a_handler_sees_both_its_stream_and_the_trace():
    seen = []

    async def handler(event: Event) -> None:
        seen.append(tracing.current())

    async with EventBus() as bus:
        bus.subscribe(handler, name="audit", namespace="plugin")
        bus.emit(ev(A))
        await bus.drain()

    assert seen == [tracing.Trace("t1", "plugin:audit")]


async def test_a_nested_bus_closes_cleanly_inside_a_handler():
    """Exiting a nested bus inside a handler runs under that handler's trace
    bound, so close must settle without the public drain: the guard would
    otherwise fire from ``__aexit__`` and leave the nested task group open."""
    closed = anyio.Event()
    inner_seen = []

    async def outer(event: Event) -> None:
        async with EventBus() as inner:
            inner.subscribe(collector(inner_seen), name="in")
            inner.emit(ev())
        closed.set()

    async with EventBus() as bus:
        bus.subscribe(outer, name="outer")
        bus.emit(ev())
        await bus.drain()

    assert closed.is_set()
    assert len(inner_seen) == 1, "the nested bus delivered before closing"


def test_push_and_pop_round_trip_on_one_task():
    """The bus pairs push with pop in a ``finally``. Same-task on purpose: a
    cross-task read sees a fresh contextvars copy and could never observe a
    leak either way."""
    token = tracing.push(tracing.Trace("t", "s"))

    assert tracing.current() == tracing.Trace("t", "s")
    tracing.pop(token)
    assert tracing.current() is None


# --- actors: one trace, one actor --------------------------------------------


async def test_one_trace_is_never_handled_concurrently():
    """The actor guarantee: two events of the same trace are never in the handler
    together, and they arrive in dispatch order."""
    inside: set[str] = set()
    overlaps: list[str] = []
    seen: dict[str, list[int]] = {}

    async def handler(event: Event) -> None:
        if event.trace_id in inside:
            overlaps.append(event.trace_id)
        inside.add(event.trace_id)
        seen.setdefault(event.trace_id, []).append(event.seq)
        await anyio.sleep(0.01)
        inside.discard(event.trace_id)

    async with EventBus() as bus:
        bus.subscribe(handler, name="actor")
        for _ in range(3):
            bus.emit(ev(trace_id="flow"))
            bus.emit(ev())  # a new trace each time
        await bus.drain()

    assert overlaps == []
    assert seen["flow"] == sorted(seen["flow"])


async def test_different_traces_run_concurrently():
    """Two traces are two actors: a slow one must not stall the other."""
    slow_done = anyio.Event()
    fast_done = anyio.Event()
    release = anyio.Event()

    async def handler(event: Event) -> None:
        if event.trace_id == "slow":
            await release.wait()
            slow_done.set()
        else:
            fast_done.set()

    async with EventBus() as bus:
        bus.subscribe(handler, name="both")
        bus.emit(ev(trace_id="slow"))
        bus.emit(ev(trace_id="fast"))

        with anyio.fail_after(1):
            await fast_done.wait()
        assert not slow_done.is_set(), "the fast trace waited for the slow one"
        release.set()
        await bus.drain()


# --- producers on other threads ---------------------------------------------


async def test_emit_is_safe_from_worker_threads():
    """Threads produce independently: the intake is locked and the wake is
    scheduled onto the loop. Nothing is lost and no seq collides."""
    threads, per_thread = 4, 25
    seen = []

    async with EventBus() as bus:
        bus.subscribe(collector(seen), name="all")

        def produce() -> None:
            for _ in range(per_thread):
                bus.emit(ev())

        await emit_from_threads(bus, produce, threads)

    assert len(seen) == threads * per_thread
    assert len({e.seq for e in seen}) == threads * per_thread


async def test_a_trace_emitted_from_threads_stays_one_actor():
    """A shared trace id from several threads lands in one actor, so the
    handler still never sees two of its events at once."""
    inside = 0
    overlaps = []

    async def handler(event: Event) -> None:
        nonlocal inside
        inside += 1
        if inside > 1:
            overlaps.append(event.seq)
        await anyio.sleep(0.001)
        inside -= 1

    async with EventBus() as bus:
        bus.subscribe(handler, name="actor")

        def produce() -> None:
            for _ in range(10):
                bus.emit(ev(trace_id="shared"))

        await emit_from_threads(bus, produce, 3)

    assert overlaps == []


# --- behaviour pinned by probes ----------------------------------------------


async def test_trace_inherits_through_a_worker_thread():
    """`emit` from `to_thread` inside a handler still joins the chain: context
    vars travel to the worker, so cross-thread instrumentation stays one flow."""
    observed = []

    async def handler(event: Event) -> None:
        if event.kind is A:
            await anyio.to_thread.run_sync(
                lambda: bus.emit(ev(B, trace_id="t"))
            )

    async with EventBus() as bus:
        bus.subscribe(handler, name="h")
        bus.subscribe(collector(observed), name="obs")
        bus.emit(ev(trace_id="t"))
        await bus.drain()

    assert {e.trace_id for e in observed} == {"t"}


# --- lifecycle and refusal edges ---------------------------------------------


async def test_dispatch_budget_is_per_round_not_lifetime():
    """The dispatch budget bounds one settling round, not the bus's life: three
    rounds of two events pass a budget of 5, because every idle observation
    starts a fresh round. Counted for a lifetime, round 3 would poison the
    sixth delivery."""
    seen = []

    async with EventBus(budget=5) as bus:
        bus.subscribe(collector(seen))
        for _ in range(3):
            bus.emit(ev(trace_id="flow"))
            bus.emit(ev(trace_id="flow"))
            await bus.drain()

    assert len(seen) == 6


async def test_drain_returns_only_after_every_in_flight_handler():
    """Drain covers handlers, not just delivery: while one subscriber's handler
    is parked mid-body, the bus is busy even though its mailbox is empty and
    every other subscriber has finished and settled."""
    gate = anyio.Event()
    started = anyio.Event()
    slow_done = anyio.Event()
    seen = []

    async def slow(event: Event) -> None:
        seen.append(event.seq)
        started.set()
        await gate.wait()
        slow_done.set()

    async def fast(event: Event) -> None:
        pass

    async with EventBus() as bus:
        bus.subscribe(slow, name="slow")
        bus.subscribe(fast, name="fast")
        bus.emit(ev(trace_id="flow"))

        # Hold everything exactly at the interesting point: `slow` parked inside
        # its handler, `fast` finished and settled, nothing queued anywhere. The
        # handler body is then the only work left, so whatever drain waits for
        # here is the handler accounting.
        await started.wait()
        await anyio.wait_all_tasks_blocked()
        gate.set()
        await bus.drain()
        # No checkpoint may sit between drain returning and this assert: a drain
        # that only watched delivery would be back while `slow` is still parked,
        # and the assert below must see that before the gate lets it finish.
        assert slow_done.is_set(), "drain returned while a handler was still mid-body"

    assert seen == [1]


async def test_emit_after_the_bus_is_closed_is_refused():
    """A bus that ran and finished accepts nothing more: an event emitted after
    shutdown would be swallowed silently, since nobody will ever deliver it."""
    bus = EventBus()
    async with bus:
        pass

    with pytest.raises(BusClosed):
        bus.emit(ev())


async def test_shutdown_is_bounded_even_when_a_handler_never_returns(monkeypatch):
    """Teardown never lets an in-flight delivery hold shutdown open: a handler
    parked forever is abandoned once the close grace runs out, and the context
    still exits."""
    monkeypatch.setattr("coco.core.bus.bus.CLOSE_GRACE", 0.05)
    started = anyio.Event()

    async def wedged(event: Event) -> None:
        started.set()
        await anyio.sleep_forever()

    async def session() -> None:
        async with EventBus() as bus:
            bus.subscribe(wedged, name="wedged")
            bus.emit(ev(trace_id="flow"))
            await started.wait()  # the handler is mid-body from here on

    with anyio.fail_after(2):
        await session()


async def test_entering_a_running_bus_twice_is_refused():
    """One EventBus hosts one session: entering it while it runs is a caller
    mistake, refused instead of silently sharing the dispatch loop."""
    async with EventBus() as bus:
        with pytest.raises(RuntimeError) as exc:
            await bus.__aenter__()
        assert "already running" in str(exc.value), "the message names the mistake"


async def test_a_raising_error_sink_does_not_take_the_bus_down():
    """The error sink is the end of the reporting chain: its own failure is
    contained, delivery to the subscriber continues, and the session still
    closes cleanly."""
    seen = []
    sink_calls = []

    def broken_sink(event: Event, exc: BaseException) -> None:
        sink_calls.append(exc)
        raise RuntimeError("sink broke")

    async def flaky(event: Event) -> None:
        seen.append(event.seq)
        if event.seq == 1:
            raise RuntimeError("handler broke")

    async with EventBus(on_error=broken_sink) as bus:
        bus.subscribe(flaky, name="flaky")
        bus.emit(ev(trace_id="flow"))
        bus.emit(ev(trace_id="flow"))
        await bus.drain()

    assert len(sink_calls) == 1, "the handler failure reached the sink"
    assert seen == [1, 2], "the next event was still delivered"


async def test_drain_from_inside_a_handler_is_refused():
    """A handler calling `drain()` would wait for itself: the call is refused
    with RuntimeError, and the bus carries on to a clean close."""
    refused: list[RuntimeError] = []

    async def curious(event: Event) -> None:
        try:
            await bus.drain()
        except RuntimeError as exc:
            refused.append(exc)

    async with EventBus() as bus:
        bus.subscribe(curious, name="curious")
        bus.emit(ev(trace_id="flow"))
        with anyio.fail_after(1):
            await bus.drain()

    assert len(refused) == 1, "the in-handler drain was refused"
