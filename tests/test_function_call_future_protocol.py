import asyncio
import inspect
from collections.abc import Awaitable, Generator
from typing import Any

import pytest

from magentic.function_call import AsyncParallelFunctionCall, FunctionCall
from magentic.streaming import async_iter


def identity(value: object) -> object:
    return value


class FutureLike:
    """Non-subclass Future implementing asyncio's documented protocol."""

    _asyncio_future_blocking = False

    def __init__(self, future: asyncio.Future[Any]):
        self.future = future

    def __await__(self) -> Generator[Any, None, Any]:
        return self.future.__await__()

    def get_loop(self):
        return self.future.get_loop()

    def result(self):
        return self.future.result()

    def done(self):
        return self.future.done()

    def cancelled(self):
        return self.future.cancelled()

    def cancel(self, *args, **kwargs):
        return self.future.cancel(*args, **kwargs)

    def exception(self):
        return self.future.exception()

    def add_done_callback(self, callback, *, context=None):
        self.future.add_done_callback(lambda _: callback(self), context=context)


class GenericAwaitable:
    def __init__(self, future: asyncio.Future[Any]):
        self.future = future

    def __await__(self) -> Generator[Any, None, Any]:
        return self.future.__await__()


def wrap(future: asyncio.Future[Any], kind: str) -> Awaitable[Any]:
    if kind == "future_like":
        result = FutureLike(future)
        assert asyncio.isfuture(result)
        assert inspect.isawaitable(result)
        assert not isinstance(result, asyncio.Future)
        assert asyncio.ensure_future(result) is result
        return result
    if kind == "generic":
        return GenericAwaitable(future)
    return future


@pytest.mark.parametrize("kind", ["native", "future_like", "generic"])
@pytest.mark.parametrize("state", ["resolved", "pending", "exception", "cancelled"])
async def test_future_protocol_states(kind, state):
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    sentinel = object()
    if state == "resolved":
        future.set_result(sentinel)
    elif state == "pending":
        loop.call_soon(future.set_result, sentinel)
    elif state == "exception":
        future.set_exception(ValueError("tool failed"))
    else:
        future.cancel()
    value = wrap(future, kind)
    call = AsyncParallelFunctionCall(async_iter([FunctionCall(lambda: value)]))
    try:
        if state == "exception":
            with pytest.raises(ValueError, match="tool failed"):
                await call()
        elif state == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await call()
        else:
            result = await call()
            assert future.done()
            assert result[0] is sentinel
    finally:
        # Consume exceptions even on the intentionally failing baseline run.
        if future.done() and not future.cancelled():
            future.exception()
        await asyncio.sleep(0)


async def test_mixed_protocol_order_identity_and_concurrency():
    loop = asyncio.get_running_loop()
    first, second = loop.create_future(), loop.create_future()
    sync_value, async_value = object(), object()
    completion_order = []

    async def complete() -> int:
        second.set_result(2)
        completion_order.append(2)
        await asyncio.sleep(0)
        first.set_result(async_value)
        completion_order.append(1)
        return 3

    task = asyncio.create_task(complete())
    values = [sync_value, FutureLike(first), GenericAwaitable(second), task]
    calls = [FunctionCall(identity, value) for value in values]
    result = await AsyncParallelFunctionCall(async_iter(calls))()
    assert result == (sync_value, async_value, 2, 3)
    assert result[0] is sync_value
    assert result[1] is async_value
    assert completion_order == [2, 1]


async def test_duplicate_future_like_result():
    future = asyncio.get_running_loop().create_future()
    sentinel = object()
    future.set_result(sentinel)
    value = FutureLike(future)
    calls = [FunctionCall(identity, value), FunctionCall(identity, value)]
    result = await AsyncParallelFunctionCall(async_iter(calls))()
    assert result[0] is result[1] is sentinel


@pytest.mark.parametrize("kind", ["native", "future_like", "generic"])
async def test_caller_cancellation_propagates(kind):
    future = asyncio.get_running_loop().create_future()
    value = wrap(future, kind)
    call = AsyncParallelFunctionCall(async_iter([FunctionCall(lambda: value)]))
    task = asyncio.create_task(call())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert future.cancelled()
    finally:
        future.cancel()


class SyncMarkerData:
    _asyncio_future_blocking = False


class SyncFutureFacade:
    _asyncio_future_blocking = False

    def __init__(self, future: asyncio.Future[int]):
        self.future = future

    def get_loop(self):
        return self.future.get_loop()

    def done(self):
        return self.future.done()

    def result(self):
        return self.future.result()

    def cancelled(self):
        return self.future.cancelled()

    def exception(self):
        return self.future.exception()


@pytest.mark.parametrize("facade", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
async def test_non_awaitable_future_marker_preserves_sync_identity(facade, mixed):
    future: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    future.set_result(42)
    value = SyncFutureFacade(future) if facade else SyncMarkerData()
    assert asyncio.isfuture(value)
    assert not inspect.isawaitable(value)
    awaited = FutureLike(future)
    middle = awaited if mixed else 42
    calls = [FunctionCall(identity, item) for item in [value, middle, value]]
    result = await AsyncParallelFunctionCall(async_iter(calls))()
    assert result[0] is result[2] is value
    assert result[1] == 42


class SingleUseFutureLike(FutureLike):
    def __init__(self, future):
        super().__init__(future)
        self.await_count = 0

    def __await__(self):
        self.await_count += 1
        assert self.await_count == 1
        return super().__await__()


async def test_shared_future_like_is_awaited_once():
    future = asyncio.get_running_loop().create_future()
    future.set_result(42)
    value = SingleUseFutureLike(future)
    calls = [FunctionCall(identity, item) for item in [value, "sync", value]]
    assert await AsyncParallelFunctionCall(async_iter(calls))() == (42, "sync", 42)
    assert value.await_count == 1


async def test_cancellation_before_future_like_wrapper_starts():
    future = asyncio.get_running_loop().create_future()
    value = SingleUseFutureLike(future)

    def cancel_batch():
        current = asyncio.current_task()
        assert current is not None
        current.cancel()
        return value

    calls = [FunctionCall(cancel_batch), FunctionCall(identity, value)]
    task = asyncio.create_task(AsyncParallelFunctionCall(async_iter(calls))())
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert future.cancelled()
    finally:
        future.cancel()


class LegacyLoopFutureLike(FutureLike):
    def __init__(self, future):
        super().__init__(future)
        self._loop = future.get_loop()

    @property
    def get_loop(self):
        raise AttributeError


@pytest.mark.parametrize("different_loop", [False, True])
async def test_legacy_loop_attribute(different_loop):
    loop = asyncio.new_event_loop() if different_loop else asyncio.get_running_loop()
    future = loop.create_future()
    future.set_result(42)
    value = LegacyLoopFutureLike(future)
    call = AsyncParallelFunctionCall(async_iter([FunctionCall(identity, value)]))
    try:
        if different_loop:
            with pytest.raises(ValueError, match="different event loop"):
                await call()
        else:
            assert await call() == (42,)
    finally:
        if different_loop:
            loop.close()


class CleanupFutureLike(FutureLike):
    def __init__(self, future):
        super().__init__(future)
        self.cancel_messages = []
        self.cancel_requested = asyncio.Event()

    def cancel(self, msg=None):
        self.cancel_messages.append(msg)
        self.cancel_requested.set()
        return True


@pytest.mark.parametrize("slots", [1, 2])
async def test_shared_batch_cancellation_waits_for_cleanup_once(slots):
    future = asyncio.get_running_loop().create_future()
    value = CleanupFutureLike(future)
    cleanup_released = asyncio.Event()
    cleanup_finished = asyncio.Event()

    async def produce():
        await value.cancel_requested.wait()
        await cleanup_released.wait()
        cleanup_finished.set()
        future.cancel(msg=value.cancel_messages[-1])

    producer = asyncio.create_task(produce())
    calls = [FunctionCall(identity, value) for _ in range(slots)]
    batch = asyncio.create_task(AsyncParallelFunctionCall(async_iter(calls))())
    try:
        # Let the batch register its wait, then cancel a single time.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        batch.cancel("stop tool")
        await asyncio.wait_for(value.cancel_requested.wait(), timeout=1)
        assert value.cancel_messages == ["stop tool"]
        assert not batch.done()
        assert not cleanup_finished.is_set()
        cleanup_released.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(batch, timeout=1)
        assert cleanup_finished.is_set()
        assert producer.done()
    finally:
        producer.cancel()
        future.cancel()
        await asyncio.gather(producer, batch, return_exceptions=True)


class LazyFutureLike(FutureLike):
    def __init__(self, future, release):
        super().__init__(future)
        self.release = release
        self.postprocessing = asyncio.Event()
        self.finished = asyncio.Event()
        self.starts = 0

    def __await__(self):
        async def run():
            self.starts += 1
            assert self.starts == 1
            self.future.set_result(42)
            try:
                raw = await self.future
                self.postprocessing.set()
                await self.release.wait()
                return raw + 1
            finally:
                self.finished.set()

        return run().__await__()


@pytest.mark.parametrize("slots", [1, 2])
async def test_lazy_result_runs_once_and_is_not_returned_before_postprocessing(slots):
    loop = asyncio.get_running_loop()
    control = LazyFutureLike(loop.create_future(), asyncio.Event())
    control.release.set()
    assert await control == 43
    value = LazyFutureLike(loop.create_future(), asyncio.Event())
    calls = [FunctionCall(identity, value) for _ in range(slots)]
    batch = asyncio.create_task(AsyncParallelFunctionCall(async_iter(calls))())
    try:
        await asyncio.wait_for(value.postprocessing.wait(), timeout=1)
        assert value.future.done()
        assert not batch.done()
        value.release.set()
        assert await asyncio.wait_for(batch, timeout=1) == (43,) * slots
        assert value.starts == 1
        assert value.finished.is_set()
    finally:
        value.release.set()
        value.future.cancel()
        await asyncio.gather(batch, return_exceptions=True)


async def test_batch_can_cancel_postprocessing_after_source_completes():
    value = LazyFutureLike(asyncio.get_running_loop().create_future(), asyncio.Event())
    calls = [FunctionCall(identity, value), FunctionCall(identity, value)]
    batch = asyncio.create_task(AsyncParallelFunctionCall(async_iter(calls))())
    try:
        await asyncio.wait_for(value.postprocessing.wait(), timeout=1)
        assert value.future.result() == 42
        batch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(batch, timeout=1)
        assert value.finished.is_set()
    finally:
        value.release.set()
        value.future.cancel()
        await asyncio.gather(batch, return_exceptions=True)


@pytest.mark.parametrize("eager", [False, True])
async def test_early_batch_cancellation_does_not_start_lazy_operation(eager):
    loop = asyncio.get_running_loop()
    custom_factory = getattr(asyncio, "eager_task_factory", None)
    if eager and custom_factory is None:
        pytest.skip("Eager tasks require Python 3.12")
    value = LazyFutureLike(loop.create_future(), asyncio.Event())

    def cancel_batch():
        current = asyncio.current_task()
        assert current is not None
        current.cancel()
        return value

    calls = [FunctionCall(cancel_batch), FunctionCall(identity, value)]

    async def run_batch():
        previous_factory = loop.get_task_factory()
        if eager:
            loop.set_task_factory(custom_factory)
        try:
            return await AsyncParallelFunctionCall(async_iter(calls))()
        finally:
            loop.set_task_factory(previous_factory)

    batch = asyncio.create_task(run_batch())
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(batch, timeout=1)
        assert value.future.cancelled()
        assert value.starts == 0
    finally:
        value.release.set()
        value.future.cancel()
        await asyncio.gather(batch, return_exceptions=True)


async def test_early_cancel_waits_for_cleanup_without_starting_lazy_operation():
    class LazyCleanupFutureLike(CleanupFutureLike):
        starts = 0

        def __await__(self):
            self.starts += 1
            return super().__await__()

    future = asyncio.get_running_loop().create_future()
    value = LazyCleanupFutureLike(future)

    def cancel_batch():
        current = asyncio.current_task()
        assert current is not None
        current.cancel("stop before start")
        return value

    calls = [FunctionCall(cancel_batch), FunctionCall(identity, value)]
    batch = asyncio.create_task(AsyncParallelFunctionCall(async_iter(calls))())
    try:
        await asyncio.wait_for(value.cancel_requested.wait(), timeout=1)
        await asyncio.sleep(0)
        assert value.cancel_messages == ["stop before start"]
        assert value.starts == 0
        assert not batch.done()
        future.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(batch, timeout=1)
    finally:
        future.cancel()
        await asyncio.gather(batch, return_exceptions=True)
