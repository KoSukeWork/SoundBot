"""Bounded CPU preparation and feature transport for continuous indexing."""
import multiprocessing
import queue
import time
import os
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from core.audio_service import AudioService
from core.index_audio import prepare_index_audio, check_cancel, IndexWorkCancelled
from core.index_features import FeatureSpec, window_features
import numpy as np

_cancel = _features = _spec = _spool_limit = None


def _timed_features(samples, spec):
    start = time.perf_counter()
    value = window_features(samples, spec)
    return value, time.perf_counter() - start


def _mel_windows(windows, cancel, spec):
    count = max(1, min(2, int(os.getenv('SOUNDBOT_FEATURE_THREADS', '2'))))
    if count == 1:
        for samples in windows:
            check_cancel(cancel)
            yield _timed_features(samples, spec)
        return
    with ThreadPoolExecutor(max_workers=count) as executor:
        pending = deque()
        for _ in range(count):
            samples = next(windows, None)
            if samples is not None:
                pending.append(executor.submit(_timed_features, samples, spec))
        while pending:
            check_cancel(cancel)
            result = pending.popleft().result()
            samples = next(windows, None)
            if samples is not None:
                pending.append(executor.submit(_timed_features, samples, spec))
            yield result


def _initialize(cancel, features, spec, spool_limit):
    global _cancel, _features, _spec, _spool_limit
    maximum, size, hop, window, filters, shape = spec
    spec = FeatureSpec(maximum, size, hop, np.frombuffer(window, dtype=np.float64),
                       np.frombuffer(filters, dtype=np.float64).reshape(shape))
    _cancel, _features, _spec, _spool_limit = cancel, features, spec, spool_limit


def _prepare(file_id, path, work_dir, rate, audio, waveform, need_metadata, resources=None):
    from core.audio_metadata import probe_metadata
    cancel, transport, spec, spool_limit = resources or (_cancel, _features, _spec, _spool_limit)
    service = AudioService(waveform_work_dir=work_dir)
    result = dict(metadata=None, waveform=None, windows=0, decode_error=None,
                  feature_error=None, cancelled=False, decode_seconds=0., mel_seconds=0.)
    prepared = windows = features_iter = None
    def metadata_ready(value):
        result['metadata'] = value
    try:
        check_cancel(cancel)
        start = time.perf_counter()
        if audio or waveform:
            prepared = prepare_index_audio(service, path, rate, waveform=waveform,
                cancel=cancel, need_metadata=need_metadata, max_spool_bytes=spool_limit,
                on_metadata=metadata_ready)
            result['waveform'] = prepared.waveform
        else:
            if need_metadata:
                result['metadata'] = probe_metadata(service, path)
        result['decode_seconds'] = time.perf_counter() - start
    except IndexWorkCancelled:
        result['cancelled'] = True
    except Exception as exc:
        result['decode_error'] = exc
    try:
        if prepared is not None and audio:
            windows = prepared.windows(spec.max_samples, cancel)
            features_iter = _mel_windows(windows, cancel, spec)
            for features, elapsed in features_iter:
                check_cancel(cancel)
                result['mel_seconds'] += elapsed
                while True:
                    check_cancel(cancel)
                    try:
                        transport.put((file_id, result['windows'], features), timeout=.05)
                        break
                    except queue.Full:
                        continue
                result['windows'] += 1
    except IndexWorkCancelled:
        result['cancelled'] = True
    except Exception as exc:
        result['feature_error'] = exc
    finally:
        if features_iter is not None:
            features_iter.close()
        if windows is not None:
            windows.close()
        if prepared is not None:
            prepared.close()
    return result


class FeatureReceiver:
    """Drain IPC during inference, with bounded local storage and joined exit."""
    def __init__(self, source, cancel, capacity=64):
        self.source, self.cancel = source, cancel
        self.buffer = queue.Queue(maxsize=capacity)
        self.done = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._receive, name='index-feature-receive')
        self.thread.start()

    def _receive(self):
        while not self.done.is_set():
            try:
                entry = self.source.get(timeout=.05)
            except queue.Empty:
                continue
            except Exception as exc:
                self.error = exc
                # A malformed message must fail the consumer, but keep draining
                # subsequent messages so the workers' feeders can still exit.
                self.done.wait(.02)
                continue
            # After cancellation/error keep draining IPC until workers join.
            while self.error is None and not self.cancel.is_set() and not self.done.is_set():
                try:
                    self.buffer.put(entry, timeout=.02)
                    break
                except queue.Full:
                    pass

    def read_batch(self, size):
        if self.error is not None:
            raise RuntimeError('Feature receiver failed') from self.error
        if self.cancel.is_set():
            return []
        try:
            first = self.buffer.get(timeout=.05)
        except queue.Empty:
            return []
        result = [first]
        # A 4ms ceiling avoids excessive one-window forwards on bursty input;
        # unlike the old 40ms IPC wait, reception continues during inference.
        deadline = time.monotonic() + .004
        while len(result) < size:
            try:
                result.append(self.buffer.get(timeout=max(0., deadline - time.monotonic())))
            except queue.Empty:
                break
        return result

    def close(self):
        self.done.set()
        self.thread.join()
        while not self.buffer.empty():
            self.buffer.get_nowait()


class FeaturePool:
    """At most workers source reads and 32 feature windows in transport.

    Only the initializer receives arrays describing the feature extractor, not
    the model or tokenizer. A job's workers are drained before claims restore.
    """
    def __init__(self, workers, spec, *, spool_limit=None):
        self.stats = {'decode_seconds': 0., 'mel_seconds': 0., 'windows': 0}
        self.thread_resources = None
        if os.name == 'nt':
            # Windows spawned workers can stall when hosted by a windowless
            # Electron child. PyAV and NumPy release the GIL during preparation.
            self.cancel = threading.Event()
            self.features = queue.Queue(maxsize=32)
            self.thread_resources = (self.cancel, self.features, spec, spool_limit)
            self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='index-decode')
            self.receiver = FeatureReceiver(self.features, self.cancel)
            return
        context = multiprocessing.get_context('spawn')
        self.cancel = context.Event()
        self.features = context.Queue(maxsize=32)
        # Large NumPy initializer arguments make Windows spawn wait for each
        # child to import NumPy before its pipe can accept the next pickle.
        # Shared read-only arrays avoid serializing those four cold starts.
        shared_spec = (spec.max_samples, spec.size, spec.hop,
                       context.RawArray('d', spec.window.reshape(-1)),
                       context.RawArray('d', spec.filters.reshape(-1)), spec.filters.shape)
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=context,
            initializer=_initialize, initargs=(self.cancel, self.features, shared_spec, spool_limit))
        self.receiver = FeatureReceiver(self.features, self.cancel)

    def submit(self, file_id, path, service, rate, *, audio, waveform, need_metadata):
        check_cancel(self.cancel)
        return self.pool.submit(_prepare, file_id, path, str(service.waveform_work_dir),
                                rate, audio, waveform, need_metadata, self.thread_resources)

    def read_batch(self, size):
        return self.receiver.read_batch(size)

    def close(self):
        self.cancel.set()
        # The receiver keeps draining while joining, including after the GPU
        # consumer stops. A full multiprocessing pipe must not block its feeder.
        try:
            self.pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self.receiver.close()
            if self.thread_resources is None:
                self.features.close()
                self.features.join_thread()
