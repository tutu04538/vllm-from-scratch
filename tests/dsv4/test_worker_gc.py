"""A DSV4 worker must release only the process-wide freeze it owns."""

from unittest.mock import Mock

from minivllm.engine import deepseek_v4


def test_overlapping_engines_share_one_freeze(monkeypatch):
    gc = Mock()
    gc.get_freeze_count.return_value = 0
    monkeypatch.setattr(deepseek_v4, "gc", gc)
    heap = deepseek_v4._WorkerGC()
    heap.acquire()
    heap.acquire()
    gc.collect.assert_called_once_with()
    gc.freeze.assert_called_once_with()
    heap.release()
    gc.unfreeze.assert_not_called()
    heap.release()
    gc.unfreeze.assert_called_once_with()


def test_existing_external_freeze_is_preserved(monkeypatch):
    gc = Mock()
    gc.get_freeze_count.return_value = 1
    monkeypatch.setattr(deepseek_v4, "gc", gc)
    heap = deepseek_v4._WorkerGC()
    heap.acquire()
    heap.release()
    gc.freeze.assert_not_called()
    gc.unfreeze.assert_not_called()
