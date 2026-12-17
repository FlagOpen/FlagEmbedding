import pytest

from FlagEmbedding.abc.inference import AbsEmbedder


def test_get_target_devices_single_string():
    assert AbsEmbedder.get_target_devices("cpu") == ["cpu"]


def test_get_target_devices_str_list():
    assert AbsEmbedder.get_target_devices(["cuda:0", "cuda:1"]) == ["cuda:0", "cuda:1"]


def test_get_target_devices_int_list():
    devices = AbsEmbedder.get_target_devices([0, 1])
    assert len(devices) == 2
    assert devices[0].endswith(":0")
    assert devices[1].endswith(":1")


def test_get_target_devices_empty_list_raises_value_error():
    with pytest.raises(ValueError):
        AbsEmbedder.get_target_devices([])


@pytest.mark.parametrize("devices", [["cuda:0", 0], [0, "cuda:0"]])
def test_get_target_devices_mixed_list_raises_value_error(devices):
    with pytest.raises(ValueError):
        AbsEmbedder.get_target_devices(devices)


def test_get_target_devices_invalid_type_raises_value_error():
    with pytest.raises(ValueError):
        AbsEmbedder.get_target_devices(1.5)
