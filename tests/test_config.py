import pytest

from veritas.config import LineSpec, RunConfig, SceneConfig


def test_line_parse_roundtrip():
    line = LineSpec.parse("10, 20,30,40")
    assert (line.x1, line.y1, line.x2, line.y2) == (10, 20, 30, 40)


@pytest.mark.parametrize("raw", ["1,2,3", "a,b,c,d", "5,5,5,5"])
def test_line_parse_rejects_bad_input(raw):
    with pytest.raises(ValueError):
        LineSpec.parse(raw)


def test_run_config_rejects_non_vehicle_class():
    with pytest.raises(ValueError):
        RunConfig(classes=[0])  # person is not a vehicle


def test_scene_profiles_load(tmp_path):
    from pathlib import Path

    for profile in sorted(Path("scenes").glob("*.yaml")):
        scene = SceneConfig.load(profile)
        assert scene.name
        assert scene.line.in_label != scene.line.out_label
