from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITOR = (ROOT / "static/js/galleryEditor.js").read_text(encoding="utf-8")
RETAINED = (ROOT / "static/js/editor/retained-effects.js").read_text(encoding="utf-8")


def test_drop_shadow_dialog_selects_a_direction_and_distance():
    # Drop shadows are stored as x/y offsets, but the dialog has to expose a
    # direction: convert at the boundary instead of asking for H/V pixels.
    assert "function _shadowAngleDistance(params = {}) {" in RETAINED
    assert "function _shadowOffsets(values = {}) {" in RETAINED
    assert "angle: Math.round((Math.atan2(-y, x) * 180) / Math.PI)," in RETAINED
    assert "x: Math.round(Math.cos(radians) * distance)," in RETAINED
    assert "y: Math.round(-Math.sin(radians) * distance)," in RETAINED
    assert "{\n                  key: 'distance',\n                  label: 'Distance',\n                  min: 0,\n                  max: 200,\n                  step: 1,\n                  value: _shadowAngleDistance" in RETAINED
    assert "{\n                  key: 'angle',\n                  label: 'Direction',\n                  min: -180,\n                  max: 180,\n                  step: 1,\n                  value: _shadowAngleDistance" in RETAINED
    assert "{ key: 'x', label: 'Horizontal'" not in EDITOR + RETAINED
    assert "{ key: 'y', label: 'Vertical'" not in EDITOR + RETAINED
    # Both the add and the edit dialogs turn the values back into offsets.
    assert (EDITOR + RETAINED).count("..._shadowOffsets(values)") == 2
    assert (EDITOR + RETAINED).count("..._shadowOffsets(result)") == 2
    # Soft-shadow presets kept their metre; the preset loop migrates them.
    assert "{ ...preset.params, ..._shadowAngleDistance(preset.params) }" in RETAINED
