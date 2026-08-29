from PIL import Image

from faultai.utils import (
    build_defect_prompt,
    build_fault_prompt,
    draw_bbox,
    is_defect,
    select_target,
    translate_fault,
)


def test_translate_fault_known():
    assert translate_fault("bird nest") == "Bird Nest"
    assert translate_fault("bird_nest") == "Bird Nest"
    assert translate_fault("broken insulator") == "Broken Insulator"
    assert translate_fault("flashover damage") == "Flashover Damage"
    assert translate_fault("lashover damage") == "Flashover Damage"


def test_translate_fault_unknown():
    assert translate_fault("truck") == "truck"


def test_translate_fault_case_insensitive():
    assert translate_fault("BIRD NEST") == "Bird Nest"


def test_is_defect():
    assert is_defect("bird nest")
    assert is_defect("broken insulator")
    assert not is_defect("truck")
    assert not is_defect("railpole")
    assert not is_defect("insulator")


def test_select_target_prefers_bird_nest():
    detections = [
        {"fault_type": "broken insulator", "confidence": 0.8},
        {"fault_type": "bird nest", "confidence": 0.6},
    ]
    assert select_target(detections)["fault_type"] == "bird nest"


def test_select_target_returns_max_confidence():
    detections = [
        {"fault_type": "broken insulator", "confidence": 0.8},
        {"fault_type": "railpole", "confidence": 0.6},
    ]
    assert select_target(detections)["confidence"] == 0.8


def test_build_defect_prompt_contains_expected_sections():
    result = {"fault_type_cn": "Broken Insulator", "confidence": 0.95}
    prompt = build_defect_prompt(result, ["expert note"])
    assert "Broken Insulator" in prompt
    assert "expert note" in prompt
    assert "Maintenance recommendation" in prompt
    assert "Risk level" in prompt


def test_build_fault_prompt():
    result = {"fault_type": "broken insulator", "confidence": 0.9}
    prompt = build_fault_prompt(result)
    assert "broken insulator" in prompt
    assert "cannot determine" in prompt


def test_draw_bbox_returns_image():
    image = Image.new("RGB", (100, 100), "white")
    detections = [
        {"fault_type_cn": "Broken Insulator", "confidence": 0.9, "bbox": [10, 10, 50, 50]}
    ]
    assert draw_bbox(image, detections) is image
