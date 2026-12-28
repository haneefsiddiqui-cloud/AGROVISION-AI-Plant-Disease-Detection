import json

import pytest

from agrovision.advisor import KEYS, validate
from agrovision.config import plant_of
from agrovision.router import diagnose


def test_plant_names():
    assert plant_of("Corn_(maize)___Common_rust_") == "Corn"
    assert plant_of("Pepper,_bell___healthy") == "Pepper"


def test_low_confidence_stops_routing():
    calls = []

    def fake(name, image):
        calls.append(name)
        return [("Tomato", 0.4)]

    assert diagnose(None, fake, lambda _: False)["status"] == "unknown"
    assert calls == ["plant"]


def test_dosage_rejected():
    with pytest.raises(ValueError):
        validate(json.dumps({k: "spray 5 ml per litre" for k in KEYS}))
