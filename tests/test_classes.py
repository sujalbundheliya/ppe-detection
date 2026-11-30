from ppe_detection.classes import NEGATIVE, PERSON, POSITIVE, ClassMap, role_for


def test_names_from_different_models_map_to_the_same_roles():
    cases = {
        "Hardhat": (POSITIVE, "helmet"), "helmet": (POSITIVE, "helmet"),
        "NO-Hardhat": (NEGATIVE, "helmet"), "no_helmet": (NEGATIVE, "helmet"),
        "Safety Vest": (POSITIVE, "vest"), "NO-Safety Vest": (NEGATIVE, "vest"), "no_vest": (NEGATIVE, "vest"),
        "Gloves": (POSITIVE, "gloves"), "NO-Gloves": (NEGATIVE, "gloves"),
        "no_goggle": (NEGATIVE, "goggles"), "No_Harness": (NEGATIVE, "harness"),
        "safety_shoe": (POSITIVE, "boots"), "Person": (PERSON, None), "worker": (PERSON, None),
    }
    for name, (role, item) in cases.items():
        r = role_for(name)
        assert r is not None, name
        assert (r.role, r.item) == (role, item), name


def test_irrelevant_classes_are_ignored():
    for name in ["Safety Cone", "machinery", "vehicle", "forklift", "Fall-Detected"]:
        assert role_for(name) is None


def test_class_map_reports_what_a_model_can_check():
    cm = ClassMap.from_names({0: "Hardhat", 1: "NO-Hardhat", 2: "Person", 3: "Safety Vest"})
    assert cm.has_person
    assert cm.detectable_items() == {"helmet", "vest"}
    assert cm.items_with_negative() == {"helmet"}
