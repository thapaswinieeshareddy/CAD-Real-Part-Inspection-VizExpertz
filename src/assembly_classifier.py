
def classify_assembly(
    changed_percent,
    visual_presence,
    position_ok=True
):
    """
    Classify an assembly using measured visual evidence.

    visual_presence:
        True  = component detected
        False = component not detected
        None  = uncertain

    Percentage thresholds are deliberately not used
    as standalone presence evidence.
    """

    if visual_presence is None:
        return "REVIEW"

    if visual_presence is False:
        return "ABSENT"

    if not position_ok:
        return "PRESENT - POSITION REVIEW"

    return "PRESENT"


if __name__ == "__main__":

    test_cases = [
        {
            "name": "TestImage 1",
            "changed_percent": 31.63,
            "visual_presence": False,
            "position_ok": False
        },
        {
            "name": "TestImage 2",
            "changed_percent": 29.15,
            "visual_presence": True,
            "position_ok": False
        },
        {
            "name": "TestImage 3",
            "changed_percent": 0.00,
            "visual_presence": True,
            "position_ok": True
        }
    ]

    print("\n========== ASSEMBLY CLASSIFICATION ==========\n")

    for case in test_cases:

        result = classify_assembly(
            case["changed_percent"],
            case["visual_presence"],
            case["position_ok"]
        )

        print(case["name"], ":", result)
