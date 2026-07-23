"""
Expert Knowledge Matrix + attribute config, mirroring the ORIGINAL project
(attributes_config1.py / test_with_vcc.py) EXACTLY so results reproduce.

Attribute heads (real):
  Shape (3): Spindle, Round_Oval, Irregular_Whole
  Color (3): Grey_Brown, Yellow_Orange, White_Pale
  Loc   (3): Random, Tip_Edge, Whole_Leaf

Diagnosis head (4): 0_Blast, 1_BrownSpot, 2_Blight, 3_Tungro  (ImageFolder order)

EXPERT_RULES map each disease class id -> its canonical (shape,color,loc) ids.
These are IDENTICAL to EXPERT_RULES in the original test_with_vcc.py.
"""

# Display names (index == diagnosis class id, matching ImageFolder alpha order
# of the on-disk folders 0_Blast/1_BrownSpot/2_Blight/3_Tungro).
DISEASES = ["Leaf Blast", "Brown Spot", "Bacterial Leaf Blight", "Tungro"]
DISEASE2IDX = {d: i for i, d in enumerate(DISEASES)}

# On-disk class folder name -> class id (used by dataset.py FOLDER_MAP too).
CLASS_FOLDERS = ["0_Blast", "1_BrownSpot", "2_Blight", "3_Tungro"]

# Attribute vocabularies (sizes: 3 / 3 / 3) -- matches attributes_config1.py
SHAPE = ["Spindle", "Round_Oval", "Irregular_Whole"]
COLOR = ["Grey_Brown", "Yellow_Orange", "White_Pale"]
LOCATION = ["Random", "Tip_Edge", "Whole_Leaf"]

# Expert Knowledge Matrix: class id -> (shape_id, color_id, loc_id)
EXPERT_RULES = {
    0: (0, 0, 0),   # Blast     -> Spindle,          Grey_Brown,     Random
    1: (1, 0, 0),   # BrownSpot -> Round_Oval,       Grey_Brown,     Random
    2: (2, 2, 1),   # Blight    -> Irregular_Whole,  White_Pale,     Tip_Edge
    3: (2, 1, 2),   # Tungro    -> Irregular_Whole,  Yellow_Orange,  Whole_Leaf
}


def attr_labels_from_class(class_idx: int):
    """Return (shape_idx, color_idx, location_idx) for a given disease class id."""
    return EXPERT_RULES[class_idx]


def expected_attrs(class_idx: int):
    """Alias used by the consistency check."""
    return EXPERT_RULES[class_idx]


def num_classes():
    """(n_diagnosis, n_shape, n_color, n_location)."""
    return len(DISEASES), len(SHAPE), len(COLOR), len(LOCATION)
