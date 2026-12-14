"""Static house layouts: rooms, doors and furniture ("places") on a grid.

Coordinates are (x, y) grid cells. A room is an axis-aligned rectangle of free
cells; everything that is not a room cell or a door cell is a wall. A place
(fridge, sofa, ...) occupies one cell inside its room and blocks movement; the
robot interacts with it from a free neighbouring cell.
"""

from __future__ import annotations

# kind: "surface" (objects lie on it, always accessible) or
#       "container" (has an open/closed state, contents visible only when open)

HOUSES: dict[str, dict] = {
    # Test house A: 5 rooms.
    "A": {
        "size": (16, 11),
        "rooms": {
            "kitchen": (1, 1, 5, 3),
            "living_room": (7, 1, 14, 3),
            "hallway": (1, 5, 14, 5),
            "bedroom": (1, 7, 7, 9),
            "bathroom": (9, 7, 14, 9),
        },
        "doors": {
            "kitchen_door": ((3, 4), "kitchen", "hallway"),
            "living_door": ((10, 4), "living_room", "hallway"),
            "kitchen_living_door": ((6, 2), "kitchen", "living_room"),
            "bedroom_door": ((4, 6), "hallway", "bedroom"),
            "bathroom_door": ((11, 6), "hallway", "bathroom"),
        },
        "places": {
            "fridge": ("kitchen", "container", (1, 1)),
            "kitchen_cabinet": ("kitchen", "container", (5, 1)),
            "kitchen_table": ("kitchen", "surface", (1, 3)),
            "sofa": ("living_room", "surface", (12, 1)),
            "coffee_table": ("living_room", "surface", (12, 3)),
            "bookshelf": ("living_room", "surface", (14, 1)),
            "shoe_rack": ("hallway", "surface", (1, 5)),
            "nightstand": ("bedroom", "container", (1, 9)),
            "bed": ("bedroom", "surface", (2, 9)),
            "wardrobe": ("bedroom", "container", (7, 9)),
            "bath_cabinet": ("bathroom", "container", (9, 9)),
            "bath_shelf": ("bathroom", "surface", (14, 9)),
        },
    },
    # Test house B: 5 rooms, different topology, an office instead of a bathroom.
    "B": {
        "size": (14, 12),
        "rooms": {
            "living_room": (1, 1, 6, 4),
            "kitchen": (8, 1, 12, 4),
            "hallway": (1, 6, 12, 6),
            "office": (1, 8, 5, 10),
            "bedroom": (7, 8, 12, 10),
        },
        "doors": {
            "kitchen_living_door": ((7, 2), "living_room", "kitchen"),
            "living_door": ((3, 5), "living_room", "hallway"),
            "kitchen_door": ((10, 5), "kitchen", "hallway"),
            "office_door": ((3, 7), "hallway", "office"),
            "bedroom_door": ((9, 7), "hallway", "bedroom"),
        },
        "places": {
            "sofa": ("living_room", "surface", (1, 1)),
            "bookshelf": ("living_room", "surface", (6, 1)),
            "coffee_table": ("living_room", "surface", (1, 4)),
            "kitchen_table": ("kitchen", "surface", (9, 1)),
            "fridge": ("kitchen", "container", (12, 1)),
            "kitchen_cabinet": ("kitchen", "container", (12, 4)),
            "shoe_rack": ("hallway", "surface", (12, 6)),
            "desk": ("office", "surface", (1, 10)),
            "drawer": ("office", "container", (5, 10)),
            "wardrobe": ("bedroom", "container", (7, 10)),
            "bed": ("bedroom", "surface", (12, 10)),
            "nightstand": ("bedroom", "container", (12, 8)),
        },
    },
    # Holdout house C: added after the main experiment for the confirmatory run
    # on fresh tasks (vertical corridor, different door topology).
    "C": {
        "size": (15, 12),
        "rooms": {
            "kitchen": (1, 1, 5, 4),
            "living_room": (1, 6, 5, 10),
            "hallway": (7, 1, 7, 10),
            "bedroom": (9, 1, 13, 4),
            "bathroom": (9, 6, 13, 10),
        },
        "doors": {
            "kitchen_door": ((6, 2), "kitchen", "hallway"),
            "living_door": ((6, 8), "living_room", "hallway"),
            "kitchen_living_door": ((3, 5), "kitchen", "living_room"),
            "bedroom_door": ((8, 3), "hallway", "bedroom"),
            "bathroom_door": ((8, 8), "hallway", "bathroom"),
        },
        "places": {
            "fridge": ("kitchen", "container", (1, 1)),
            "kitchen_table": ("kitchen", "surface", (1, 4)),
            "kitchen_cabinet": ("kitchen", "container", (5, 4)),
            "sofa": ("living_room", "surface", (1, 10)),
            "coffee_table": ("living_room", "surface", (3, 10)),
            "bookshelf": ("living_room", "surface", (5, 6)),
            "shoe_rack": ("hallway", "surface", (7, 10)),
            "nightstand": ("bedroom", "container", (12, 1)),
            "bed": ("bedroom", "surface", (13, 1)),
            "wardrobe": ("bedroom", "container", (13, 4)),
            "bath_cabinet": ("bathroom", "container", (13, 10)),
            "bath_shelf": ("bathroom", "surface", (9, 10)),
        },
    },
    # Development house, used only for the examples in the prompt and for
    # debugging; never used in the test set.
    "DEV": {
        "size": (12, 7),
        "rooms": {
            "kitchen": (1, 1, 5, 3),
            "study": (7, 1, 10, 3),
            "hallway": (1, 5, 10, 5),
        },
        "doors": {
            "kitchen_door": ((3, 4), "kitchen", "hallway"),
            "study_door": ((8, 4), "study", "hallway"),
        },
        "places": {
            "counter": ("kitchen", "surface", (1, 1)),
            "pantry": ("kitchen", "container", (5, 1)),
            "armchair": ("study", "surface", (10, 1)),
            "chest": ("study", "container", (7, 3)),
        },
    },
}

# Which places each movable object can plausibly be found at (used by the
# scenario generator; filtered by the places that exist in a given house).
OBJECT_AFFORDANCES: dict[str, list[str]] = {
    "apple": ["kitchen_table", "fridge", "coffee_table"],
    "milk": ["fridge"],
    "water_bottle": ["fridge", "kitchen_table", "kitchen_cabinet"],
    "cup": ["kitchen_cabinet", "kitchen_table", "coffee_table", "desk"],
    "book": ["bookshelf", "nightstand", "bed", "coffee_table", "desk"],
    "keys": ["shoe_rack", "nightstand", "coffee_table", "drawer"],
    "phone": ["coffee_table", "bed", "nightstand", "desk", "sofa"],
    "towel": ["bath_shelf", "bath_cabinet", "wardrobe"],
    "remote": ["sofa", "coffee_table"],
    "glasses": ["nightstand", "desk", "bookshelf"],
    "medicine": ["bath_cabinet", "kitchen_cabinet", "nightstand", "drawer"],
}

# Objects that never exist in any house (used for infeasible commands, class S6).
ABSENT_OBJECTS = ["juice", "banana", "umbrella", "laptop"]
