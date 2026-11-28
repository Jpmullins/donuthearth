"""Public places, recurring events, and the physical catalogue of expanded Hearth."""

from __future__ import annotations

from dataclasses import dataclass


DAY_TICKS = 1920
PHASES = ("Morning", "Midday", "Afternoon", "Evening")
SEASONS = ("Spring", "Summer", "Autumn", "Winter")
WIDE_SIZE = (123, 68)


@dataclass(frozen=True)
class District:
    name: str
    bounds: tuple[int, int, int, int]
    door: tuple[int, int]
    sign: tuple[int, int]
    floor: int
    enclosed: bool
    stocks: tuple[str, ...]


DISTRICTS = (
    District("Orchard", (34, 2, 53, 16), (34, 9), (32, 9), 7, False,
             ("apple", "apple", "pear", "plum", "wood", "garden")),
    District("Bakery", (57, 3, 75, 16), (57, 9), (55, 9), 4, True,
             ("bread", "cookware", "grain", "cloth")),
    District("Garden", (4, 23, 22, 34), (15, 23), (15, 21), 8, False,
             ("garden", "garden", "pear", "cloth", "grain")),
    District("School", (27, 24, 45, 37), (27, 30), (25, 30), 5, True,
             ("paper", "paper", "counter", "toy", "cloth")),
    District("Storehouse", (51, 23, 74, 40), (51, 29), (49, 29), 3, True,
             ("tool", "crate", "cloth", "grain", "wood", "counter")),
    District("Meadow", (3, 39, 22, 48), (13, 39), (13, 37), 7, False,
             ("stone", "wood", "garden", "toy")),
    District("Riverbank", (27, 41, 48, 48), (36, 41), (36, 39), 10, False,
             ("stone", "wood", "crate", "toy")),
    District("Pottery", (79, 3, 89, 13), (79, 8), (77, 8), 4, True, ("cookware", "stone", "tool")),
    District("Weavery", (94, 3, 104, 13), (94, 8), (92, 8), 5, True, ("cloth", "cloth", "tool")),
    District("Post Office", (109, 3, 119, 13), (109, 8), (107, 8), 3, True, ("paper", "crate", "counter")),
    District("Music Room", (79, 17, 89, 27), (79, 22), (77, 22), 5, True, ("music", "wood", "cloth")),
    District("Greenhouse", (94, 17, 104, 27), (94, 22), (92, 22), 8, True, ("garden", "garden", "tool")),
    District("Town Hall", (109, 17, 119, 27), (109, 22), (107, 22), 6, True, ("paper", "counter", "wood")),
    District("Nursery", (79, 31, 89, 41), (79, 36), (77, 36), 6, True, ("toy", "cloth", "paper")),
    District("Map Room", (94, 31, 104, 41), (94, 36), (92, 36), 5, True, ("paper", "stone", "counter")),
    District("Instrument Shop", (109, 31, 119, 41), (109, 36), (107, 36), 3, True, ("music", "tool", "wood")),
    District("Dye House", (79, 45, 89, 55), (79, 50), (77, 50), 5, True, ("cloth", "cookware", "garden")),
    District("Boat Shed", (94, 45, 104, 55), (94, 50), (92, 50), 3, True, ("wood", "tool", "toy")),
    District("Guest House", (109, 45, 119, 55), (109, 50), (107, 50), 6, True, ("cloth", "paper", "cookware")),
    District("Mill", (4, 54, 15, 64), (4, 59), (2, 59), 4, True, ("grain", "grain", "wood")),
    District("Carpentry", (19, 54, 30, 64), (19, 59), (17, 59), 3, True, ("wood", "wood", "tool")),
    District("Wash House", (34, 54, 45, 64), (34, 59), (32, 59), 6, True, ("cloth", "cookware", "crate")),
    District("Depot", (49, 54, 60, 64), (49, 59), (47, 59), 3, True, ("crate", "paper", "wood")),
    District("Assembly Room", (64, 54, 75, 64), (64, 59), (62, 59), 5, True, ("toy", "paper", "counter")),
    District("Pond", (81, 59, 103, 65), (81, 62), (79, 62), 10, False, ("stone", "wood", "garden")),
    District("Hill", (108, 59, 119, 65), (108, 62), (106, 62), 7, False, ("wood", "stone", "garden")),
)

ROOM_STOCK = {
    "Workshop": ("tool", "tool", "wood", "cloth", "counter"),
    "Market": ("apple", "apple", "pear", "plum", "bread", "counter", "crate"),
    "Library": ("paper", "paper", "counter", "toy"),
    "Kitchen": ("apple", "bread", "garden", "grain", "cookware", "wood"),
}


@dataclass(frozen=True)
class Kind:
    name: str
    family: str
    color: tuple[int, int, int]
    shape: str
    energy: float = 0
    taste: float = 0
    mass: float = 0.25


KINDS = {
    kind.name: kind for kind in (
        Kind("red apple", "apple", (215, 88, 76), "fruit", 17, 0.92),
        Kind("green apple", "apple", (145, 190, 97), "fruit", 17, 0.67),
        Kind("golden apple", "apple", (225, 172, 54), "fruit", 17, 0.84),
        Kind("small russet apple", "apple", (180, 122, 74), "fruit", 13, 0.73),
        Kind("red pear", "pear", (195, 86, 70), "pear", 15, 0.83),
        Kind("green pear", "pear", (153, 178, 76), "pear", 15, 0.75),
        Kind("yellow pear", "pear", (231, 182, 92), "pear", 15, 0.87),
        Kind("purple plum", "plum", (143, 77, 145), "fruit", 10, 0.94),
        Kind("red plum", "plum", (185, 92, 117), "fruit", 10, 0.86),
        Kind("bread", "bread", (221, 178, 115), "loaf", 26, 0.8, 0.50),
        Kind("rye loaf", "bread", (137, 100, 69), "loaf", 29, 0.67, 0.56),
        Kind("bun", "bread", (235, 183, 114), "fruit", 18, 0.83),
        Kind("carrot", "garden", (219, 113, 64), "long", 13, 0.7),
        Kind("radish", "garden", (202, 93, 125), "fruit", 9, 0.55),
        Kind("mint sprig", "garden", (132, 176, 113), "cross", 2, 0.6, 0.08),
        Kind("pumpkin", "garden", (204, 139, 70), "fruit", 22, 0.5, 0.9),
        Kind("dry leaf", "garden", (146, 132, 59), "cross", mass=0.05),
        Kind("seed packet", "garden", (192, 170, 122), "box", mass=0.09),
        Kind("wheat bundle", "grain", (199, 166, 91), "long", mass=0.37),
        Kind("oat bag", "grain", (160, 155, 124), "loaf", mass=0.62),
        Kind("flour sack", "grain", (214, 208, 177), "loaf", mass=0.76),
        Kind("blue spool", "tool", (110, 176, 225), "spool"),
        Kind("violet spool", "tool", (183, 142, 228), "spool"),
        Kind("red spool", "tool", (216, 113, 109), "spool"),
        Kind("hammer", "tool", (152, 148, 127), "cross", mass=0.72),
        Kind("wrench", "tool", (175, 185, 181), "long", mass=0.60),
        Kind("wooden peg", "tool", (177, 151, 111), "long"),
        Kind("brush", "tool", (183, 135, 83), "long"),
        Kind("blue cloth", "cloth", (97, 161, 207), "box", mass=0.12),
        Kind("green cloth", "cloth", (112, 175, 125), "box", mass=0.12),
        Kind("apron", "cloth", (202, 157, 127), "cross", mass=0.12),
        Kind("ribbon", "cloth", (221, 119, 151), "long", mass=0.08),
        Kind("branch", "wood", (145, 111, 77), "cross", mass=0.32),
        Kind("plank", "wood", (181, 144, 99), "long", mass=0.80),
        Kind("bark", "wood", (133, 99, 72), "box", mass=0.22),
        Kind("flat stone", "stone", (154, 159, 147), "fruit", mass=0.42),
        Kind("round pebble", "stone", (194, 184, 173), "fruit", mass=0.36),
        Kind("red sandstone", "stone", (179, 103, 95), "fruit", mass=0.48),
        Kind("basket", "crate", (185, 139, 85), "box", mass=0.30),
        Kind("small box", "crate", (157, 124, 88), "box", mass=0.40),
        Kind("delivery crate", "crate", (170, 134, 104), "box", mass=0.84),
        Kind("apothecary jar", "cookware", (114, 173, 170), "fruit", mass=0.48),
        Kind("wooden spoon", "cookware", (194, 159, 99), "long", mass=0.15),
        Kind("mixing bowl", "cookware", (161, 173, 192), "loaf", mass=0.64),
        Kind("paper note", "paper", (228, 220, 188), "box", mass=0.06),
        Kind("ledger", "paper", (147, 112, 91), "box", mass=0.53),
        Kind("picture book", "paper", (115, 154, 184), "box", mass=0.42),
        Kind("map sheet", "paper", (186, 191, 154), "box", mass=0.07),
        Kind("blue counter", "counter", (104, 155, 196), "fruit", mass=0.10),
        Kind("red counter", "counter", (202, 93, 104), "fruit", mass=0.10),
        Kind("wooden number tile", "counter", (207, 183, 137), "box", mass=0.12),
        Kind("wooden fox", "toy", (200, 130, 93), "cross", mass=0.20),
        Kind("cloth ball", "toy", (193, 125, 176), "fruit", mass=0.12),
        Kind("toy boat", "toy", (121, 172, 176), "loaf", mass=0.15),
        Kind("handbell", "music", (206, 163, 87), "pear", mass=0.28),
        Kind("wooden clapper", "music", (174, 132, 89), "long", mass=0.20),
        Kind("small drum", "music", (180, 132, 144), "spool", mass=0.54),
    )
}


@dataclass(frozen=True)
class Agenda:
    visit: str
    activity: str


AGENDAS = {
    "Mara": (
        Agenda("Orchard", "Invite Ember to share what you can see and taste among the trees."),
        Agenda("Market", "See how Iona counts and compares stock. Let Ember look and try."),
        Agenda("Workshop", "Offer Ember a naming game or a small useful repair with safe objects."),
        Agenda("Square", "Check in with Ember, then share a quiet activity she seems to enjoy."),
    ),
    "Iona": (
        Agenda("Orchard", "Collect and compare some fruit for the market."),
        Agenda("Market", "Set out produce, keep a tally, and ask a customer to check your count."),
        Agenda("Storehouse", "Recount deliveries and leave a note when the expected stock is missing."),
        Agenda("Bakery", "Trade some fruit for bread and find out what sold today."),
    ),
    "Nell": (
        Agenda("Library", "Organize reports separately from stories and leave questions by the books."),
        Agenda("School", "Compare two accounts and ask what each witness could really see."),
        Agenda("Meadow", "Tell a story aloud or gather an account of a real event from a neighbor."),
        Agenda("Library", "Read with anyone who stops by, and save good questions for tomorrow."),
    ),
    "Idris": (
        Agenda("Garden", "Look for food to share and compare things that are ripe and unripe."),
        Agenda("Kitchen", "Set out something to eat. Offer Ember and other neighbors a choice."),
        Agenda("Bakery", "Check what ingredients are still available and trade with a neighbor."),
        Agenda("Square", "Bring a snack if you can and ask someone what they discovered today."),
    ),
}


def calendar(tick):
    day, within = divmod(tick, DAY_TICKS)
    year, year_day = divmod(day, 336)
    month, date = divmod(year_day, 28)
    return {"year": year + 1, "month": month + 1, "day": date + 1, "season": SEASONS[month // 3],
            "phase": PHASES[within // (DAY_TICKS // len(PHASES))], "dayIndex": day}


def notices(today):
    day = today["dayIndex"]
    notes = []
    if today.get("phase") == "Midday":
        notes.append(("Square", "Midday table at the Square. Bring something you found or a question for the neighbors."))
    if day % 7 in (1, 4):
        notes.append(("Market", "Market day. Bring a tally, and have someone else check it."))
    if day % 7 == 3:
        notes.append(("Workshop", "Open workshop today. Try a naming game or ask about a repair."))
    if day % 7 == 5:
        notes.append(("Library", "Story circle today. Bring a true account or invent a story and say which it is."))
    if today["day"] == 1:
        notes.append(("Square", f"The first day of a new month in {today['season'].lower()}."))
    return notes


def planned(name, tick):
    now = calendar(tick)
    schedule = AGENDAS[name]
    today = schedule[PHASES.index(now["phase"])]
    return {"time": f"{now['season']} {now['phase'].lower()}", "intended_visit": today.visit,
            "intended_activity": today.activity, "known_town_events": [entry for _, entry in notices(now)]}
