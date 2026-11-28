"""Generate Hearth's authored Minecraft 1.21.1 world layers as a data pack."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from shutil import copy2

from .town import PLACES
from .town_content import AGENDAS, DAY_TICKS, DISTRICTS, KINDS, ROOM_STOCK, WIDE_SIZE


FLOOR = 64
SCALE = 2
VERGE = 16
FOUNDATION = "minecraft:grass_block"
MATERIALS = ("oak", "spruce", "birch", "dark_oak", "cherry")
VANILLA = {
    "apple": "apple", "pear": "glow_berries", "plum": "sweet_berries", "bread": "bread", "garden": "carrot",
    "grain": "wheat", "tool": "shears", "cloth": "blue_wool", "wood": "stick", "stone": "flint",
    "crate": "item_frame", "cookware": "bowl", "paper": "paper", "counter": "clay_ball",
    "toy": "brick", "music": "goat_horn",
    "golden apple": "golden_apple", "rye loaf": "bread", "bun": "cookie", "seed packet": "wheat_seeds",
    "dry leaf": "dead_bush", "mint sprig": "short_grass", "pumpkin": "pumpkin", "radish": "beetroot",
    "blue spool": "blue_wool", "violet spool": "purple_wool", "red spool": "red_wool", "hammer": "wooden_axe",
    "green cloth": "green_wool", "ledger": "book", "picture book": "book", "map sheet": "map",
    "red counter": "redstone", "toy boat": "oak_boat", "wooden fox": "orange_wool",
    "handbell": "bell", "wooden clapper": "note_block", "small drum": "note_block",
}
PROP_MATERIALS = {
    "blue counter": ("clay_ball", "lapis_lazuli"),
    "wooden number tile": ("clay_ball", "oak_pressure_plate"),
    "plank": ("stick", "oak_planks"),
    "bark": ("stick", "spruce_wood"),
}

RESIDENTS = {
    "Mara": (26, 6), "Iona": (46, 10), "Nell": (10, 27), "Idris": (45, 27),
}
MARA_TOYS = ("cloth ball", "toy boat", "wooden fox")
HOME = "Mara's Home"
POTTERY_PANTRY = {"name": "Pottery pantry", "bounds": [151, 13, 154, 16], "door": [153, 65, 14],
                  "notice": [152, 65, 16], "rooms": False, "containers": [[153, 65, 16]],
                  "original_stock": ["apple", "bread", "carrot", "baked potato"]}
EAST_SHELTER = {"name": "East shelter", "bounds": [210, -10, 224, -3], "door": [217, 65, -5],
                "notice": [210, 65, -5], "rooms": False, "containers": [[223, 65, -7]],
                "original_stock": ["red apple", "red apple", "carrot", "blue cloth", "mixing bowl"]}
EAST_CUPBOARD = tuple(EAST_SHELTER["containers"][0])
HALL_TABLE = "Town Hall table"
HALL_NORTH_TRAYS = "Town Hall north trays"
HALL_LAWN_TABLE = "Hall lawn table"
EAST_PATH_TABLE = "East path table"
EAST_VISIT_TABLES = (HALL_LAWN_TABLE, EAST_PATH_TABLE)
EAST_TABLE_LIGHTS = ((241, 56), (248, 55), (255, 38))
HALL_CUPBOARD = (229, 65, 52)
SCHOOL_SNACK_CUPBOARD = (60, 65, 50)
COMMUNITY_PANTRIES = {
    "Workshop": (3, 65, 0), "Market": (42, 65, 12), "Kitchen": (37, 65, 27), "Library": (23, 65, 28),
    "School": (52, 65, 63), "Garden": (26, 65, 58), POTTERY_PANTRY["name"]: tuple(POTTERY_PANTRY["containers"][0]),
    "Town Hall": HALL_CUPBOARD,
}
MEAL_PLACES = (
    "Mara's Home", "Square", "Kitchen", "Market", "Bakery", "Orchard", "Pottery pantry",
    "East shelter", "School", "Library", "Garden", "Workshop", "Town Hall",
)
PORTABLE_SUPPLIES = {
    (24, 65, 6): ("cloth ball", "toy boat", "wooden fox"),
    (28, 65, 20): ("cloth ball", "red counter", "wooden fox"),
    COMMUNITY_PANTRIES["Workshop"]: ("blue spool", "wooden peg", "hammer"),
    COMMUNITY_PANTRIES["Market"]: ("ledger", "red counter", "green apple"),
    COMMUNITY_PANTRIES["Library"]: ("picture book", "map sheet", "toy boat"),
    EAST_CUPBOARD: ("mixing bowl", "blue cloth", "toy boat"),
    HALL_CUPBOARD: ("cloth ball", "wooden fox", "small drum"),
}
PLAY_CUPBOARDS = (
    {"name": "Home cupboard", "bounds": [24, 5, 26, 7], "door": [25, 65, 6], "notice": [24, 65, 6],
     "rooms": False, "containers": [], "original_stock": []},
    {"name": "Square cupboard", "bounds": [28, 18, 30, 21], "door": [29, 65, 19], "notice": [28, 65, 20],
     "rooms": False, "containers": [], "original_stock": []},
)
MARKET_COUNTER = {"name": "Market counter", "bounds": [43, 8, 47, 10], "door": [44, 65, 10],
                  "notice": [47, 65, 8], "rooms": False, "containers": [],
                  "original_stock": ["red apple", "red apple", "carrot"]}
ORCHARD_STANDS = {"name": "Orchard stands", "bounds": [78, 19, 83, 22], "door": [81, 65, 20],
                  "notice": [81, 65, 22], "rooms": False, "containers": [], "original_stock": []}
ORCHARD_TREES = tuple((x, z) for x in (72, 78, 84, 90, 96, 102) for z in (15, 23, 29))
ORCHARD_LANE_TREES = ((110, 8), (109, 20), (110, 30))
RIVER_LANDING = {"name": "Riverbank landing", "bounds": [75, 87, 77, 89], "door": [76, 65, 88],
                 "notice": [75, 65, 88], "rooms": False, "containers": [], "original_stock": []}
SERVING_TABLES = {
    "Orchard table": ((79, 11), ("apple", "bread")),
    "Kitchen lane table": ((37, 31), ("bread", "carrot")),
    "North meadow table": ((92, -8), ("apple", "baked_potato")),
    "Bakery lane table": ((124, 36), ("apple", "bread", "carrot")),
    "Music Room table": ((149, 42), ("carrot", "apple", "bread")),
    "East shelter table": ((211, -7), ("carrot", "bread", "apple")),
    HALL_TABLE: ((225, 49), ("apple", "apple", "bread", "carrot")),
    HALL_NORTH_TRAYS: ((234, 39), ("bread", "apple")),
    HALL_LAWN_TABLE: ((243, 54), ("apple", "apple", "carrot", "bread")),
    EAST_PATH_TABLE: ((253, 37), ("apple", "bread")),
}


def tray_columns(table):
    (start, _), foods = SERVING_TABLES[table]
    if table == HALL_LAWN_TABLE:
        return (start, start + 1, start + 3, start + 4)
    return range(start, start + len(foods))


def key(title):
    return title.lower().replace("'", "").replace(" ", "_")


def component(value):
    return json.dumps({"text": value}, ensure_ascii=False, separators=(",", ":"))


def snbt_text(text):
    return "'" + component(text).replace("\\", "\\\\").replace("'", "\\'") + "'"


def fill(a, b, block):
    return f"fill {' '.join(map(str, (*a, *b)))} {block}"


def setblock(x, y, z, block):
    return f"setblock {x} {y} {z} {block}"


def sign(x, z, title, subtitle="", *, rotation=0, two_sided=False):
    messages = ",".join(snbt_text(line) for line in (title, subtitle, "", ""))
    back = f",back_text:{{messages:[{messages}]}}" if two_sided else ""
    return setblock(x, FLOOR + 1, z,
                    f"minecraft:oak_sign[rotation={rotation}]{{is_waxed:1b,front_text:{{messages:[{messages}]}}{back}}}")


def box(bounds):
    x0, z0, x1, z1 = bounds
    return x0 * SCALE, z0 * SCALE, x1 * SCALE + 1, z1 * SCALE + 1


def asset(kind):
    if kind.name in PROP_MATERIALS:
        return "minecraft:" + PROP_MATERIALS[kind.name][1]
    return "minecraft:" + VANILLA.get(kind.name, VANILLA[kind.family])


def display_stack(kind):
    return f'{{id:"{asset(kind)}",count:1,components:{{"minecraft:custom_name":{snbt_text(kind.name)}}}}}'


def exhibit(kind, x, z, style, site, *, fixed=False):
    tags = ["hearth_display", f"hearth_at_{key(site)}"]
    if fixed:
        tags.append("hearth_comparison")
    return [setblock(x, FLOOR + 1, z, f"minecraft:{style}_slab"),
            f'summon minecraft:item_display {x+.5} {FLOOR+1.75} {z+.5} '
            f'{{Tags:{json.dumps(tags, separators=(",", ":"))},item:{display_stack(kind)}}}']


def stock(families, amount, phase):
    choices = []
    for family in families:
        choices.extend(item for item in KINDS.values() if item.family == family)
    return [choices[(i + phase) % len(choices)] for i in range(amount)]


def household(location, board, families, enclosed, number):
    x0, z0, x1, z1 = box(location.bounds)
    style = MATERIALS[number % len(MATERIALS)]
    door_x, door_z = (coordinate * SCALE for coordinate in location.door)
    commands = [fill((x0, FLOOR, z0), (x1, FLOOR, z1), f"minecraft:{style}_planks")]
    if enclosed:
        commands.extend([
            fill((x0, FLOOR + 1, z0), (x0, FLOOR + 4, z1), f"minecraft:{style}_planks"),
            fill((x1, FLOOR + 1, z0), (x1, FLOOR + 4, z1), f"minecraft:{style}_planks"),
            fill((x0, FLOOR + 1, z0), (x1, FLOOR + 4, z0), f"minecraft:{style}_planks"),
            fill((x0, FLOOR + 1, z1), (x1, FLOOR + 4, z1), f"minecraft:{style}_planks"),
            fill((x0, FLOOR + 5, z0), (x1, FLOOR + 5, z1), f"minecraft:{style}_slab"),
            fill((door_x, FLOOR + 1, door_z), (door_x + 1, FLOOR + 2, door_z + 1), "minecraft:air"),
        ])
        for row in (z0,z1):
            commands.append(fill((x0+3,FLOOR+2,row),(x0+5,FLOOR+3,row),"minecraft:glass"))
        if door_x == x0:
            commands.append(fill((x0-2,FLOOR,door_z),(x0+1,FLOOR,door_z+1),"minecraft:cobblestone"))
    else:
        commands[0] = fill((x0, FLOOR, z0), (x1, FLOOR, z1), "minecraft:grass_block")
    commands.append(sign(*board, location.name))
    containers = []
    for offset, (sx, sz) in enumerate(((x0+2,z0+2),(x0+3,z0+2),(x0+4,z0+2),(x0+5,z0+2))):
        items = stock(families, 27, number * 7 + offset * 13)
        entries = ",".join(
            f'{{Slot:{index}b,id:"{asset(item)}",count:1,components:{{"minecraft:custom_name":{snbt_text(item.name)}}}}}'
            for index, item in enumerate(items)
        )
        commands.append(setblock(sx, FLOOR+1, sz, "minecraft:air"))
        commands.append(setblock(sx, FLOOR+1, sz, f"minecraft:barrel[facing=up]{{Items:[{entries}]}}"))
        containers.append([sx,FLOOR+1,sz])
    gather = stock(families, 6, number * 9)
    if location.name in ("Orchard", "Market"):
        gather[0:3] = [KINDS[name] for name in ("red apple", "green apple", "golden apple")]
    for i,item in enumerate(gather):
        sx = x0 + 2 + i
        sz = z0 + 5
        commands.extend(exhibit(item, sx, sz, style, location.name))
    return commands, {"name":location.name, "bounds":[x0,z0,x1,z1], "door":[door_x,FLOOR+1,door_z],
                      "notice":[board[0],FLOOR+1,board[1]], "rooms":enclosed, "containers":containers,
                      "original_stock": [item.name for item in gather]}


def terrain(width, height):
    commands = []
    for z in range(0,height,24):
        commands.append(fill((0,FLOOR,z),(width-1,FLOOR,min(z+23,height-1)),FOUNDATION))
    commands.extend(paths(width,height))
    for x, z in ((21,20),(30,24),(35,19),(49,19),(65,18),(103,60),(147,60),(154,96),(188,107)):
        commands.extend((setblock(x,FLOOR+1,z,"minecraft:oak_fence"),setblock(x,FLOOR+2,z,"minecraft:lantern")))
    return commands


def surroundings(width, depth):
    """Support the town and give its edge an ordinary, visible stone boundary."""
    low = -VERGE
    high_x, high_z = width + VERGE - 1, depth + VERGE - 1
    ground = ((low, low, high_x, -1), (low, depth, high_x, high_z),
              (low, 0, -1, depth - 1), (width, 0, high_x, depth - 1))
    commands = [fill((x0, FLOOR, z0), (x1, FLOOR, z1), FOUNDATION + " keep")
                for x0, z0, x1, z1 in ground]
    for z in range(low, high_z + 1, 24):
        commands.append(fill((low, FLOOR - 3, z), (high_x, FLOOR - 1, min(z + 23, high_z)),
                             "minecraft:dirt keep"))
    enclosure = ((low, low, high_x, low), (low, high_z, high_x, high_z),
                 (low, low + 1, low, high_z - 1), (high_x, low + 1, high_x, high_z - 1))
    for x0, z0, x1, z1 in enclosure:
        commands.append(fill((x0, FLOOR + 1, z0), (x1, FLOOR + 2, z1), "minecraft:stone_bricks"))
        commands.append(fill((x0, FLOOR + 3, z0), (x1, FLOOR + 3, z1), "minecraft:stone_brick_wall"))
    commands.append(sign(-7, 19, "West meadow", "Town wall ahead"))
    return commands


def town_lighting(places):
    """Hang lamps over lived-in rooms, with lantern posts on the unlit east lanes."""
    for place in places:
        if not place["rooms"] or place["name"] == HOME:
            continue
        x0, z0, x1, z1 = place["bounds"]
        xs = range(x0 + 4, x1 - 1, 8)
        zs = range(z0 + 4, z1 - 1, 8)
        y = FLOOR + 4
        for x in xs:
            for z in zs:
                yield (f"execute positioned {x+.5} {y} {z+.5} if block {x} {y} {z} minecraft:air "
                       f"if block {x} {y+1} {z} #minecraft:slabs "
                       "unless entity @a[distance=..1] "
                       f"run {setblock(x, y, z, 'minecraft:lantern[hanging=true]')}")
    for x, z in ((187, 3), (207, -5), (214, 5), (225, -11), (233, -4), (241, 5), *EAST_TABLE_LIGHTS):
        y = FLOOR + 1
        yield (f"execute positioned {x+.5} {y} {z+.5} if block {x} {y} {z} minecraft:air "
               "unless entity @a[distance=..1] unless entity @e[type=hearth:resident,distance=..1] "
               f"run {setblock(x, y, z, 'minecraft:spruce_fence')}")
        yield (f"execute if block {x} {y} {z} minecraft:spruce_fence if block {x} {y+1} {z} minecraft:air "
               f"run {setblock(x, y+1, z, 'minecraft:lantern')}")
    for x in (217, 220):
        yield (f"execute if block {x} 67 -8 minecraft:air if block {x} 68 -8 minecraft:spruce_slab "
               f"run {setblock(x, 67, -8, 'minecraft:lantern[hanging=true]')}")


def paths(width,height):
    commands = []
    for x0,z0,x1,z1 in ((0,18,width-1,21),(29,0,32,height-1),(0,59,width-1,62),
                      (0,104,width-1,107),(77,0,78,height-1),(153,0,154,height-1),(187,0,188,height-1)):
        commands.append(fill((x0,FLOOR,z0),(x1,FLOOR,z1),"minecraft:cobblestone"))
    commands.append(fill((27,FLOOR,14),(39,FLOOR,23),"minecraft:stone_bricks"))
    commands.append(fill((59,FLOOR-1,90),(91,FLOOR-1,93),"minecraft:mud"))
    return commands


def orchard_and_water():
    commands = []
    for x, z in ORCHARD_TREES:
        commands.append(fill((x,FLOOR+1,z),(x,FLOOR+4,z),"minecraft:oak_log"))
        commands.append(fill((x-2,FLOOR+4,z-2),(x+2,FLOOR+5,z+2),"minecraft:oak_leaves[persistent=true]"))
        commands.append(setblock(x,FLOOR+6,z,"minecraft:oak_leaves[persistent=true]"))
    commands.append(fill((59,FLOOR,90),(91,FLOOR,93),"minecraft:water"))
    commands.append(fill((59,FLOOR-1,90),(91,FLOOR-1,93),"minecraft:mud"))
    commands.append(fill((164,FLOOR,123),(203,FLOOR,127),"minecraft:water"))
    commands.append(fill((164,FLOOR-1,123),(203,FLOOR-1,127),"minecraft:clay"))
    commands.append(sign(54,87,"Riverbank","Wet stones"))
    return commands


COMPARISON_STANDS = (("Orchard", 80, 22, ("red apple", "golden apple", "rye loaf")),
              ("Market", 37, 12, ("carrot", "rye loaf", "red apple")),
              ("Garden", 33, 52, ("carrot", "pumpkin", "radish")),
              (HOME, 33, 9, ("red apple", "rye loaf", "toy boat")))


def comparison_displays(stands=COMPARISON_STANDS):
    """Maintain real display objects without overwriting fixtures or replacing a taken prop."""
    for site, start, z, names in stands:
        for x, name in enumerate(names, start):
            kind = KINDS[name]
            y = FLOOR + 1
            support, display = exhibit(kind, x, z, "oak", site, fixed=True)
            yield (f"execute positioned {x+.5} {y} {z+.5} if block {x} {y} {z} minecraft:air "
                   f"unless entity @a[distance=..0.85] unless entity @e[type=hearth:resident,distance=..0.85] run {support}")
            attached = f"execute if block {x} {y} {z} minecraft:oak_slab positioned {x+.5} {y+.75} {z+.5}"
            item = "@e[type=minecraft:item_display,tag=hearth_display,distance=..0.35,limit=1,sort=nearest]"
            yield f"{attached} unless entity {item} run {display}"
            yield f"{attached} run tag {item} add hearth_comparison"
            yield f"{attached} as {item} unless data entity @s item.id run data merge entity @s {{item:{display_stack(kind)}}}"
            yield (f'{attached} as {item} if data entity @s {{item:{{id:"minecraft:air"}}}} '
                   f"run data merge entity @s {{item:{display_stack(kind)}}}")


def market_counter():
    for x, name in enumerate((*MARKET_COUNTER["original_stock"], None), start=43):
        y, z = FLOOR + 1, 8
        position = f"positioned {x+.5} {y} {z+.5}"
        yield (f"execute {position} if block {x} {y} {z} minecraft:air "
               f"unless entity @a[distance=..0.85] unless entity @e[type=hearth:resident,distance=..0.85] "
               f"run {setblock(x, y, z, 'minecraft:polished_andesite_slab')}")
        tags = '["hearth_display","hearth_market_slot"]'
        stack = f",item:{display_stack(KINDS[name])}" if name else ""
        yield (f"execute if block {x} {y} {z} minecraft:polished_andesite_slab positioned {x+.5} {y+.75} {z+.5} "
               "unless entity @e[type=minecraft:item_display,tag=hearth_display,distance=..0.35] "
               f"run summon minecraft:item_display ~ ~ ~ {{Tags:{tags}{stack}}}")
    x, y, z = MARKET_COUNTER["notice"]
    yield f"execute if block {x} {y} {z} minecraft:air run {sign(x, z, 'Market tally', 'Awaiting a count')}"


READING_DESKS = (
    (24, 11, "east", "Things We Do at Home", "Mara", (
        "I am Mara. This is our home. The door opens onto the lane. We can step outside together and come back when we are ready.",
        "I put a ball on the floor. I can reach for it with my hand. If I roll it toward you, watch where it goes. Can you roll it back?",
        "We can look at an apple before we eat it. There are red apples and green apples. You can hold one, and I can hold the other.",
        "When you are hungry, we can get something to eat. You might want an apple or a piece of bread. Tell me, show me, or take my hand.",
        "I thought the ball was by the bed. I looked and it was by the door. I was wrong about where it was, and looking helped me find it.",
    )),
    (46, 29, "west", "Notes from the Kitchen", "Idris", (
        "Bread keeps in the pantry. Ask me for a piece when you are hungry. When we take the last piece, we can tell whoever comes to eat after us.",
        "Two people came to the table. I set out one piece of bread for each person. There were two pieces of bread on the table.",
        "If a third person comes, we need one more piece. Two and one make three. We can make a row and count the pieces as we put them down.",
        "I could hear Iona in the lane. She said we had three apples. I checked the pantry and saw only two. Maybe someone took one before I looked.",
        "I can write how many I saw and when I saw them. Tomorrow someone might bring more. A count from yesterday can be right about yesterday.",
    )),
    (18, 24, "east", "A Story About a Boat", "Nell", (
        "This is a story I made up. In the story, a little boat lived by a well. At night the boat could talk. It asked the moon to come down and play.",
        "The boat asked a fox where the moon had gone. The fox could see the moon in the water. When the wind blew, the moon in the water broke into pieces.",
        "In the story, the fox tried to gather the pieces. The boat waited quietly until the wind stopped. Then the moon came back in the water.",
        "We can look for a toy boat here in Hearth. The toy boat in your hand and the boat in the story have some things in common. What can each one do?",
        "I never met a talking boat at our well. I can tell this story again and make up a different ending. When I write down something I saw, I try to keep it as it happened.",
    )),
    (17, 29, "east", "Looking for What Happened", "Nell", (
        "If someone says the door is open, we can go to the door and look. If we look from the lane and cannot see the door, we can move closer.",
        "Iona told me there was a carrot on a stand. I walked there and saw a carrot. The next day I went back and it was gone. A thing can change between two visits.",
        "A person can be wrong even when they are trying to help. If we disagree about what is on the stand, we can go there together and each take a look.",
        "If I hear a claim but have yet to check it, I can say who told me. If I saw it myself, I can say where I was and what I saw.",
    )),
    (34, 48, "north", "Garden Walk", "Idris", (
        "Walk to the garden and look for the stands. A carrot and a pumpkin look and feel different. You can ask someone to show you each one.",
        "A radish is a root. A carrot is a root too. They can look very different above the soil. Sometimes we need to look at more than one part of a plant.",
        "We can sort what we find. Put two carrots together. Put the radish beside them. There are three vegetables in the group if we count them all.",
        "I do not know how many vegetables are on the stands today. Come with me and count. If I miss one, you can show me where it is.",
    )),
    (48, 9, "south", "The Market Count", "Iona", (
        "I count what is on the tables before I open the market. I say each number as I point to the next thing. I try to point to every thing once.",
        "Here is an example. Suppose there are two apples and one loaf. There are two apples. There are three things altogether. The answer depends on what we count.",
        "Someone bought one apple. That leaves one apple and one loaf. We can look at the table again and check how many things are left.",
        "The example in this book is for practice. Today the tables may hold carrots, apples, bread, or something else. Tell me what you can actually see.",
    )),
)


def reading_desks():
    yield from put_reading_desks(READING_DESKS)


def hall_table():
    """Give the eastern meeting hall a table, portable things, and a public record."""
    x, y, z = HALL_CUPBOARD
    barrel = f"minecraft:barrel[facing=up]{{CustomName:{snbt_text('Town Hall cupboard')}}}"
    yield (f"execute positioned {x+.5} {y} {z+.5} if block {x} {y} {z} minecraft:air "
           "unless entity @a[distance=..0.85] unless entity @e[type=hearth:resident,distance=..0.85] "
           f"run {setblock(x, y, z, barrel)}")
    yield from put_reading_desks(((231, 51, "east", "The Hall Ledger", "Nell", (
        "We put out two apples, one loaf, and one carrot at opening. That made four portions. The two apples were for two different people.",
        "Someone can eat an apple without changing this page. Read what we wrote, then count what is on the table now. Tell someone if the numbers differ.",
        "I can make up a story about six apples walking out of the hall. If I report what is on the table, you can walk over and check.",
    )),))


def put_reading_desks(desks):
    for x, z, facing, title, author, pages in desks:
        y = FLOOR + 1
        leaves = ",".join(snbt_text(text) for text in pages)
        content = f"title:{json.dumps(title)},author:{json.dumps(author)},resolved:1b,pages:[{leaves}]"
        book = f'{{id:"minecraft:written_book",count:1,components:{{"minecraft:written_book_content":{{{content}}}}}}}'
        block = f"minecraft:lectern[facing={facing},has_book=true]{{Book:{book},Page:0}}"
        yield (f"execute positioned {x+.5} {y} {z+.5} if block {x} {y} {z} minecraft:air "
               f"unless entity @a[distance=..0.85] unless entity @e[type=hearth:resident,distance=..0.85] "
               f"run {setblock(x, y, z, block)}")


def community_pantries():
    """Put a shared food cupboard on the accessible side of each busy place."""
    staples = ("bread", "apple", "carrot", "baked_potato", "bread", "apple") * 4
    stock = ",".join(f'{{Slot:{slot}b,id:"minecraft:{kind}",count:1}}' for slot, kind in enumerate(staples))
    for place, at in COMMUNITY_PANTRIES.items():
        if place == "Town Hall":
            continue  # The hall gets a guarded installation so it can be added during an existing life.
        x, y, z = at
        label = snbt_text(f"{place} pantry")
        barrel = f"minecraft:barrel[facing=up]{{CustomName:{label},Items:[{stock}]}}"
        yield f"execute if block {x} {y} {z} minecraft:air run {setblock(x, y, z, barrel)}"


def serving_trays(tables=SERVING_TABLES):
    """Set small public tables with real portions in reach of a hand."""
    y = FLOOR + 1
    for name in tables:
        (start, z), foods = SERVING_TABLES[name]
        yield f"execute if block {start-1} {y} {z} minecraft:air run {sign(start-1, z, name, 'Help yourself')}"
        for x, food in zip(tray_columns(name), foods, strict=True):
            if name not in (HALL_NORTH_TRAYS, *EAST_VISIT_TABLES):
                label = sign(x, z-1, food.replace("_", " ").title(), two_sided=True)
                yield (f"execute if block {x} {y} {z-1} minecraft:air positioned {x+.5} {y} {z-.5} "
                       f"unless entity @a[distance=..0.85] unless entity @e[type=hearth:resident,distance=..0.85] run {label}")
            center = f"positioned {x+.5} {y} {z+.5}"
            yield (f"execute {center} if block {x} {y} {z} minecraft:air "
                   "unless entity @a[distance=..0.85] unless entity @e[type=hearth:resident,distance=..0.85] "
                   f"run {setblock(x, y, z, 'minecraft:smooth_stone_slab')}")
            stand = f"execute if block {x} {y} {z} minecraft:smooth_stone_slab positioned {x+.5} {y+.75} {z+.5}"
            marker = "@e[type=minecraft:item_display,tag=hearth_serving_slot,distance=..0.35,limit=1,sort=nearest]"
            tags = json.dumps(["hearth_display", "hearth_serving_slot", f"hearth_at_{key(name)}"], separators=(",", ":"))
            yield f"{stand} unless entity {marker} run summon minecraft:item_display ~ ~ ~ {{Tags:{tags}}}"
            portion = f'{{item:{{id:"minecraft:{food}",count:1}}}}'
            yield f"{stand} as {marker} unless data entity @s item.id run data merge entity @s {portion}"
            yield f'{stand} as {marker} if data entity @s {{item:{{id:"minecraft:air"}}}} run data merge entity @s {portion}'


def east_shelter():
    """Provide a public place for sorting, serving food, and reading together."""
    name = EAST_SHELTER["name"]
    x, y, z = EAST_SHELTER["notice"]
    yield f"execute if block {x} {y} {z} minecraft:air run {sign(x, z, name, 'Share and compare')}"
    x, y, z = EAST_CUPBOARD
    yield f"execute if block {x} {y} {z} minecraft:air run {setblock(x, y, z, 'minecraft:barrel[facing=up]')}"
    for x, z in ((214, -9), (222, -9)):
        yield (f"execute positioned {x+.5} 65 {z+.5} if block {x} 65 {z} minecraft:air "
               "unless entity @a[distance=..1] unless entity @e[type=hearth:resident,distance=..1] "
               f"run {fill((x, 65, z), (x, 67, z), 'minecraft:stripped_spruce_log keep')}")
    yield ("execute if block 214 67 -9 minecraft:stripped_spruce_log if block 222 67 -9 minecraft:stripped_spruce_log "
           f"run {fill((214, 68, -9), (222, 68, -6), 'minecraft:spruce_slab keep')}")
    yield from comparison_displays(((name, 216, -7, tuple(EAST_SHELTER["original_stock"])),))
    yield f"execute if block 214 65 -6 minecraft:air run {sign(214, -6, 'Opening servings', 'Three portions', rotation=8)}"
    for x, word in ((216, "Apples"), (218, "Carrot"), (219, "Cloth"), (220, "Bowl")):
        yield f"execute if block {x} 65 -6 minecraft:air run {sign(x, -6, word, rotation=8)}"
    yield from put_reading_desks(((222, -5, "east", "The Shelter Ledger", "Nell", (
        "We can each point to an apple. If we point to different apples, there are two apples between us. The apples and the carrot make three things to eat.",
        "A tally tells you what someone counted at the time. Look at the boards and the things here before deciding if what you heard is true today.",
        "In a story I can say there are ten pears under this roof. If I point to the things here today, count what you can actually see.",
    )),))


def pantry_deliveries():
    """Restock empty pantry slots with food and small portable objects each Hearth day."""
    x, y, z = RIVER_LANDING["notice"]
    yield f"execute if block {x} {y} {z} minecraft:air run {sign(x, z, 'Riverbank landing', 'Keep to the shore')}"
    x, y, z = POTTERY_PANTRY["notice"]
    yield f"execute if block {x} {y} {z} minecraft:air run {sign(x, z, POTTERY_PANTRY['name'], 'Help yourself')}"
    x, y, z = POTTERY_PANTRY["containers"][0]
    yield f"execute if block {x} {y} {z} minecraft:air run {setblock(x, y, z, 'minecraft:barrel[facing=up]')}"
    yield from comparison_displays(((POTTERY_PANTRY["name"], 151, 12, ("carrot", "mixing bowl")),))
    yield "function hearth:east_shelter"
    yield "function hearth:hall_table"
    x, y, z = SCHOOL_SNACK_CUPBOARD
    label = snbt_text("School snack cupboard")
    yield (f"execute positioned {x+.5} {y} {z+.5} if block {x} {y} {z} minecraft:air "
           "unless entity @a[distance=..0.85] unless entity @e[type=hearth:resident,distance=..0.85] "
           f"run {setblock(x, y, z, f'minecraft:barrel[facing=up]{{CustomName:{label}}}')}")
    yield from serving_trays()
    for x, z in ORCHARD_LANE_TREES:
        root = f"{x} {FLOOR+1} {z}"
        yield (f"execute positioned {x+.5} {FLOOR+1} {z+.5} if block {root} minecraft:air "
               "unless entity @a[distance=..1] unless entity @e[type=hearth:resident,distance=..1] "
               f"run {fill((x,FLOOR+1,z),(x,FLOOR+4,z),'minecraft:oak_log keep')}")
        yield (f"execute if block {root} minecraft:oak_log "
               f"run {fill((x-2,FLOOR+4,z-2),(x+2,FLOOR+6,z+2),'minecraft:oak_leaves[persistent=true] keep')}")
    for x, z in (*ORCHARD_TREES, *ORCHARD_LANE_TREES):
        tag = f"hearth_windfall_{x}_{z}"
        yield (f"execute if block {x} {FLOOR+1} {z} minecraft:oak_log "
               f"if block {x+1} {FLOOR+1} {z-1} minecraft:air unless entity @e[type=minecraft:item,tag={tag}] "
               f'run summon minecraft:item {x+1.5} {FLOOR+2} {z-.5} '
               f'{{Tags:["hearth_windfall","{tag}"],PickupDelay:12s,Item:{{id:"minecraft:apple",count:1}}}}')
    cupboards = (*COMMUNITY_PANTRIES.values(), EAST_CUPBOARD, SCHOOL_SNACK_CUPBOARD,
                 (24, 65, 6), (28, 65, 20), (45, 65, 4), (5, 65, 24))
    for x, y, z in cupboards:
        at = f"{x} {y} {z}"
        for slot, food in enumerate(("bread", "apple", "carrot")):
            yield (f"execute if block {at} minecraft:barrel unless data block {at} Items[{{Slot:{slot}b}}] "
                   f"run item replace block {at} container.{slot} with minecraft:{food}")
    for (x, y, z), objects in PORTABLE_SUPPLIES.items():
        at = f"{x} {y} {z}"
        for slot, name in enumerate(objects, start=24):
            item = f"{asset(KINDS[name])}[minecraft:custom_name={snbt_text(name)}]"
            yield (f"execute if block {at} minecraft:barrel unless data block {at} Items[{{Slot:{slot}b}}] "
                   f"run item replace block {at} container.{slot} with {item}")
    yield f"schedule function hearth:pantry_deliveries {DAY_TICKS}t replace"


def play_court():
    """Make a small, walkable public court with a turn at the entrance."""
    fence = "minecraft:oak_fence"
    yield fill((32, 65, 15), (39, 65, 15), fence)
    yield fill((32, 65, 23), (39, 65, 23), fence)
    yield fill((32, 65, 15), (32, 65, 23), fence)
    yield fill((39, 65, 15), (39, 65, 23), fence)
    yield setblock(39, 66, 17, "minecraft:oak_door[facing=east,half=upper]")
    yield setblock(39, 65, 17, "minecraft:oak_door[facing=east,half=lower]")
    yield fill((37, 65, 16), (37, 65, 19), fence)
    yield setblock(37, 65, 20, "minecraft:blue_carpet")
    yield "kill @e[type=minecraft:item_display,tag=hearth_at_play_court]"
    for name, x in (("red apple", 33), ("rye loaf", 34), ("wooden fox", 35), ("blue cloth", 36)):
        support, display = exhibit(KINDS[name], x, 21, "oak", "play_court")
        yield support
        yield display
    for x, word in ((33, "Apple"), (34, "Bread"), (35, "Fox"), (36, "Cloth")):
        yield sign(x, 22, word, rotation=8)
    stock = ','.join(f'{{Slot:{index}b,id:"minecraft:{food}",count:1}}'
                     for index, food in enumerate(("apple", "bread", "apple", "carrot") * 3))
    barrel = f"minecraft:barrel[facing=up]{{CustomName:{snbt_text('Play court pantry')},Items:[{stock}]}}"
    yield f"execute if block 33 65 19 minecraft:air run {setblock(33, 65, 19, barrel)}"


def maras_home():
    """Build a compact home where early attempts happen within reach of Mara."""
    wall = "minecraft:spruce_planks"
    yield fill((23, 64, 3), (31, 64, 12), "minecraft:oak_planks")
    yield fill((23, 65, 3), (23, 68, 12), wall)
    yield fill((31, 65, 3), (31, 68, 12), wall)
    yield fill((23, 65, 3), (31, 68, 3), wall)
    yield fill((23, 65, 12), (31, 68, 12), wall)
    yield fill((23, 69, 3), (31, 69, 12), "minecraft:spruce_slab")
    yield fill((23, 66, 5), (23, 67, 7), "minecraft:glass")
    yield fill((31, 66, 6), (31, 67, 8), "minecraft:glass")
    yield setblock(28, 66, 12, "minecraft:oak_door[facing=south,half=upper]")
    yield setblock(28, 65, 12, "minecraft:oak_door[facing=south,half=lower]")
    yield setblock(26, 68, 6, "minecraft:lantern[hanging=true]")
    yield setblock(29, 68, 10, "minecraft:lantern[hanging=true]")
    yield setblock(30, 65, 5, "minecraft:blue_bed[facing=north,part=head]")
    yield setblock(30, 65, 6, "minecraft:blue_bed[facing=north,part=foot]")
    yield setblock(30, 65, 8, "minecraft:yellow_bed[facing=north,part=head]")
    yield setblock(30, 65, 9, "minecraft:yellow_bed[facing=north,part=foot]")
    yield fill((25, 65, 7), (29, 65, 8), "minecraft:lime_carpet")
    yield "kill @e[type=minecraft:item_display,tag=hearth_at_maras_home]"
    for name, word, x in (("red apple", "Apple", 25), ("cloth ball", "Ball", 26),
                          ("picture book", "Book", 27), ("rye loaf", "Bread", 28)):
        yield from exhibit(KINDS[name], x, 9, "oak", HOME)
        yield sign(x, 10, word, rotation=8)
    yield sign(30, 11, "Home", rotation=8)
    stock = ','.join(f'{{Slot:{index}b,id:"minecraft:{food}",count:1}}'
                     for index, food in enumerate(("apple", "bread", "apple", "carrot") * 5))
    barrel = f"minecraft:barrel[facing=up]{{CustomName:{snbt_text('Home pantry')},Items:[{stock}]}}"
    yield f"execute if block 24 65 6 minecraft:air run {setblock(24, 65, 6, barrel)}"


def repair_floors(width, depth, sites):
    """Restore gaps in existing floors without replacing blocks already there."""
    for number, (location, enclosed, _) in enumerate(sites):
        if enclosed:
            x0, z0, x1, z1 = box(location.bounds)
            yield fill((x0, FLOOR, z0), (x1, FLOOR, z1), f"minecraft:{MATERIALS[number % len(MATERIALS)]}_planks keep")
    for z in range(-VERGE, depth + VERGE, 24):
        yield fill((-VERGE, FLOOR, z), (width + VERGE - 1, FLOOR, min(z + 23, depth + VERGE - 1)), FOUNDATION + " keep")


def export(root):
    root = Path(root)
    atlas_dir = root / "config/hearth"
    functions = root / "world/datapacks/hearth/data/hearth/function"
    functions.mkdir(parents=True, exist_ok=True)
    atlas_dir.mkdir(parents=True, exist_ok=True)
    pack = functions.parents[2]
    (pack / "pack.mcmeta").write_text(json.dumps({"pack":{"pack_format":48,"description":"Hearth, an authored learning town"}},indent=2)+"\n")
    width, height = [value * SCALE for value in WIDE_SIZE]
    overview = {"width":width,"depth":height,"level":FLOOR,"verge":VERGE,"places":[],"residents":RESIDENTS,
                "agenda":{name:[asdict(agenda) for agenda in schedule] for name,schedule in AGENDAS.items()},
                "kinds":len(KINDS),"serving_tables":list(SERVING_TABLES),"meal_pantries":list(MEAL_PLACES)}
    overview["prop_materials"] = {name: [f"minecraft:{item}" for item in materials]
                                  for name, materials in PROP_MATERIALS.items()}
    blocks = terrain(width,height)
    legacy = [(location, True, ROOM_STOCK[location.name]) for location in PLACES]
    next_districts = [(location,location.enclosed,location.stocks) for location in DISTRICTS]
    for index,(location,enclosed,families) in enumerate(legacy + next_districts):
        x,z = location.sign
        boundary = (x*SCALE,z*SCALE)
        commands,entry = household(location,boundary,families,enclosed,index)
        if location.name in COMMUNITY_PANTRIES:
            entry["containers"].append(list(COMMUNITY_PANTRIES[location.name]))
        if location.name == "School":
            entry["containers"].append(list(SCHOOL_SNACK_CUPBOARD))
        (functions / f"{key(location.name)}.mcfunction").write_text("\n".join(commands)+"\n")
        overview["places"].append(entry)
    overview["places"].append({"name":"Square","bounds":[27,14,39,23],"door":[30,65,18],
                                "notice":[31,65,20],"rooms":False,"containers":[[28,65,20], [33,65,19]],
                                "original_stock":["bread", "apple"]})
    portions = ",".join(f'{{Slot:{index}b,id:"minecraft:bread",count:1}}' for index in range(8))
    square = [sign(31,20,"Hearth","Town square"), sign(31,22,"Calendar"), setblock(28,65,20,"minecraft:air"),
              setblock(28,65,20,f'minecraft:barrel[facing=up]{{Items:[{portions}]}}'),
              *exhibit(KINDS["red apple"], 29, 21, "oak", "Square"),
              *exhibit(KINDS["green apple"], 28, 21, "oak", "Square"),
              *exhibit(KINDS["rye loaf"], 30, 21, "oak", "Square"),
              sign(29, 22, "Apple", rotation=8), sign(30, 22, "Bread", rotation=8),
              "function hearth:play_court",
              "difficulty easy"]
    (functions / "square.mcfunction").write_text("\n".join(square)+"\n")
    overview["places"].append(MARKET_COUNTER)
    overview["places"].append(ORCHARD_STANDS)
    overview["places"].append(RIVER_LANDING)
    overview["places"].append(POTTERY_PANTRY)
    overview["places"].append(EAST_SHELTER)
    for name, ((x, z), foods) in SERVING_TABLES.items():
        overview["places"].append({"name": name, "bounds": [x-1, z-1, max(tray_columns(name)), z+1], "door": [x, 65, z+1],
                                    "notice": [x-1, 65, z], "rooms": False, "containers": [], "original_stock": list(foods)})
    overview["places"].extend(PLAY_CUPBOARDS)
    (functions / "market_counter.mcfunction").write_text("\n".join(market_counter())+"\n")
    overview["places"].append({"name":HOME,"bounds":[23,3,31,12],"door":[28,65,12],"notice":[30,65,11],
                                "rooms":True,"containers":[[24,65,6]],"original_stock":["apple", "bread", "carrot"]})
    (functions / "maras_home.mcfunction").write_text("\n".join(maras_home())+"\n")
    (functions / "paths.mcfunction").write_text("\n".join(paths(width,height))+"\n")
    (functions / "surroundings.mcfunction").write_text("\n".join(surroundings(width, height))+"\n")
    (functions / "community_pantries.mcfunction").write_text("\n".join(community_pantries())+"\n")
    (functions / "pantry_deliveries.mcfunction").write_text("\n".join(pantry_deliveries())+"\n")
    (functions / "east_shelter.mcfunction").write_text("\n".join(east_shelter())+"\n")
    (functions / "hall_table.mcfunction").write_text("\n".join(hall_table())+"\n")
    (functions / "lighting.mcfunction").write_text("\n".join(town_lighting(overview["places"]))+"\n")
    (functions / "comparison_displays.mcfunction").write_text("\n".join(comparison_displays())+"\n")
    (functions / "reading_desks.mcfunction").write_text("\n".join(reading_desks())+"\n")
    (functions / "play_court.mcfunction").write_text("\n".join(play_court())+"\n")
    (functions / "repair_floors.mcfunction").write_text("\n".join(repair_floors(width, height, legacy + next_districts))+"\n")
    init = (
        "gamerule doMobSpawning false", "gamerule fallDamage false", "gamerule fireDamage false",
        "gamerule drowningDamage false", "gamerule mobGriefing false", "difficulty easy",
        "gamerule spawnRadius 0", "setworldspawn 27 65 6",
        f"forceload add {-VERGE} {-VERGE} {width + VERGE - 1} {height + VERGE - 1}",
        "schedule function hearth:construct 4s replace",
    )
    build = ["kill @e[tag=hearth_display]", "function hearth:surroundings", *blocks,
             *(f"function hearth:{key(location.name)}" for location, _, _ in legacy + next_districts),
             "function hearth:square", "function hearth:market_counter", "function hearth:maras_home",
             *orchard_and_water(), "function hearth:community_pantries", "function hearth:comparison_displays",
             "function hearth:reading_desks", "function hearth:pantry_deliveries", "function hearth:lighting",
             "kill @e[tag=hearth_resident]"]
    for name,(x,z) in RESIDENTS.items():
        pockets = ",HearthStock:[" + ",".join(display_stack(KINDS[toy]) for toy in MARA_TOYS) + "]" if name == "Mara" else ""
        build.append(f"summon hearth:resident {x}.5 {FLOOR+1} {z}.5 "
                     f"{{Tags:[\"hearth_resident\",\"hearth_{key(name)}\"],"
                     f"PersistenceRequired:1b,CustomName:{snbt_text(name)}{pockets}}}")
    build.append('say Hearth has opened.')
    (functions / "build.mcfunction").write_text("\n".join(init)+"\n")
    (functions / "construct.mcfunction").write_text("\n".join(build)+"\n")
    containers = sum(len(place["containers"]) for place in overview["places"] if place["name"] not in ("Square", HOME))
    shelter_stock = 3 + len(PORTABLE_SUPPLIES[EAST_CUPBOARD])
    full_cupboards = containers - len(COMMUNITY_PANTRIES) - 2
    overview["storage_items"] = full_cupboards * 27 + len(COMMUNITY_PANTRIES) * 24 + 40 + shelter_stock + 3
    (atlas_dir / "atlas.json").write_text(json.dumps(overview,indent=2,ensure_ascii=False)+"\n")
    return overview


def archive_life(root: Path, client: Path, learner: Path) -> Path:
    """Move all per-life data aside while keeping the assembled Minecraft runtimes."""
    existing_world = root / "world"
    lock_path = existing_world / "session.lock"
    if lock_path.is_file():
        with lock_path.open("r+b") as lock:
            try:
                fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as running:
                raise ValueError("Stop the Minecraft server before starting a fresh Hearth") from running

    archive = root.parent / "hearth-lives" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive.mkdir(parents=True)
    moved = []
    try:
        for source, name in ((existing_world, "world"), (root / "config/hearth", "hearth"),
                             (client, "body"), (learner, "learner")):
            if source.exists():
                destination = archive / name
                source.rename(destination)
                moved.append((source, destination))
        capture = archive / "body/capture.json"
        if capture.is_file():
            client.mkdir(parents=True, exist_ok=True)
            copy2(capture, client / "capture.json")
    except OSError:
        for source, destination in reversed(moved):
            destination.rename(source)
        raise
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world",type=Path)
    parser.add_argument("--fresh-life", nargs=2, type=Path, metavar=("CLIENT_BODY", "LEARNER"),
                        help="Archive the prior world, learner, and body data before generating a new Hearth")
    args = parser.parse_args()
    if args.fresh_life:
        try:
            archive = archive_life(args.world, *args.fresh_life)
        except ValueError as error:
            parser.error(str(error))
        print(f"Archived the prior life at {archive}")
    atlas = export(args.world)
    print(f"{len(atlas['places'])} places, {atlas['storage_items']:,} individually stocked items, {atlas['kinds']} kinds")


if __name__=="__main__":
    main()
