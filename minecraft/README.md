# Hearth in Minecraft

Hearth runs as a Fabric mod for Minecraft Java 1.21.1. The world pack builds a fixed town, an orchard and riverbank, and other places from [the Hearth catalogue](../hearth/town_content.py). Barrels contain individual items that can be taken, offered, and eaten. Adult residents have proposed schedules, their own goals, and local observations. Their language model can change the day’s plan when someone asks for help or wants to do something together.

## Build and start

Use a Java 21 JDK and Gradle 8.10.2. Build the mod with `gradle -p minecraft build` from the repo root. The server and any client that needs Hearth’s learner bridge use the built mod and Fabric API `0.115.4+1.21.1`.

```bash
.venv/bin/python -m hearth.minecraft_world runs/minecraft-world
```

Start the Fabric server from that directory with its own save. Run `function hearth:build` once on the server console to construct and stock the town. The command rebuilds the town’s fixtures and starting stock when repeated. `hearth count` reads the current stock directly from the game. `hearth learner <profile>` assigns a connected player’s profile to the role of Ember.

```bash
.venv/bin/python -m hearth.minecraft_residents \
  --server runs/minecraft-world --key /path/to/key-file \
  --microphone runs/minecraft-client/config/hearth-agent
```

The resident process sees what each resident can see or hear nearby, their own bodily sensations, their agenda, and their recent decisions. Movement goes through Minecraft's navigation. Feeding requires Mara to carry a piece of food and be within reach of Ember. The game consumes the piece and updates Ember's actual hunger meter.

## Observe and connect a learner

Open the Hearth Observation Deck. When it finds the Minecraft server’s observer state, it uses Minecraft for the world view. Play, Pause, Step, and Speed operate on Minecraft’s own clock.

An Ember client uses the mod with `-Dhearth.agent=true`. The optional Gradle launch profile `gradle -p minecraft -PhearthClient runClient` uses a loopback-only development server at port 25567. Its client directory is `runs/minecraft-client`. Keep any unauthenticated development server on loopback. A regular Minecraft account can connect to an authenticated server using the same mod.

The learner reads `config/hearth-agent/sense.json` for first-person pixels, sensed movement, contact, support, discomfort, and localized speech recordings. Relative efforts go to `config/hearth-agent/effort.json` with a monotonically increasing `sequence`. The map, stock, and resident plans are in the server’s separate observer directory. The new body and world need their own learning runs.
