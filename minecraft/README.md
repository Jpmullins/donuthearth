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

The resident process sees what each resident can see or hear nearby, their own bodily sensations, their agenda, and their recent decisions. Mara can approach a visible Ember or look where she last saw her. Movement goes through Minecraft's navigation. Feeding requires Mara to carry a piece of food and be within reach of Ember. The game consumes the piece and updates Ember's actual hunger meter.

To add the grounded meadow and stone boundary to an existing town, regenerate the data pack and run `reload` in the server console. Run `forceload add -16 -16 261 151`, then `function hearth:surroundings` once the chunks load. This leaves the town's existing buildings, residents, and stock in place.

## Observe and connect a learner

Open the Hearth Observation Deck. When it finds the Minecraft server’s observer state, it uses Minecraft for the world view. Play, Pause, Step, and Speed operate on Minecraft’s own clock.

An Ember client uses the mod with `-Dhearth.agent=true`. The optional Gradle launch profile `gradle -p minecraft -PhearthClient runClient` uses a loopback-only development server at port 25567. Its client directory is `runs/minecraft-client`. Keep any unauthenticated development server on loopback. A regular Minecraft account can connect to an authenticated server using the same mod.

The learner reads `config/hearth-agent/sense.json` for first-person pixels, sensed movement, contact, support, discomfort, and speech. Speech arrives as two-channel audio with direction and distance expressed in the signal. Recent clips are available by sequence in `hearth-agent/hearing`. The text sense contains UTF-8 bytes from the side of a sign within reach of the camera’s ray. Relative efforts go to `config/hearth-agent/effort.json` with a monotonically increasing `sequence`. The map, stock, and resident plans are in the server’s separate observer directory.

## Train Ember in this world

```bash
.venv/bin/python -m hearth.minecraft_ember \
  --client runs/minecraft-client/config/hearth-agent \
  --out runs/ember-minecraft
```

Start the learner with the client connected. Use Play to collect experience or Pause to inspect the same world. `--frames` sets the number of new acknowledged transitions to collect before exiting. The command starts from random weights on a new run and resumes from `ember.pt` on later runs. The saved experience windows contain the local senses and the learner's own issued efforts. `status.json` supplies the Deck's learning counters.

Four sensory encoders learn representations of color frames, bodily sensations, stereo sound, and seen bytes. A shared attention layer combines them with a representation of the previous effort. A temporal transformer integrates the latest 24 encounters. The heads learn to anticipate representations of future experience, select relative motor efforts, and predict the next byte in encountered print. The learner gets sensory changes and relief from discomfort as its initial reinforcement. The print objective uses bytes actually seen in the world. Hearing uses audio features produced from the wave without speech transcripts or word boundaries. Conversational expression, acquired skills, and generalization require separate live evaluation.

## Accelerate data collection

Set the Observation Deck to **4×** and enable **Training capture** to synchronize the local learner client with the 80 Hz server. The Deck holds its last preview frame while the learner’s 160×90 camera samples every five client ticks. Turn off Training capture to resume the live preview. The learner client can also read `config/hearth-agent/capture.json` with `senseStride` and `displayStride` in client ticks and `clockFollowsServer` for loopback operation. Keep the packet’s frame and tick fields as recording metadata. Use the pixels and bodily signals as learner inputs.

Measure the server and learner camera independently on a connected client with the following command.

```bash
.venv/bin/python -m hearth.minecraft_capture \
  --server runs/minecraft-world --client runs/minecraft-client \
  --out runs/minecraft-world/capture-benchmark.json
```
