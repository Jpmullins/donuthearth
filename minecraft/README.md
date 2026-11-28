# Hearth in Minecraft

Hearth runs as a Fabric mod for Minecraft Java 1.21.1. The world pack builds a fixed town, an orchard and riverbank, and other places from [the Hearth catalogue](../hearth/town_content.py). Barrels contain individual items that can be taken, offered, and eaten. Mara, Iona, Nell, and Idris have custom bodies and appearances, with individual schedules, goals, and local observations. Luna can change the day’s plan when someone asks for help or wants to do something together. Existing tagged villagers migrate to these custom bodies on startup, retaining their names, positions, and contents of their inventories. Vanilla villagers are disabled in the Hearth overworld.

## Build and start

Use a Java 21 JDK and Gradle 8.10.2. Build the mod with `gradle -p minecraft build` from the repo root. The server and any client that needs Hearth’s learner bridge use the built mod and Fabric API `0.115.4+1.21.1`.

```bash
.venv/bin/python -m hearth.minecraft_world runs/minecraft-world
```

Start the Fabric server from that directory with its own save. Run `function hearth:build` once on the server console to construct and stock the town. The command rebuilds the town’s fixtures and starting stock when repeated. `hearth count` reads the current stock directly from the game. `hearth learner <profile>` assigns a connected player’s profile to the role of Ember.

For a fresh training life, stop the learner, resident process, client, and server first. Prepare the new save with `.venv/bin/python -m hearth.minecraft_world runs/minecraft-world --fresh-life runs/minecraft-client/config/hearth-agent runs/ember-minecraft`. The command archives the previous world, observer history, body state, and learner together in `runs/hearth-lives`. Start the new server, build the town, join with Ember, and start both learners and residents at the beginning of the new life. To continue an existing life, start its existing world and checkpoint together.

```bash
.venv/bin/python -m hearth.minecraft_residents \
  --server runs/minecraft-world --key /path/to/key-file \
  --microphone runs/minecraft-client/config/hearth-agent
```

The resident process sees nearby people and objects, what was heard, each adult's bodily sensations, their agenda, and their recent decisions. Mara can approach a visible Ember or search near where she last saw her. Residents take shorter pathfinding legs when a destination is beyond a single Minecraft route. A reach toward a resident registers as a gesture. A meal errand uses a reachable pantry and a real portion. Mara carries the portion back to Ember and offers it within reach. The game consumes the piece if Ember can eat and updates the native food meter. Mara remembers recent offers that were left untouched. The default resident voice service uses each character’s distinct AI-generated voice to read the lines from Luna. To use a local synthesizer, pass its executable with `--teacher-voice`.

To add the grounded meadow and stone boundary to an existing town, regenerate the data pack and run `reload` in the server console. Run `forceload add -16 -16 261 151`, then `function hearth:surroundings` once the chunks load. This leaves the town's existing buildings, residents, and stock in place.

`function hearth:community_pantries` adds stocked public cupboards at the Workshop, Market, Kitchen, Library, School, Garden, and Pottery. Run `function hearth:repair_floors` to fill gaps in the walking surface of an older save. Hearth's foundation is protected from learner mining, while actions above ground run through the usual Minecraft mechanics.

New lives begin beside Mara inside their home, just north of the Square. Their house has beds, a stocked pantry, and familiar objects with short signs nearby. The Square play court remains available for later outings. Residents can open and close wooden doors as they follow paths they choose. After updating an older save's data pack, `function hearth:maras_home` and `function hearth:play_court` build those locations.

Mara can take a reachable object off its display or from the floor, carry it in her hand, and set it down where Ember can reach. A spoken presentation waits until the object in her hand is in front of Ember with a clear line of sight. The Bakery lane and Music Room have public tables with apple, bread, and carrot portions that both Ember and the residents can handle. Mara can choose a two-object request when both items are present and she has previously named both with Ember. She stays for Ember’s response. The observer counts these presentations separately from pointing. When a resident counts a kind of food, they check the whole row and indicate the portions being counted. The presentation starts when the portions are in Ember's camera field and the sight line clears blocks and bodies. The review compares visibility during the line with the audible span recorded at her ears. Ember gets the ensuing first-person scene and localized speech through her senses.

Mara chooses nearby destinations for shared walks, with farther ones available when she hears Ember ask for them. She can walk and speak at the same time while carrying Ember. A brief crouch while being carried changes no mount state. Sustained crouch effort for 12 ticks lets Ember push down from a resident's arms. The Run review records when they reach a destination together and when Ember gets down. Residents can take food from a public tray they can see and reach during an ordinary meal errand, so they can eat near the people they are with.

Public gatherings rotate among existing tables, with days between gatherings for the residents' individual agendas. An eastern visit stays at the same table through multiple days. On selected gathering days the other residents are invited to meet the eastern host at that table. When residents have spent several turns discussing the same scene without taking another action, they can choose a new place to continue their work.

When Mara has a concrete thing to share and their other needs allow it, Luna chooses a short turn about an object Mara can show, offer, or see Ember handling. If Ember is looking elsewhere, Mara can first give a brief audible invitation to look. Ember chooses whether to turn, and the main line waits until the thing is in view. Mara gives Ember time to respond while the offer is still available. A tentative request from Ember can change the plan. The Run review records invitations to look, object-linked turns, and presentations that missed Ember’s view.

Each resident finishes the audio of their current line before starting another. Other people can speak nearby, and Ember hears the resulting mixture through the same ears.

Residents can compare two objects on nearby stands. The question waits until Ember can see both objects. A resident can give a brief audible invitation while Ember is looking elsewhere. If her position gives her too little room to see both, Mara can choose to carry her to a clear spot and set her down. Ember then decides where to look. The Run review records sustained looks and reaches after the question. The fixed samples stay in place for repeated questions. There are stands by Mara’s home, the Market, the Garden, the Orchard, the Pottery pantry, and the East shelter.

For a direct spoken choice such as “Could you touch the red apple?”, the resident can specify the requested object in the turn. The observer records which side that object occupied when the question began, the first sustained change of gaze, and the first reach after playback. No reach and interrupted trials have separate counts. Only the ordinary spoken line reaches Ember. These observations support testing both sides and different speakers, with repetitions needed to distinguish word use from a preference for one object or side.

The East shelter has a public cupboard, a serving table, and comparison stands. The sign records the opening number of portions, which can differ from the number still on the table. The Shelter Ledger gives examples of counting, checking a claim, and telling an invented story. Iona, Nell, and Idris take turns hosting. The Run review shows the variety of things named during recent visible exchanges.

A resident who has seen the portions change can tell Ember what they saw earlier and what is on the table now. The resident rechecks the current quantity on the real trays before speaking. If a food has run out, the resident waits until Ember can see the whole row, including the empty places. The Run review logs these comparisons of earlier and current observations separately.

`function hearth:lighting` adds lanterns in the houses and along the east lanes of an existing save. Residents wait until Ember can see the physical scene before a visual presentation. At a barrel, Ember can reach with an empty hand to take one real item from the front of its stock. With an occupied hand, she can put one item back if there is room. The Deck counts these transfers separately from eating.

## Observe and connect a learner

Open the Hearth Observation Deck. When it finds the Minecraft server’s observer state, it uses Minecraft for the world view. Play, Pause, Step, and Speed operate on Minecraft’s own clock.

Use **Listen live** to hear incoming stereo clips in Ember’s vicinity. **Replay Ember’s hearing** plays the most recent sound she collected from the mixed stereo signal. **Hear Ember’s voice** plays her latest vocalization by itself. The resources panel below her camera shows the native food meter, reserve, health, inventory, and the Hearth calendar. **Pop out** opens a window with just those readings. The observer has the inventory and exact meter values, and Ember’s sensory exchange contains only the resulting bodily signals.

Ember's food level, saturation, and exhaustion follow Minecraft's normal rules. Her felt hunger lags behind changes in the food meter. At zero food she can still look, reach, and vocalize, and another character can carry her. Walking and jumping return when she gets food. Adult Hearth bodies use a separate reserve with the same mobility constraint.

Hearth residents can take damage down to one health point. A resident carrying a passenger protects them from suffocation against blocks. The learner client pauses its sensory stream while recovering from a death on an older save.

When a resident eats, they bring the real item to their mouth. Their own nourishment changes when native item use finishes, and Ember can see the movement when she is there. Feeding Ember remains a separate caregiver action.

Ember starts with one-tick leg efforts and a small reserve. A few sustained attempts exhaust it, and rest restores it. Coordinated steps gradually increase capacity and allow longer efforts. She feels fatigue and reassuring touch as body sensations. Mara can respond to a nearby turn, reach, or vocal attempt with touch. Ember observes the resulting sensation through the same body stream. The observation deck distinguishes the world clock from learning encounters.

Ember senses how far her head is tilted. Between tilt efforts her head settles gently toward its resting angle. Looking higher or lower takes her own effort. Earlier recordings remain available for learning to predict sensations, and control updates use movement from the current body.

Run `.venv/bin/python -m hearth.minecraft_review --resident-log runs/minecraft-world/residents-home.log` alongside the live processes. Its minute reviews show whether the clock, sensors, learner, and resident decisions are progressing. They also record speech that reached Ember, Mara’s object-showing turns and reassuring touches, and repeated navigation failures. When Mara answers a sound, a steady look, or a reach toward her, the review shows what she answered, how long she took, and whether she was still holding something out. It counts replies with a receipt in Ember’s hearing stream. The reports are observer-side records and are not available to the learner.

An Ember client uses the mod with `-Dhearth.agent=true`. The optional Gradle launch profile `gradle -p minecraft -PhearthClient runClient` uses a loopback-only development server at port 25567. Its client directory is `runs/minecraft-client`. Keep any unauthenticated development server on loopback. A regular Minecraft account can connect to an authenticated server using the same mod.

The learner reads `config/hearth-agent/sense.json` for first-person pixels, sensed movement, contact, support, discomfort, and speech. Speech arrives as two-channel audio with direction and distance expressed in the signal. Recent clips are available by sequence in `hearth-agent/hearing`. The text sense contains UTF-8 bytes from the side of a sign within reach of the camera’s ray. Relative efforts go to `config/hearth-agent/effort.json` with a monotonically increasing `sequence`. The map, stock, and resident plans are in the server’s separate observer directory.

The public trays have printed labels. A resident can point to one and read it aloud after Ember looks at it. The learner archives print alongside a heard recording when its own camera sampled the same visible text throughout the sound. The Deck counts these recordings separately from the resident’s reading turns, so a lesson can be checked against what reached Ember’s senses.

Learning uses the camera's full 160 × 90 RGB frame. Older 80 × 45 recordings remain readable by repeating their existing pixels, so only new observations have the added detail.

The body can cycle to the previous or next quick slot and put down one copy from its current grip. The camera shows its own hand and any held object without the inventory HUD. The learned scores for selecting a slot, releasing, and starting or stopping sustained use compete in one hand choice. During active use, the body can continue or make a stop effort. Older trajectories with simultaneous hand efforts still teach sensory prediction, and their hand choices are excluded from the policy update.

The orchard, kitchen lane, and north meadow have shared tables with visible servings. Reaching for an occupied tray with an empty hand takes the real item. Empty trays are replenished on the daily delivery. Ember can feel hand contact and whether a held action is underway. Sustained reach can start use of the item she holds. While using it, she must stop that effort before switching or letting go. The timed observer review records completed native eating separately from meals provided by Mara.

Apples fall beneath the orchard trees and the trees along the lane. Ember can pick one up by walking to it, or reach down with an empty hand to take it directly. The observer records these two pickups separately from completed eating.

## Train Ember in this world

```bash
.venv/bin/python -m hearth.minecraft_ember \
  --client runs/minecraft-client/config/hearth-agent \
  --out runs/ember-minecraft
```

Start the learner with the client connected. Use Play to collect experience or Pause to inspect the same world. `--frames` sets the number of new acknowledged transitions to collect before exiting. The command starts from random weights on a new run and resumes from `ember.pt` on later runs. The saved experience windows contain the local senses and the learner's own issued efforts. `status.json` supplies the Deck's learning counters.

New runs can select model dimensions with `--width`, `--depth`, and `--context`. Existing checkpoints remember their architecture. The experimental 120.5M configuration uses width 768, 14 temporal layers, and 64 encounters. To warm up a fresh model from saved Hearth sensations and actions, supply `--replay-from` and a positive `--replay-updates`. Keep separate run directories for comparable checkpoints.

Four sensory encoders learn representations of color frames, bodily sensations, stereo sound, and seen bytes. A shared attention layer combines them with a representation of the previous effort. A temporal transformer integrates the latest encounters within the configured context window. The heads learn to anticipate representations of future experience, select relative motor efforts, and predict the next byte in encountered print. The motor sampler favors neutral head positions and lets a leg effort persist while the body senses free motion. If motion stops or a side contact occurs, the learned scores choose the next effort with the usual neutral bias. Hunger relief and reassuring touch reinforce earlier actions, with a small cost for increasing fatigue. The print objective uses bytes actually seen in the world. Hearing uses audio features produced from the wave without speech transcripts or word boundaries. Conversational expression, acquired skills, and generalization require separate live evaluation.

The acoustic prediction head uses recent experience and a short stretch of heard sound to predict a later change in Ember’s view. It trains the shared sensory and event representations that also drive her body. The Deck compares prediction error with the original sound, another sound from a different moment, and silence. These checks use new encounters before they enter the next training update.

The hearing buffer supplies audio 24 Hearth ticks after its original recording time. The Deck checks the acoustic predictor against both the original sound time and delivery time. A replay window can include a bodily response that occurred before the buffered audio was delivered. Motor updates still use the sensations and efforts in the order the live body received them. Run `.venv/bin/python -m hearth.minecraft_acoustic_trial --run runs/ember-minecraft` to compare prediction heads on earlier and later windows of the same recorded life with shared encoders frozen.

The mouth learns from the mixed stereo waveform that reaches Ember. An energy detector collects stretches of that waveform between pauses. Overlapping sounds stay together. Ember can use the timing of her own vocal effort to tell when an event may include her voice. A neural acoustic encoder groups short intervals, and a causal transformer learns how those intervals continue. It trains on short samples and stretches up to 3.84 seconds. A learned vocal policy can imitate a recently heard sound or make a new sound. Hearth reassembles each complete vocal effort from small packets before emitting it as one sound. A separate head learns to generate short mouth movements from the view at the onset of a heard sound. It scores held-out encounters against shuffled views and a generic sound before making that form of recall available. Nearby residents can respond to the resulting sound, and Ember hears her own voice through the same audio exchange. Only sounds encountered in the current life are practiced in a fresh run.

The hearing buffer groups sounds across pauses shorter than 0.4 seconds. Recent camera views remain available for a fixed interval of Hearth time, so changing the capture rate does not shorten the visual context kept for an audible turn.

Scene and speech practice draws part of each batch from a rotating selection of short stretches of Ember's older recordings, sampled across her life. The latest encounters remain available for checking predictions on new experience. Rehearsal uses the camera views and sound Ember actually recorded, and each older excerpt starts with its own conversational context.

When Ember feels a new grip settle close to a recorded sound, rehearsal can also use the camera view of what she held. Switching to a pocket item, a grip released before it settles, and a recording with several possible pickups are excluded from this selection. The Deck counts these recordings and compares sight-to-sound matching with and without the held view on the same recent encounters.

Part of the learner's auditory replay budget goes to sequences where a heard stretch precedes positive bodily feedback, provided Ember's intervening actions were acknowledged in the same experience. The replay includes her actual senses before and after the sound. The Deck shows how many such sequences each update sampled and how many were available.

Sight and sound training pairs are drawn from Ember's camera and ears. Recordings that overlap in heard time or have almost identical acoustic contours are excluded as negative examples for each other. The Deck shows both the original retrieval check and the check with those ambiguous comparisons excluded, alongside its chance score. These checks measure scene and sound association. Spoken requests and Ember's actions in Hearth provide separate evidence of word understanding.

`.venv/bin/python -m hearth.minecraft_alignment_trial --run runs/ember-minecraft --events runs/minecraft-world/config/hearth/events.jsonl --output runs/hearth-alignment-trial.json` compares utterance averaging with matching short stretches of sound. Add `--nearby` to test including recordings made close together as distractors. The trial trains new heads on earlier episodes and evaluates them on later ones. The shared camera and ear encoders have already learned from the live run. The observer's object names are used only to score the later two-choice examples.

The same trial accepts `--detail` to include earlier visual features that preserve small image details. Mara can also give Ember a reassuring touch when she keeps looking at a held object after hearing Mara speak. The Deck counts those looks and touches as observable actions during a lesson.

Pass `--resident-log runs/minecraft-world/residents-home.log` to require a complete isolated name in Ember's recording. The trial also counts comparisons between voices. It takes two scenes from one resident's presentations and uses later or earlier recordings of both names by the same other resident. The two audio choices share a voice, so matching the resident's voice alone cannot solve the comparison.

The report includes how many distinct audio pairs those comparisons use. Add `--focus-on-change` to compare the same model with and without close-ups of locally changing camera regions from the same recordings. A nearby resident can point to and name an object someone else is offering when it is in Ember’s view. After a witnessed handoff, the resident can still name that very object while they see Ember holding it.

The mixed stereo recordings and their vocal checkpoints are stored under `voice-mixed` in the learner's output directory. Upgrading an existing life starts the vocal components from fresh weights and resumes the main model from its existing checkpoint.

Residents can use the local `hearth-audio-runtime` recognizer to listen to Ember’s emitted waveforms. Only residents within earshot receive a tentative hearing, once the sound finishes. The learner hears the residents’ spoken responses through its ordinary audio stream.

## Accelerate data collection

Set the Observation Deck to **4×** and enable **Training capture** to synchronize the local learner client with the 80 Hz server. The Deck holds its last preview frame while the learner’s 160×90 camera samples every five client ticks. Turn off Training capture to resume the live preview. The learner client can also read `config/hearth-agent/capture.json` with `senseStride` and `displayStride` in client ticks and `clockFollowsServer` for loopback operation. Keep the packet’s frame and tick fields as recording metadata. Use the pixels and bodily signals as learner inputs.

Measure the server and learner camera independently on a connected client with the following command.

```bash
.venv/bin/python -m hearth.minecraft_capture \
  --server runs/minecraft-world --client runs/minecraft-client \
  --out runs/minecraft-world/capture-benchmark.json
```
