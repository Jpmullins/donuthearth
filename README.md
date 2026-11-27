# DonutHearth

Hearth is a continuing workshop. Ember and a caregiver work on canisters whose condition, location, and visibility change. Each participant gets its own evidence. A successful repair can require deliberate movement, sustained contact, and telling the other participant something it cannot see.

## Inspect a live workshop

```bash
.venv/bin/python -m hearth.inspector --life 0
.venv/bin/python -m hearth.inspector --conversation runs/english-conversation/ember.pt --access mixed
```

Open the address printed by the inspector. Play advances the simulator at the selected rate. Pause stops advancement. The step buttons and timeline let you examine earlier frames or advance one tick. The observer view shows the full scene. Ember's view shows her camera samples and bodily channels. The first command restores a life from the embodied checkpoint. The second opens a new workshop with a policy that decides when to send English reports.

The server binds to loopback by default. From a remote checkout, forward the port with SSH or choose a private interface address with `--host`. A non-loopback server prints a private link required for state and controls. To inspect a recorded trajectory without running a server, open a replay generated with `--record path.html`. The exported replay uses the same controls and recorded simulator states.

## Grounded workshop English

```bash
.venv/bin/python -m hearth.english --device cuda --out runs/english-workshop
.venv/bin/python -m hearth.english.listen --device cuda --ticks 4200000 --out runs/english-listener
.venv/bin/python -m hearth.english --resume runs/english-workshop/speaker.pt --new-combinations --out runs/english-new-experiences
.venv/bin/python -m hearth.english.converse --device cuda --ticks 460000
.venv/bin/python -m hearth.english.converse --evaluate runs/english-conversation/ember.pt --seed 422167 --evaluate-worlds 288
```

The speaker starts from random weights and a raw byte interface. It learns to predict English that the caregiver actually utters while Ember is acting in the workshop. It then produces its own text, hears the caregiver's response, and trains on the ensuing physical consequences. The listener receives the bytes the caregiver actually sent and learns motor adjustments from the same workshop outcomes. Both reuse earlier learned movement and grip skills. The caregiver knows the workshop's English convention. Its parser, world truth, and evaluation scores stay outside Ember's input.

A new language learner starts with no English vocabulary or grammar. The text sense delivers a stream of token IDs. The current encoding uses raw byte values and transport markers. Ember starts with untrained representations for those IDs and learns what patterns in the stream do. Recognizing letters or words, finding their boundaries, and using expressions in shared situations are learned abilities. The same rule applies to new language architectures. Start their language weights fresh, including the ear, writer, and voice, and acquire English from encounters. Loading an English checkpoint is continued learning and should be described as such.

The conversation policy starts with the learned listener and writer. It continues learning movement, interpretation, and when to send a report while the writer generates the report from recent sensory experience. Sending is a learned action available on every tick. It carries a small effort cost. The current repertoire covers English canister reports and the caregiver's replies. The blue-jammed combination was withheld from initial speaker training and acquired through further encounters.

### Audible English

The caregiver can accompany text with audible examples from eSpeak NG. Ember's audio motor learns from the paired sounds and expressions. Its neural controller produces changing frequency-band drives. A fixed oscillator bank renders these drives into a waveform. When the caregiver has an independent speech recognizer, it acts on the resulting waveform. The auditory version of Ember learns to associate the caregiver's recorded sounds with the impressions it previously learned from text. During the auditory workshop, the sensory stream includes the sound and omits the caregiver's text.

```bash
.venv/bin/python -m hearth.english.speak --device cuda --teacher-voice /path/to/espeak-ng --steps 1800
.venv/bin/python -m hearth.english.ear --device cuda --teacher-voice /path/to/espeak-ng
.venv/bin/python -m hearth.english.air --conversation runs/english-auditory/ember.pt --teacher-voice /path/to/espeak-ng --recognizer /path/to/whisper-cli --recognizer-model /path/to/ggml-base.en.bin --worlds 128
.venv/bin/python -m hearth.inspector --auditory runs/english-auditory/ember.pt --voice runs/english-voice/voice.pt --teacher-voice /path/to/espeak-ng --recognizer /path/to/whisper-cli --recognizer-model /path/to/ggml-base.en.bin
```

### Finding replenishment

The replenishment port is visible from Ember's camera. She has to travel to it and maintain contact to take in a supply. The simulation tracks the reserve privately. Ember feels a bodily sensation that changes as her reserves fall or recover. The curriculum initially moves the supply port closer and then gradually farther away. A matched evaluation physically blocks the flow while leaving the port and contact experience intact.

```bash
.venv/bin/python -m hearth.english.converse --resume runs/english-conversation/ember.pt --manual-supply --ticks 1100000 --out runs/english-with-supply --seed 346897
.venv/bin/python -m hearth.english.converse --resume runs/english-with-supply/ember.pt --manual-supply --near-supply-ticks 500000 --ticks 1600000 --out runs/english-supply-curriculum --seed 751432
```

## Pointing and language in the shared workshop

The pointing bench has two fittings with the same appearance. The caregiver can see the fault from its side. Its lamp can light either fitting, and “this one” refers to the lit fitting. The hose latches onto the first fitting Ember grips. Repair still requires the right movement and sustained pressure. The spoken request and the light are independently reversible, and the inspector can replay the same opening with either cue changed.

During observation, Ember hears the caregiver speak and then sees the caregiver reach the fitting and reveal the fault. She trains to predict the resulting camera view from her current senses. When she works from behind the divider, her predicted view informs her motor policy. The actor can see the original camera view, hear the caregiver, and feel her body. The inspector’s **Anticipation** tab shows the learned prediction. Grip and repair decisions are trained through actual workshop consequences.

```bash
.venv/bin/python -m hearth.english.anticipation --device cuda --ticks 1650000
.venv/bin/python -m hearth.english.reference_voice --device cuda --teacher-voice /path/to/espeak-ng
.venv/bin/python -m hearth.inspector --reference runs/english-attention-audio/ember.pt --teacher-voice /path/to/espeak-ng
```

In mixed work the caregiver sometimes needs Ember to report a fault it cannot see. A byte-generating writer learns the caregiver’s way of describing shared situations. Movement, listening, and the decision to send a report then train together. The mixed audio test gives the caregiver a recording of Ember’s emitted wave, and gives Ember an acoustic view of the caregiver’s utterance.

```bash
.venv/bin/python -m hearth.english.reporting --device cuda --ticks 1800000 --out runs/english-indexical-curriculum --seed 692341
.venv/bin/python -m hearth.english.speak --indexical runs/english-indexical-curriculum/ember.pt --rehearse runs/english-conversation/ember.pt --device cuda --teacher-voice /path/to/espeak-ng --steps 2350 --out runs/english-indexical-voice
.venv/bin/python -m hearth.english.report_voice --teacher-voice /path/to/espeak-ng --recognizer /path/to/whisper-cli --recognizer-model /path/to/ggml-base.en.bin
```

The caregiver can also ask what Ember sees when its own view is blocked. The question carries no description of either fitting. Continued training lets Ember learn when an answer helps the work. The mixed workshop can then require finding replenishment as well as coordinating repairs.

```bash
.venv/bin/python -m hearth.english.reporting --resume runs/english-indexical-curriculum/ember.pt --device cuda --ticks 1650000 --report-warmup 0 --questions 0.82 --seed 480319 --out runs/english-indexical-questions
.venv/bin/python -m hearth.english.reporting --resume runs/english-indexical-questions/ember.pt --device cuda --ticks 2300000 --report-warmup 0 --questions 0.82 --manual-supply --near-supply-ticks 600000 --seed 164086 --out runs/english-indexical-supply
```

The Spark checkout has the caregiver’s audio tools under `runs/hearth-audio-runtime`. The combined run uses them for the caregiver’s voice and hearing, alongside Ember’s learned audio motor and replenishment policy.

```bash
.venv/bin/python -m hearth.inspector \
  --indexical runs/english-indexical-supply-audio/ember.pt \
  --voice runs/english-indexical-voice-refined/voice.pt \
  --teacher-voice runs/hearth-audio-runtime/espeak-ng \
  --recognizer runs/hearth-audio-runtime/whisper-cli \
  --recognizer-model runs/hearth-audio-runtime/ggml-base.en.bin \
  --seed 712934
```

### Local LLM caregiver

The caregiver can take its turns through a local chat model. Hearth describes the visible signs on its side of the divider, the lamp, the hose, and what it heard from Ember. The model chooses what to say, where to move or point, and which tool to use. Hearth applies those choices through the workshop's physical rules. Until a caregiver with a blocked view hears a report, it can speak and point while its repair tools stay idle. Ember experiences the caregiver's voice and physical actions through her usual senses.

On the Spark, the LLM caregiver uses Qwen2.5-3B through `llama-server`. Both run locally, and the chat endpoint listens on loopback.

```bash
runs/hearth-caregiver-runtime/llama-server \
  --model runs/hearth-caregiver-runtime/qwen2.5-3b-instruct-q4_k_m.gguf \
  --alias qwen2.5-3b --host 127.0.0.1 --port 8891 --threads 8 --parallel 1 --ctx-size 4096 --no-webui
```

Add `--caregiver-llm http://127.0.0.1:8891/v1 --caregiver-model qwen2.5-3b` to the combined inspector command. The scripted caregiver is still available for the matched tests and for reproducing their training runs.

Use `--caregiver-openai --caregiver-model gpt-6-luna` to run the caregiver through OpenAI's Responses API. The inspector reads `OPENAI_API_KEY` by default, or a file supplied with `--openai-key-file`. Only the caregiver's observations and short dialogue history go to the model. Hearth runs the world, Ember, and the audio channel on the Spark.

## Four-fitting rack

The rack has a small and a large fitting of each color. Their positions change between jobs. The same four shapes appear to Ember whether the fault is visible or hidden by the divider. A successful repair still requires physical movement, a grip, and the right tool. Either size or color alone leaves two candidate fittings.

Ember learns to anticipate the visual effect that appears when the caregiver inspects a fitting. She then practices describing what she sees and choosing when to speak, with feedback from actual repairs. The first run withholds encounters where a large red fitting is jammed. The next run lets her experience that combination and includes Luna's descriptions of observed fittings. The matched tests independently swap size and color words while preserving the physical rack.

```bash
.venv/bin/python -m hearth.english.inventory_training --device cuda --worlds 128 --ticks 1830000
.venv/bin/python -m hearth.english.inventory_caregiver --key /path/to/key-file
.venv/bin/python -m hearth.english.inventory_caregiver --new-description --key /path/to/key-file --count 22 --seed 11522 --out runs/english-inventory/luna-new-forms.json
.venv/bin/python -m hearth.english.inventory_training \
  --resume runs/english-inventory/ember.pt --include-withheld \
  --forms runs/english-inventory/luna-forms.json --forms runs/english-inventory/luna-new-forms.json \
  --device cuda --worlds 128 --watching 1150 --writing 1650 --repair-feedback 30 \
  --ticks 1450000 --seed 493806 --out runs/english-inventory-adapted
```

The audible checkpoint uses the sound of the same shared work. The wave trials test receiving and sending audio, including a separate option for live Luna pilots.

```bash
.venv/bin/python -m hearth.english.inventory_audio --inventory runs/english-inventory-adapted/ember.pt \
  --forms runs/english-inventory/luna-forms.json --forms runs/english-inventory/luna-new-forms.json \
  --include-withheld --device cuda --steps 2750
.venv/bin/python -m hearth.english.inventory_audio --inventory runs/english-inventory-adapted/ember.pt \
  --forms runs/english-inventory/luna-forms.json --forms runs/english-inventory/luna-new-forms.json \
  --include-withheld --device cuda --motifs --steps 4000 --out runs/english-inventory-motifs
.venv/bin/python -m hearth.english.speak --inventory runs/english-inventory-adapted/ember.pt \
  --forms runs/english-inventory/luna-forms.json --forms runs/english-inventory/luna-new-forms.json \
  --rehearse runs/english-conversation/ember.pt --resume-voice runs/english-indexical-voice-refined/voice.pt \
  --device cuda --teacher-voice runs/hearth-audio-runtime/espeak-ng --steps 4200 --learning-rate 0.00058 \
  --encounters 6500 --out runs/english-inventory-voice --seed 582792
.venv/bin/python -m hearth.english.speak --inventory runs/english-inventory-adapted/ember.pt \
  --forms runs/english-inventory/luna-forms.json --forms runs/english-inventory/luna-new-forms.json \
  --rehearse runs/english-conversation/ember.pt --resume-voice runs/english-inventory-voice/voice.pt \
  --device cuda --teacher-voice runs/hearth-audio-runtime/espeak-ng --steps 3400 --learning-rate 0.00035 \
  --encounters 6500 --out runs/english-inventory-voice-refined --seed 582792
.venv/bin/python -m hearth.english.inventory_trials --inventory runs/english-inventory-motifs/ember.pt \
  --voice runs/english-inventory-voice-refined/voice.pt --worlds 144 --out runs/english-inventory-motifs/wave-metrics.json
.venv/bin/python -m hearth.inspector --inventory runs/english-inventory-motifs/ember.pt \
  --voice runs/english-inventory-voice-refined/voice.pt --teacher-voice runs/hearth-audio-runtime/espeak-ng \
  --recognizer runs/hearth-audio-runtime/whisper-cli --recognizer-model runs/hearth-audio-runtime/ggml-base.en.bin \
  --seed 712934 --caregiver-openai --openai-key-file /path/to/key-file
```

The last command opens the live rack with Mara, a Luna caregiver. Mara chooses her current goal and how much help to offer. She can repair, wait while Ember tries, or walk to a fitting and open its inspection cover so Ember can see its physical condition. Her latest goal and observations from the last three jobs are carried into the next job. The inspector shows her current goal and activity in Observer view. Ember receives the resulting speech and physical changes through her usual senses. This live session uses Ember's trained checkpoint. The matched training and evaluation commands above still use their recorded or scripted sources.

## Fresh language learner with attention

The new learner attends to recorded camera samples, bodily sensations, and the sound of Mara's actual turns. It learns what a fitting might look like after an inspection and practices generating a description from the inspection it saw. Its writer receives raw bytes as examples. Its ear gets the sound and is trained against a later camera view. All language weights start fresh. A separate body learns the rack in silence from physical feedback. The voice learns how to form sound from the caregiver's examples.

`experience_data` records live Luna demonstrations. Its replay mode repeats those demonstrations with the fitting in a different place. Held-out episodes come from different Luna turns and layouts. `experience_trials` compares first grips and repairs for ordinary, muted, and swapped recordings. Its speech test sends the learned voice's waveform through an independent recognizer. These are guided trials. The model still needs to learn when to volunteer a report during a continuing exchange.

Use `experience_data --replay ... --already-visible` for practice describing a fault that was visible from the beginning. Pass those recordings to `experience_training --visible-encounters` alongside the original inspections. The writer then sees both kinds of encounters while the ear still learns to anticipate an upcoming inspection.

```bash
.venv/bin/python -m hearth.english.experience_data --key /path/to/key-file --seed 505800 --count 240 \
  --out runs/ember-experience/orientation-train.npz
.venv/bin/python -m hearth.english.experience_data --key /path/to/key-file --seed 721312 --count 72 \
  --out runs/ember-experience/orientation-test.npz
.venv/bin/python -m hearth.english.experience_data --replay runs/ember-experience/orientation-train.npz \
  --seed 1617520 --repetitions 20 --out runs/ember-experience/repeated-inspections.npz
.venv/bin/python -m hearth.english.experience_training --encounters runs/ember-experience/repeated-inspections.npz \
  --held-out runs/ember-experience/orientation-test.npz --device cuda --steps 2650 --batch 40 \
  --voice-steps 2200 --out runs/ember-experience/local-attention
.venv/bin/python -m hearth.english.experience_motor --device cuda --out runs/ember-experience/silent-rack
.venv/bin/python -m hearth.english.experience_data --key /path/to/key-file --seed 2126988 --count 72 \
  --out runs/ember-experience/check-scenes.npz
.venv/bin/python -m hearth.english.experience_trials --episodes runs/ember-experience/check-scenes.npz \
  --checkpoint runs/ember-experience/local-attention/ember.pt --body runs/ember-experience/silent-rack/body.pt \
  --voice runs/ember-experience/local-attention/voice.pt --out runs/ember-experience/wave-trials
.venv/bin/python -m hearth.inspector.experience --episodes runs/ember-experience/orientation-test.npz \
  --checkpoint runs/ember-experience/local-attention/ember.pt --body runs/ember-experience/silent-rack/body.pt \
  --out runs/ember-experience/guided-replay.html
```

Use `--report path/to/voice.pt --key /path/to/key-file` in place of `--episodes` to record a live report trial. Mara has the blocked view and listens to Ember's sound through the independent recognizer. The trial gives Ember one opportunity to speak after observing the rack, then lets the pair act on what Mara heard. Observer view shows the recognizer's interpretation beside what Ember intended to say.

## Continuous hearing

Sound advances in 125 ms slices of simulated time. Ember's microphone retains recent frequency samples without speaker or turn markers. Earlier speech and pauses can occupy the same history as the current words. The streaming learner starts fresh and trains to anticipate the view an inspection will reveal. Its writing practice can include unrelated earlier speech. The inspector can play what reached the microphone and show recent sound next to the camera samples.

Pass `--grouping adaptive` to train a fresh ear that pools shorter and longer spans of sound. A short span can shift or widen based on nearby sound, and longer spans combine the short ones. The ear uses audio to recover missing sound and to anticipate changes she can see. The writer separately practices producing raw bytes. `--grouping fixed` trains a control with the same two timescales and fixed pooling weights. The spans have no phoneme, word, or sentence labels. Observer view shows where both levels pool sound on the same clock as the microphone display. The learned representations can be tested through `stream_trials` by holding the rack and preceding audio constant while swapping or removing the current speech. `--voice-variant en-us+f2` changes the caregiver's synthesized timbre for a separate test.

```bash
.venv/bin/python -m hearth.english.stream_training --encounters runs/ember-experience/repeated-inspections.npz \
  --visible-encounters runs/ember-experience/visible-train.npz --held-out runs/ember-experience/check-scenes.npz \
  --device cuda --steps 2700 --batch 36 --surrounding-speech --out runs/ember-stream/surrounding-speech
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-stream/surrounding-speech/ember.pt \
  --body runs/ember-experience/silent-rack/body.pt --key /path/to/key-file
```

The grouping comparison uses the same recorded inspections for both learners. `--recent-event` varies how far the current utterance has progressed when Ember samples it.

```bash
.venv/bin/python -m hearth.english.stream_training --encounters runs/ember-experience/repeated-inspections.npz \
  --visible-encounters runs/ember-experience/visible-train.npz --held-out runs/ember-experience/check-scenes.npz \
  --device cuda --steps 3200 --batch 36 --surrounding-speech --recent-event --grouping adaptive \
  --out runs/ember-grouping/adaptive-recent
```

Use `--record path.html` to save a replay. In a recorded speaking trial, `--access ember --voice path/to/voice.pt --rehearse-at 13` gives Ember one opportunity to report what she sees. Her emitted sound reaches Mara over several ticks. The recognizer receives that sound after the transmission. The timer in this trial supplies the speaking opportunity. Spontaneous timing is a separate learning problem.

### Learning whether to speak

`turn_training` runs matched openings where Ember gets a practice opportunity or stays quiet. Each trial uses Mara's real decisions and Ember's own rendered sound. When Mara encounters exactly the same view and conversation in both branches, the trial reuses that response within the pair. The target for the speech decision is the difference in experienced results, including the effort to speak. Its inputs are Ember's camera and bodily history, sound history, and a trace of her own recent speaking.

```bash
.venv/bin/python -m hearth.english.turn_training \
  --checkpoint runs/ember-stream/surrounding-speech/ember.pt --body runs/ember-experience/silent-rack/body.pt \
  --voice runs/ember-experience/clear-voice/voice.pt --key /path/to/key-file \
  --out runs/ember-stream/turn-practice --count 48 --held-out 18
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-stream/surrounding-speech/ember.pt \
  --body runs/ember-experience/silent-rack/body.pt --voice runs/ember-experience/clear-voice/voice.pt \
  --speech-policy runs/ember-stream/turn-practice/speech.pt --key /path/to/key-file --access mixed
```

The speech policy chooses its opportunities in the second command. The voice starts one utterance when that motor drive rises. Use `turn_training --immediate` to collect additional examples of speaking before listening and repeating a report as soon as the voice is free. The `--practice` option combines saved comparisons so the policy can use both kinds of experience. The current live experiment uses `runs/ember-stream/speech-policy/speech.pt`, trained on 182 matched speaking decisions from the two sets of trials.

### Asking for a missing detail

An inspection window can show Mara two details of the damaged fitting without showing its location. Ember can see the rack. Mara may ask for the missing detail and then bring the tool to the indicated fitting. Observer view shows the clues visible through Mara's window.

`question_data` records question and answer demonstrations from actual inspections. `question_training` continues the stream learner's writing from those examples. Its answer pathway learns from the sound of the question and Ember's recent camera and body observations. Matched exercises reuse a question about physically different fittings so that the correct answer changes. The answer pathway has its own learned hearing layers. The existing motion and anticipation layers remain available for workshop activity.

```bash
.venv/bin/python -m hearth.english.question_data --key /path/to/key-file \
  --count 108 --seed 608411 --out runs/ember-dialogue/training-questions.npz
.venv/bin/python -m hearth.english.question_data --key /path/to/key-file \
  --count 27 --seed 902277 --out runs/ember-dialogue/held-out-questions.npz
.venv/bin/python -m hearth.english.question_training --checkpoint runs/ember-stream/surrounding-speech/ember.pt \
  --questions runs/ember-dialogue/training-questions.npz --held-out runs/ember-dialogue/held-out-questions.npz \
  --reports runs/ember-experience/visible-train.npz --out runs/ember-dialogue/paired-answers --steps 3250
```

Use `--inspection mixed` on the streaming inspector to vary which detail Mara needs. `question_trials` checks the intended answer, what Mara recognized, and whether the fitting was repaired. Its scheduled-answer condition gives Ember one opportunity when the question has reached her microphone. Its learned condition supplies no speaking schedule.

`answer_readiness` trains the speaking decision for these lessons. It gives the answer writer silence, partial audio, and complete audio from the same encounters and checks when its proposed answer would be faithful to the question and scene. This is supervised practice for deciding when to answer. The live trial still sends Ember's learned voice through the microphone and lets Mara decide what to do with what she heard.

`turn_training --inspection mixed` practices choosing when to answer in this setting. It compares an early attempt, an opportunity after the audible question, and silence. At playback, the learned policy receives sensory history and recent motor activity. The observer can see Mara's clues alongside what she actually heard.

### Speaking about the supply port

In `--care assisted`, Mara can choose to walk to the port and hold its handle. Ember has to move there and grip to draw supply. Her camera and private bodily sensation are available throughout. Mara has her own view of contact and flow and can ask Ember how she feels. Only Observer view shows the exact reserve.

`care_motor` continues the body's training on open ports. `care_data` records questions about three experiences with matched camera and grip samples: relief, continued discomfort, and prior comfort. `care_training` continues the dialogue learner on those examples. `care_trials` compares live assisted workshops with and without Ember's speech. That comparison measures the exchange as a whole, including the caregiver's movement and the timing of contact.

```bash
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-care/language/ember.pt \
  --body runs/ember-care/body/body.pt --voice runs/ember-care/voice/voice.pt \
  --speech-policy runs/ember-care/speech-policy/speech.pt --care assisted --access shared --key /path/to/key-file
```

### One workshop for repairs and care

`--care assisted --inspection mixed` gives Mara both the supply handle and the limited inspection window. She chooses when to ask about the fitting, help at the port, or return to the repair. Ember's grouped ear handles both kinds of questions. `care_training --inspections` practices anticipation alongside dialogue so the same ear retains both abilities. `care_motor --assisted` offers physical practice holding a port while a helper walks over, with variable waits and the same supply mechanics as the live workshop.

```bash
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-shared-language/varied-learner/ember.pt \
  --body runs/ember-care/body/body.pt --voice runs/ember-care/voice/voice.pt \
  --speech-policy runs/ember-shared-language/varied-speaking/speech.pt --care assisted --inspection mixed \
  --seed 8138172 --key /path/to/key-file
```

`question_data --varied` and `care_data --varied` collect different questions about the same kinds of experience. Both commands can exclude exact questions in an independent test file using `--held-out`. `dialogue_audio` tests the actual sound emitted by Ember's voice by giving it to an independent recognizer. It can change Mara's synthesized timbre, mute her question, or pair the same question with a different physical scene. `answer_readiness --paired` practices when to speak using questions identical across compared physical scenes.

### Asking for help at the screened port

`--screened-port` hides contact and flow from Mara while she is on the work side. She can hear Ember across the screen and walk around to offer help. `request_data` replays Ember's own motor actions through three physical versions of a visit. Ember tries the port and feels no relief, feels relief, or was already comfortable. It also records the approach before she touches the port. The network learns when to volunteer speech from those sensed histories, with examples of English requests from the mentor. It uses the same grouped ear and writer as the other workshop lessons.

`request_trials` switches the learned request drive on and off in matched workshops. In both branches Mara chooses her own actions from what she can see and hear. `--near-port` is an alternative opening for testing the exchange close to the station. Ember still has to move to it and grip it. Observer view shows the screen and whether Mara has come around it.

`request_data --variable-grips` includes interrupted contact from the learned body. `request_training --drive-only` can use those visits to practice when to speak with the existing writer and acoustic motor. `care_motor --approach` practices reaching the port while Mara may be occupied with the fitting.

The learned request drive can select a learned internal state for the shared writer. This lets Ember practice initiating a request even while hearing Mara talk about a fitting. The internal state is produced by her own choice to speak from sensory evidence.

```bash
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-requests/learned-aim/ember.pt \
  --body runs/ember-care/body/body.pt --voice runs/ember-requests/aim-voice/voice.pt \
  --request-policy runs/ember-requests/learned-aim/request.pt \
  --care assisted --inspection mixed --screened-port --near-port --seed 4185741 --key /path/to/key-file
```

### Surveying neighbors on the rack

In a survey, Ember can see the four fittings in their actual order. Mara has a list of their shuffled plate labels and knows which repair tool the gauge calls for. She can ask Ember to describe the fitting just left or right of one she names. She can also walk over and inspect any plate. Her choices use what she hears and sees during the exchange.

`survey_data` records camera histories and optical demonstrations of the reference and its neighbors. `survey_training` learns the reference from the descriptions and the demonstrations. `survey_composition` additionally learns how audible directions relate to movement of attention and practices the same scan from either side. A learned choice sends the attended view to Ember's shared writer. The camera's order provides a spatial frame, and Ember learns the relation from the tutor's examples. Observer view shows the reference and neighbor that drew the model's attention.

`survey_training --only-evaluate` checks combinations of direction and reference withheld from training. It keeps the question fixed while exchanging the visible neighbors, and keeps the rack fixed while reversing the spoken direction. With `--voice`, the independent recognizer scores what it hears from Ember's acoustic motor. `survey_trials` separately compares live workshops with and without her voice.

`survey_enunciation` uses the listener's recognition of Ember's own waveform to choose clear demonstration replies for further practice. The learned writer produces the live replies.

```bash
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-survey/clear-replies/ember.pt \
  --body runs/ember-care/body/body.pt --voice runs/ember-survey/coached-voice/voice.pt \
  --speech-policy runs/ember-survey/turns/speech.pt --survey --survey-held --seed 17590612 --key /path/to/key-file
```

### Keeping track of what Mara meant

Mara can direct Ember’s attention to a fitting, make an aside, and ask something about it after the first utterance has left the microphone’s seven-and-a-half-second buffer. Ember’s grouped ear learns when a heard utterance is a reason to retain something from her camera and when another utterance calls for an answer. The lasting trace consists of features from the part of Ember’s view she attended to. Her writer combines this trace with the latest sound to answer about size, color, or both. The lesson uses audible examples and demonstration replies, and the model receives the camera and microphone streams while the world is running.

`followup_data` collects Mara’s practice turns. `followup_training` practices with camera histories from the survey rack and trains only the new memory and speaking components. It then runs the same listening and memory update at each tick on fresh layouts. In paired trials the camera, aside, and question stay the same while the earlier spoken direction changes. The test also omits the initial reference and can test a second reference replacing the first with `--corrections`. The independent listener scores what it can hear when the command includes `--voice`.

Observer view shows the tick when Ember last retained a view. Use the speed control or step through the microphone input and hear the exchange. With `--adaptive-followup`, Mara chooses her own goal and wording at each stage in the lesson. In `survey_trials --followup-lesson`, the same lesson turns run with and without Ember's voice, and Mara chooses her actions from her own view and what she actually heard.

```bash
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-followup/refined/ember.pt \
  --body runs/ember-care/body/body.pt --voice runs/ember-followup/voice/voice.pt \
  --survey --survey-held --followup-lesson runs/ember-followup/fresh-utterances.json \
  --adaptive-followup --key /path/to/key-file
```

### Holding a fitting together

Mara can ask Ember to hold a named fitting, ask her to hold the fitting they were already talking about, or ask her to let go. Ember practices these turns as sound. She learns when to keep listening and when to direct her attention toward a current part of the camera view. For a request such as “Can you hold it steady?”, the model can use the appearance retained from their earlier exchange to look for the same fitting again. The body receives a distribution of attention over the camera rays and current bodily sensations. Its motor outputs drive the same foot pads, leg muscle, and jaw as in the other workshops.

`work_body` first practices approach, grip, pressure, and waiting with visible training marks and physical repair feedback. `work_dialogue` collects Mara's turns, and `work_training` learns to interpret them from sound and real camera views. `work_replies` practices hearing when Mara wants a description and when she wants physical help. The live rack has no training marks. The hose connects while Ember grips a fitting and releases when she opens her jaw or moves away, so a mistaken grip can be corrected. Observer view marks where her body is directing the grip.

`work_trials` replays unfamiliar speech through the workshop microphone. It can change the named fitting on the same rack, or keep the later request identical and change the earlier reference after a long pause. It also checks ordinary talk, silence, and release. `survey_trials` with both work checkpoints compares live repairs against the earlier body and the same new body with Ember's replies silenced.

```bash
.venv/bin/python -m hearth.inspector.stream --checkpoint runs/ember-followup/refined/ember.pt \
  --body runs/ember-care/body/body.pt --voice runs/ember-followup/voice/voice.pt \
  --work-body runs/ember-cooperation/body-wait/body.pt \
  --work-attention runs/ember-cooperation/joint-context/attention.pt \
  --survey --survey-held --followup-lesson runs/ember-followup/fresh-utterances.json \
  --adaptive-followup --key /path/to/key-file
```

### Carrying spools on the handover rail

Hearth also has a rail where Ember can lift a spool, move with it and release it into a tray. Spool position, color and size vary, and the green and violet trays exchange sides between arrangements. A tray makes a clink when it receives a spool. Mara hears the clink from her side and can ask what Ember carried or where it went. Ember’s camera and sense of grip are available throughout. Observer view shows both the requested order and the physical result.

`delivery_body` practices carrying with two visible cues, sometimes with the destination indicated only after pickup. `delivery_training` learns from spoken examples to attend to both the spool and the tray. `delivery_guidance` continues the body’s practice with the attention produced by the trained listener. `delivery_reports` practices speaking about two separate moments in completed physical encounters. The robot’s runtime uses its senses to record what she gripped and what she saw when the tray made a sound.

`delivery_trials` runs held-out speech through the actual microphone and checks the first pickup and completed placement. It can hold the rail fixed and change one part of the spoken order. It also includes split pickup and destination requests, silence, and ordinary workshop talk. When a voice is supplied, the caregiver’s independent recognizer transcribes Ember’s emitted audio about the delivery.

Use **Speak to Ember** in the live inspector to take Mara’s turn. The words you enter are played through her voice in the room, and Ember hears the resulting waveform as time advances. **Restart** restores automatic Mara.

```bash
.venv/bin/python -m hearth.inspector.delivery --ear runs/ember-followup/refined/ember.pt \
  --mind runs/ember-delivery/situated/mind.pt --body runs/ember-delivery/aligned-body/body.pt \
  --voice runs/ember-delivery/clear-voice/voice.pt --key /path/to/key-file
```

### Learning handovers from publicly observable events

`public_handover` starts a fresh listener with raw sound samples and camera views. During practice Mara says what she wants and points her lamp. Ember learns to direct her attention by comparing the light in ordinary pictures before and during the gesture. Evaluation puts the lamp away and uses new wording, with both spools and tray sides varied.

`public_body` starts with a fresh motor policy. Practice rewards reflect visible changes in the lamp's position, sensed jaw load, and the sound of a spool landing. `public_reporting` records what the trained body saw at pickup and landing. A partner models answers based on those visible events using language contributed by Luna. Another partner asks questions without seeing the outcome. The reading and writing channels use raw bytes, and the acoustic motor trains on the sounds paired with these public utterances.

`public_report_trials` asks the same audible question after two different physical results and sends the resulting waveform to an independent listener. Its score includes whether Ember answered, whether the content matched what happened, and whether the spoken answer could be understood.

```bash
.venv/bin/python -m hearth.inspector.delivery --ear runs/ember-public-handover/first/ear.pt \
  --mind runs/ember-public-handover/grounded/mind.pt --body runs/ember-public-handover/body/body.pt \
  --voice runs/ember-public-handover/deliberate-voice/voice.pt --key /path/to/key-file --seed 6298552 --port 8825
```

Play runs a server-paced stream that carries the scene and its audio together. Pause, Step, and the timeline let you inspect a particular moment. Use **Speak to Ember** while the scene is running, or clear **Run when I speak** to queue a turn while paused.

### Observation deck

`hearth.inspector.deck` brings live sessions, Inside Ember, and saved training measurements together. The Town view shows Ember’s current activity beside the world clock, with her events below the map. Switch to Ember’s view for the local sensors. The deck pauses the active world when you switch views and keeps its history available when you return.

Start the inspector sessions, then supply a JSON object with their full links under `town`, `workshop`, and `inside`. The optional `naming` and `repair` keys mount the naming rail and older delivery session. Keep the file in `runs` so it stays outside version control.

```bash
.venv/bin/python -m hearth.inspector.deck --sessions runs/observation-deck/sessions.json --host 127.0.0.1
```

The [Minecraft runtime](minecraft/README.md) is the main world view when its observer is running. The deck keeps the research measurements and the language model explorer available alongside it.

### General English and the architecture explorer

`language_data` prepares separate reading and conversation streams of raw UTF-8 bytes, with whole documents held aside for evaluation. The first run reads articles from FineWeb-Edu and conversational examples from SmolTalk. The latter are synthetic examples of ordinary exchanges and language tasks. `language` starts a randomly initialized Transformer and predicts successive bytes. Its checkpoint is a separate learner that can be inspected while training continues. The handover inspector still uses its embodied workshop checkpoints. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)

`hearth.inspector.architecture` exports a self-contained [Inside Ember](ember_explainer.html) explorer. **Hearth exchange** captures a real handover's light, acoustic groups, motor attention, and event memories. **General English** shows attention weights and next-byte choices from a separate language checkpoint. The optional town checkpoints add **Hearth town**, with a market experiment that keeps a note fixed as three apples are moved away. You can cover the camera, inspect learned camera representations and byte choices, and listen to the actual waveform. With `--host`, the same checkpoints also run on new notes and text you type.

```bash
.venv/bin/python -m hearth.inspector.architecture \
  --ear runs/ember-public-handover/first/ear.pt --mind runs/ember-public-handover/grounded/mind.pt \
  --body runs/ember-public-handover/body/body.pt --voice runs/ember-public-handover/deliberate-voice/voice.pt \
  --town-walker runs/ember-town/steady/walker.pt --town-reader runs/ember-town/counterfactual/reader.pt \
  --town-voice runs/ember-town/voice-sentences/voice.pt --language runs/ember-language/expanded/language.pt \
  --out ember_explainer.html --host 127.0.0.1
```

### Hearth town

The square connects a workshop, market, library, and kitchen. Mara, Iona, Nell, and Idris have separate goals, starting places, and memories. Their Luna turns use nearby sights, audible conversations, and readable notes. Mara’s first responsibility is caring for Ember. She can check in, return to a place she last saw Ember, bring food, and guide Ember with a lantern. She can see whether Ember is moving when they are together. Ember’s bodily discomfort and Hearth’s reserve stay outside Mara’s view. A resident can carry stock through a door, change what another resident will see later, and leave a fallible public account. Physics and the camera keep running while a resident waits for a decision.

`town_walking` trains a fresh walking policy on local light and movement. Click the observer map to place a lantern within Ember's view, then use Play or Step. **Ember’s view** shows nearby light, sound, and readable signs. Reserve remains on the observer side. `town_reading` gives the byte model pairs of visible visits and public tutor exchanges. Its assessment checks counts, changes in stock, reported claims, and the count in an invented story. The paired claim condition shows two different physical outcomes with identical writing.

```bash
.venv/bin/python -m hearth.inspector.town --walker runs/ember-town/steady/walker.pt \
  --reader runs/ember-town/counterfactual/reader.pt --voice runs/ember-town/voice-sentences/voice.pt \
  --key /path/to/key-file --port 8827
```

With the reader loaded, **Write a note to Ember** places public writing next to her. The first lessons concern red apples and accounts about them. The town uses the acoustic motor to speak an answer and an independent listener to record what was heard. With `--ear runs/ember-town/hearing/best.pt`, **Speak nearby** can also reach Ember’s learned listener. Its only incoming signal is the local microphone. The inspector shows its inferred words next to the conversation so you can see mishearings. The reply reader still specializes in a narrow set of town questions.

| Pathway | Input and learned computation |
| --- | --- |
| Walking | A 9 by 9 camera image, a local brightness map, and sensed motion. A small neural network chooses an impulse. Hearth applies that impulse through the same physics used during practice. |
| Grounded reading | Two 9 by 9 camera images pass through two convolution layers with 40 and 72 channels. For each image the model makes nine regional vectors and one overall vector. These 20 learned vectors and the note bytes enter a causal Transformer that generates a reply. |
| Hearing | The local microphone produces 48 frequency bands every 12.5 ms. Six learned temporal filters and two bidirectional recurrent layers estimate raw bytes and whether a nearby turn invites a reply. The model practiced with written expressions paired with synthesized speech passed through the microphone. |
| Voice | A learned byte embedding and recurrent network encode the utterance. Attention connects that representation to positions in time, and convolution layers generate acoustic drives. The body renders those drives into sound. |
| Bodily sensing | Ember receives motion, jaw pressure, grip contact, discomfort, bumps, and taste. When she grips and eats in Hearth, the resulting sensation changes over multiple ticks. |

The motor practice in `hearth.town_motor` uses the same Town body. Its model learns to choose a movement impulse together with jaw pressure, and to predict a learned representation of the resulting experience. Rewards come from sensed taste, changes in discomfort, and contact with walls. The practice varies reachable objects and bodily conditions. This is an early body-learning experiment. The live town still uses the lantern walker.

### Learning a new spoken name

On the naming rail, Mara shines a lamp on a spool as she says its name. Ember can retain a pairing of the heard sound and the visible spool. The blind lets Mara move both spools out of Ember's sight. When Mara asks for one later, Ember must find it in the new arrangement and carry it using the same body. The name is represented by the sound Ember heard. The current voice can report where she put the spool in familiar English.

Use **Show a spool**, **Speak to Ember**, and **Rearrange** to give your own lesson. Use **Ember’s view** to see the camera, and slow down or advance a tick at a time. The optional `--name-memory` file saves Ember's learned sensory associations across visits.

`name_trials` checks new names after the teaching audio has passed out of the microphone's history. It can replay exactly the same speech while swapping which spool the lamp illuminates, turning the lamp off, or asking for a name the caregiver never taught.

```bash
.venv/bin/python -m hearth.inspector.delivery --ear runs/ember-followup/refined/ember.pt \
  --mind runs/ember-delivery/situated/mind.pt --body runs/ember-delivery/aligned-body/body.pt \
  --voice runs/ember-delivery/clear-voice/voice.pt --key /path/to/key-file \
  --name-hearing runs/ember-names/calibrated/hearing.pt --name-sight runs/ember-names/detailed/sight.pt \
  --name-lessons runs/ember-names/varied/names.json --name-memory runs/ember-names/live-memory.pt \
  --seed 3025515 --port 8823
```

## Train the embodied workshop baseline

Use Python 3.10 or newer, NumPy, and PyTorch. The workshop runs on the CPU and the model can train on a CPU or CUDA. The Spark experiments use PyTorch 2.13.0+cu130.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m hearth.embodied train --device cuda --ticks 12200000 --out runs/embodied-optical
.venv/bin/python -m hearth.embodied evaluate runs/embodied-optical/ember.pt --seed 712930 --out runs/embodied-optical/fresh-seeds.json
.venv/bin/python -m hearth.embodied demo runs/embodied-optical/ember.pt --access ember --jobs 4 --wav runs/embodied-optical/conversation.wav
```

The demo starts a fresh workshop with saved weights. It prints foot positions, jaw pressure, and heard or emitted tone bands. The optional WAV renders those recorded bands in stereo, with the caregiver on the left and Ember on the right.

### Continue learning

Checkpoints contain the world and each body's state, both layers of neural memory, model weights, the learned target encoder, the optimizer, and random streams. Resume on the device type that produced the checkpoint. The default uses a population of continuing workshops with shared weights and separate memories. `--worlds 1` starts a single workshop.

```bash
.venv/bin/python -m hearth.embodied train --device cuda --resume runs/embodied-optical/ember.pt --adapt --ticks 4800000 --out runs/embodied-optical-adapted
.venv/bin/python -m hearth.embodied train --device cuda --resume runs/embodied-optical/ember.pt --new-experiences --ticks 4600000 --out runs/embodied-optical-new-experiences
```

`--adapt` changes contact friction, jaw gain, and the voice's response to its motor voltage while the world and body continue. `--new-experiences` allows the combination of object and condition withheld during initial training to arise during shared work. `--partial-practice` separately tests a curriculum where a caregiver sometimes knows one part of the situation and needs to learn the other.

### What the model starts with and what she learns

- **Body.** A rail supports a two-foot body. One motor changes leg separation, two vary how hard each foot contacts the rail, and another drives the jaw. A constant drive reaches a posture. Traveling farther requires changing which foot has traction and coordinating that with extension and contraction. Grip has to last while the caregiver repairs the canister, and the canister's condition affects the pressure it tolerates. A voice motor produces pulses in acoustic bands. Ember can vary, repeat, or withhold pulses.
- **Experience.** Ember receives local light from a camera, the sensed condition of her body, and sound from her own voice, the caregiver, and the bench. A divider can hide the evidence of a fault from one participant. Ember's hunger-like signal and fatigue change with activity and regulated replenishment. Reserve, coordinates, fault categories, role assignments, and sensor and actuator code are private to Hearth.
- **Language.** The caregiver uses a small local convention for talking about canisters and their condition. The convention is drawn separately from the model's initialization and is absent from Ember's inputs and training targets. Ember can generate streams of acoustic pulses through her voice motor. She starts without a vocabulary, pretrained model, fixed phrases, action demonstrations, or a dictionary of which pulse causes which response.
- **Learning.** Separate learned sensory encoders feed fast and slower recurrent states. The motor policy trains through experienced workshop consequences. The slower state also learns to predict embeddings of later sensory spans using a separate slowly updated encoder. Training rewards are derived from the bench's sounds, bodily sensation, and elapsed time. The trainer uses exact simulation state only for experiment scheduling and scoring completed encounters.
- **Triangulation.** They can each encounter the same material event from a different position. In some jobs only Ember can see the fault, so the caregiver can act on what she says. In others the caregiver has the better view. The caregiver can echo what it understood, approach the wrong canister, and change course when it hears a correction. That creates consequences Ember can experience as part of the work.

Frozen tests compare normal encounters with speech blocked or altered, an initial report garbled, slower memory cleared, and a changed body. Separate tests measure first reports and first grips before later correction. One tested combination of object and condition is withheld from the initial workshops.

The model's voice is a small physical tone system and the body is rail-supported. These experiments address learned movement, contact, and grounded reports within the workshop. The [world architecture](hearth_world_architecture.html) gives the broader design.

## Earlier workshop baseline

`.venv/bin/python -m hearth` runs the earlier, discrete-action workshop. That model uses seven named actions, including a fixed phrase. It serves as a record of the earlier experiment.
