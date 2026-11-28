"use strict";

const $ = (id) => document.getElementById(id);
const start = new URLSearchParams(location.hash.slice(1));
const access = start.get("access");
const headers = access ? {Authorization: `Bearer ${access}`} : {};
const tables = {town:"Town",body:"Body lab",workshop:"Workshop",inside:"Inside Ember",naming:"Naming rail",repair:"Delivery lab",design:"World design"};
const frames = new Map();
let ready = new Set();
let view = "";
let measured;
let game;
let loadingGame = false;
let voxelDeck = false;
let frameUrl;
let hearing;
let hearingUrl;
let liveAudio;
let mindStage = "fusion";
let mindCheckpoint = "";
const defaultMindArchitecture = {width:128, depth:3, context:24, heads:4, motorGroups:8, motorScores:20, bodyChannels:9, printBytes:96};
let mindArchitecture = defaultMindArchitecture;

function text(tag, content, name) {
  const output = document.createElement(tag);
  if (content != null) output.textContent = content;
  if (name) output.className = name;
  return output;
}

function showError(message = "") {
  $("deck-error").hidden = !message;
  $("deck-error").textContent = message;
}

function connection(label, live = false) {
  $("connection-text").textContent = label;
  $("connection").classList.toggle("live", live);
}

function readout(data) {
  $("clock").textContent = data.tick == null ? "—" : `World tick ${data.tick.toLocaleString()}`;
  $("place").textContent = data.place || "—";
  $("activity").textContent = data.activity || "—";
  $("hearing").textContent = data.hearing || "—";
  connection(data.playing ? "World running" : "World paused", Boolean(data.playing));
}

function select(next) {
  if (next === view || !ready.has(next)) return;
  if (view === "minecraft") {
    if (next !== "inside" && game && !game.state.paused) sendMinecraftControl({operation:"pause"});
    stopListening();
  }
  if (frames.has(view)) {
    frames.get(view).node.contentWindow.postMessage({kind:"hearth-suspend"},location.origin);
    frames.get(view).node.hidden = true;
  }
  view = next;
  showError();
  const route = new URLSearchParams(location.hash.slice(1));
  route.set("view", view);
  history.replaceState(null,"",`#${route}`);
  $("views").querySelectorAll("button").forEach(button=>{
    if (button.dataset.view === view) button.setAttribute("aria-current","page");
    else button.removeAttribute("aria-current");
  });
  const world = !["inside","design","learning","resources"].includes(view);
  $("readouts").hidden = !world;
  $("learning").hidden = view !== "learning";
  $("minecraft").hidden = view !== "minecraft";
  $("resources").hidden = view !== "resources";
  $("minecraft-mind").hidden = !voxelDeck || view !== "inside";
  if (view === "minecraft") {
    readout({});
    connection("Connecting to Minecraft");
    loadMinecraft();
    return;
  }
  if (view === "learning") {
    connection("Training measurements");
    loadMeasurements();
    return;
  }
  if (view === "resources" || (view === "inside" && voxelDeck)) {
    connection("Model inspection");
    loadMinecraft();
    return;
  }
  if (!frames.has(view)) {
    const name = view, node = document.createElement("iframe");
    node.title = tables[name];
    const mounted = new URL(name === "design" ? "/design" : `/bench/${name}/`,location.origin);
    if (access && name !== "design") mounted.hash = new URLSearchParams({access});
    node.src = mounted.href;
    node.addEventListener("load",()=>{
      const inner = node.contentDocument;
      if (!inner?.body) return;
      const size = () => {
        if (!node.hidden) {
          const height = Math.ceil(inner.body.getBoundingClientRect().height);
          if (height > 0) node.style.height = `${Math.max(460,height + 4)}px`;
        }
      };
      frames.get(name).size = size;
      new ResizeObserver(size).observe(inner.body);
      size();
    });
    $("scene").append(node);
    frames.set(view,{node,data:null,size:null});
  }
  const current = frames.get(view);
  current.node.hidden = false;
  current.size?.();
  if (world) {
    readout(current.data || {});
    current.node.contentWindow.postMessage({kind:"hearth-status"},location.origin);
  } else connection(view === "inside" ? "Model inspection" : "World design");
}

function printMap(atlas, state) {
  const canvas = $("minecraft-map"), ctx = canvas.getContext("2d");
  const width = canvas.width, height = canvas.height, pad = 14;
  const verge = atlas.verge || 0;
  const sx = (width - pad * 2) / (atlas.width + 2 * verge);
  const sz = (height - pad * 2) / (atlas.depth + 2 * verge);
  const atX = x => pad + (x + verge) * sx;
  const atZ = z => pad + (z + verge) * sz;
  ctx.clearRect(0,0,width,height);
  ctx.strokeStyle = "#354437";ctx.lineWidth = 1;
  for (let x=-verge; x<atlas.width+verge; x+=16) {
    ctx.beginPath();ctx.moveTo(atX(x),pad);ctx.lineTo(atX(x),height-pad);ctx.stroke();
  }
  for (let z=-verge; z<atlas.depth+verge; z+=16) {
    ctx.beginPath();ctx.moveTo(pad,atZ(z));ctx.lineTo(width-pad,atZ(z));ctx.stroke();
  }
  ctx.font = "12px system-ui";ctx.textAlign = "center";ctx.textBaseline = "middle";
  for (const district of atlas.places) {
    const [left,top,right,bottom] = district.bounds;
    const x=atX(left),z=atZ(top),w=(right-left+1)*sx,h=(bottom-top+1)*sz;
    ctx.fillStyle = district.rooms ? "#2e4637" : "#3a4430";
    ctx.fillRect(x,z,w,h);ctx.strokeStyle = "#607661";ctx.strokeRect(x+.5,z+.5,w-1,h-1);
    ctx.fillStyle = "#e6eee5";ctx.fillText(district.name,x+w/2,z+h/2,w-5);
  }
  const persons={Mara:"#a8dfbc",Iona:"#f0b481",Nell:"#cabae3",Idris:"#a1bfdb",Ember:"#f2dd89"};
  const tracked = state.ember ? [...state.residents,{name:"Ember",position:state.ember}] : state.residents;
  ctx.font = "bold 12px system-ui";ctx.textAlign = "left";
  for (const person of tracked) {
    const [east,,south] = person.position, x=atX(east),y=atZ(south);
    ctx.fillStyle = persons[person.name] || "#cbd9c9";
    ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.fill();
    ctx.strokeStyle="#13221a";ctx.lineWidth=3;
    ctx.strokeText(person.name,x+9,y-7);ctx.fillText(person.name,x+9,y-7);
  }
}

async function loadMinecraft() {
  if (loadingGame || !voxelDeck || !["minecraft","inside","resources"].includes(view) || !access) return;
  loadingGame = true;
  try {
    const response = await fetch("/api/minecraft",{headers});
    if(!response.ok) throw Error("The Minecraft observer is unavailable.");
    game = await response.json();
    if (view === "inside") {
      paintMindObservation(game);
      return;
    }
    if (view === "resources") {
      connection(game.state.paused ? "World paused" : "World running", !game.state.paused);
      showResources($("resources-window"),game.state,game.senses,game.stamina);
      return;
    }
    if (view !== "minecraft") return;
    const {atlas,state,senses,capture,learner,stamina,review,recognition} = game;
    const ember = state.ember;
    readout({tick:state.tick, playing:!state.paused, place:`${state.season} · ${state.phase}`,
      activity:ember ? "In Hearth" : "Awaiting client",hearing:ember ? "Nearby speech" : "Awaiting input"});
    $("minecraft-play").textContent = state.paused ? "Play" : "Pause";
    const rate = $("minecraft-rate");
    if (state.tick_rate != null && !rate.disabled) rate.value = String(state.tick_rate);
    const training = $("minecraft-training");
    if (!training.disabled) training.checked = Boolean(capture?.clockFollowsServer);
    const preview = capture?.displayStride !== 0;
    $("minecraft-preview-note").hidden = !ember || preview;
    $("minecraft-date").textContent = `Year ${state.year} · Month ${state.month} · Day ${state.day} · ${state.phase}`;
    showResources($("minecraft-resources"),state,senses,stamina);
    const stock = Object.values(state.inventory).reduce((left,right)=>left+right,0);
    $("minecraft-stock").textContent = `${atlas.places.length} places · ${stock.toLocaleString()} items in working containers`;
    const sensed=$("minecraft-sensed");
    sensed.replaceChildren();
    if (senses?.body) {
      measure(sensed,"Felt hunger",`${Math.round(100*senses.body[6])}%`);
      measure(sensed,"Support",senses.body[5]?"Held up":"On her own");
      if (senses.body.length >= 9) measure(sensed,"Felt fatigue",`${Math.round(100*senses.body[8])}%`);
      if (senses.body.length >= 10) measure(sensed,"Felt head tilt",`${Math.round(90*senses.body[9])}°`);
      if (senses.body.length >= 12) {
        measure(sensed,"Hand contact",senses.body[10] ? "Holding something" : "Empty hand");
        if (senses.body[11]) measure(sensed,"Held action","Underway");
      }
      if(senses.text) {
        const ink=new TextDecoder().decode(Uint8Array.from(atob(senses.text),byte=>byte.charCodeAt(0)));
        measure(sensed,"Print in view",ink);
      }
    } else sensed.append(text("p","Waiting for the learner client."));
    $("minecraft-hearing").hidden = !(senses?.heard_sequence>=0);
    $("minecraft-perceived").hidden = !(learner?.voice?.perceived > 0);
    $("minecraft-listen").disabled = !ember;
    $("minecraft-voice").hidden = !game.vocal;
    queueHeard(senses?.heard_sequence);
    showLearner($("minecraft-learner"),learner,recognition);
    const counter = state.market_counter;
    $("market-observer").hidden = !counter;
    if (counter) {
      const panel = $("market-tally");
      panel.replaceChildren();
      const items = Object.entries(counter.items).map(([item,count]) => `${count} × ${item}`).join(", ");
      measure(panel,"On the counter",items || "Empty");
      if (counter.written) {
        const {item,count,author,date} = counter.written;
        measure(panel,`Tally by ${author} · ${date}`,`${count} · ${item}`);
        measure(panel,"Current count for the tally",String(counter.current_count));
      }
    }
    showReview($("minecraft-review"),review);
    printMap(atlas,state);
    const roster=$("minecraft-cast");roster.replaceChildren();
    for(const actor of state.residents) {
      const row=text("div",null,"result");
      row.append(text("strong",actor.name),
        text("small",actor.goal?.intent || "Waiting for a turn"),
        text("small",actor.plan ? `Plan · ${actor.plan.visit}` : ""));
      if (actor.felt) row.append(text("small",`Felt hunger ${Math.round(100*(actor.felt.hunger ?? actor.felt.discomfort))}% · Effort ${Math.round(100*actor.felt.exertion)}%`));
      if (actor.meal_errand) row.append(text("small",actor.meal_errand));
      if (actor.eating) row.append(text("small",`Eating ${actor.eating}`));
      if (actor.offering_object) row.append(text("small",`Holding out ${actor.offering_object} for Ember`));
      else if (actor.object_in_hand) row.append(text("small",`Holding ${actor.object_in_hand}`));
      if (actor.seated_in_boat) row.append(text("small",`Seated in ${actor.seated_in_boat}`));
      if (actor.shared_outing) row.append(text("small",`${actor.waiting_for_ember ? "Waiting for Ember" : "Out with Ember"} · ${actor.shared_outing}`));
      roster.append(row);
    }
    $("minecraft-events").replaceChildren(...state.events.slice(-8).reverse().map(event=>
      text("li",`${event.who} · ${event.content}`)));
    if (ember && (preview || !frameUrl)) {
      const response = await fetch("/api/minecraft/view",{headers});
      if (response.ok) {
        const image = await response.blob();
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        frameUrl = URL.createObjectURL(image);
        $("minecraft-view").src = frameUrl;
        $("minecraft-view").hidden = false;
        $("minecraft-view-status").hidden = true;
      }
    } else if (!ember) {
      if (frameUrl) {
        URL.revokeObjectURL(frameUrl);
        frameUrl = null;
      }
      $("minecraft-view").hidden = true;
      $("minecraft-view-status").hidden = false;
    }
  } catch(error) {
    if(["minecraft","inside","resources"].includes(view)) showError(error.message);
  } finally { loadingGame=false; }
}

async function sendMinecraftControl(payload) {
  try {
    const result=await fetch("/api/minecraft/control",{method:"POST",headers:{...headers,"Content-Type":"application/json"},
      body:JSON.stringify(payload)});
    if(!result.ok) throw Error("Minecraft could not apply that control.");
    if (view==="minecraft") showError();
  } catch(error) {
    if(view==="minecraft") showError(error.message);
  }
}

$("minecraft-play").onclick=()=>sendMinecraftControl({operation:game?.state.paused?"play":"pause"});
$("minecraft-step").onclick=()=>sendMinecraftControl({operation:"step"});
$("open-resources").onclick=()=>{
  const url = new URL(location.href);
  url.hash = new URLSearchParams({access,view:"resources"});
  window.open(url.href,"hearth-resources","popup,width=460,height=620");
};
$("minecraft-rate").onchange=async event=>{
  const control=event.target;
  control.disabled=true;
  await sendMinecraftControl({operation:"rate",rate:Number(control.value)});
  control.disabled=false;
};
$("minecraft-training").onchange=async event=>{
  const control=event.target;
  control.disabled=true;
  await sendMinecraftControl({operation:"capture",training:control.checked});
  control.disabled=false;
};
function stopListening() {
  if (liveAudio) {
    const audio = liveAudio;
    liveAudio = null;
    audio.context.close().catch(()=>{});
  }
  $("minecraft-listen").setAttribute("aria-pressed","false");
  $("minecraft-listen").textContent = "Listen live";
}

async function queueHeard(newest) {
  const player = liveAudio;
  if (!player || player.loading || !(newest >= 0)) return;
  if (player.sequence > newest) player.sequence = newest - 1;
  if (newest <= player.sequence) return;
  player.loading = true;
  try {
    for (let sequence = Math.max(player.sequence + 1, newest - 5); sequence <= newest; sequence++) {
      if (liveAudio !== player) break;
      const response = await fetch(`/api/minecraft/hearing/${sequence}`,{headers});
      if (response.ok) {
        const sound = await player.context.decodeAudioData(await response.arrayBuffer());
        if (liveAudio !== player) break;
        const wave = player.context.createBufferSource();
        wave.buffer = sound;
        wave.connect(player.context.destination);
        const now = player.context.currentTime;
        // Keep playback at a natural rate without leaving the observer far behind fast capture.
        if (player.next - now > 3 && sequence < newest) {
          player.sequence = sequence;
          continue;
        }
        const start = Math.max(now + 0.04, Math.min(player.next, now + 3));
        wave.start(start);
        player.next = start + sound.duration;
      }
      player.sequence = sequence;
    }
  } catch(error) {
    if (liveAudio === player) showError(error.message);
  } finally {
    player.loading = false;
  }
}

$("minecraft-listen").onclick=async ()=>{
  if (liveAudio) {
    stopListening();
    return;
  }
  try {
    if (hearing) hearing.pause();
    const context = new AudioContext();
    await context.resume();
    const sequence = game?.senses?.heard_sequence ?? -1;
    liveAudio = {context, sequence, next:0, loading:false};
    $("minecraft-listen").setAttribute("aria-pressed","true");
    $("minecraft-listen").textContent = "Mute live audio";
  } catch(error) {showError(error.message);}
};

async function replaySound(url) {
  try {
    stopListening();
    const rec=await fetch(url,{headers});
    if(!rec.ok) throw Error("Ember’s latest audio is unavailable.");
    if(hearing) hearing.pause();
    if(hearingUrl) URL.revokeObjectURL(hearingUrl);
    hearingUrl=URL.createObjectURL(await rec.blob());
    hearing=new Audio(hearingUrl);
    await hearing.play();
  } catch(error) {showError(error.message);}
}

$("minecraft-hearing").onclick=()=>replaySound("/api/minecraft/hearing");
$("minecraft-perceived").onclick=()=>replaySound("/api/minecraft/perceived");
$("minecraft-voice").onclick=()=>replaySound("/api/minecraft/voice");
setInterval(loadMinecraft,650);

window.addEventListener("message",event=>{
  if (event.origin !== location.origin || event.data?.kind !== "hearth-frame") return;
  for (const [name,entry] of frames) {
    if (entry.node.contentWindow !== event.source) continue;
    entry.data = event.data;
    if (name === view) readout(entry.data);
    return;
  }
});

function measure(parent, label, value) {
  const row = text("div",null,"result");
  row.append(text("span",label),text("output",value));
  parent.append(row);
}

function showLearner(panel, learner, recognition) {
  panel.replaceChildren();
  if (!learner) {
    panel.append(text("p","Waiting for Ember’s first learning checkpoint."));
    return;
  }
  measure(panel,"Sensory and motor transitions",learner.frames.toLocaleString());
  measure(panel,"Weight updates",learner.updates.toLocaleString());
  measure(panel,"Nearby audio packets",learner.heard.toLocaleString());
  measure(panel,"Print encounters",learner.pages.toLocaleString());
  if (learner.metrics?.heard_then_felt_replay_windows != null) {
    measure(panel,"Replay windows linking heard sound to later feedback",
      `${learner.metrics.heard_then_felt_replay_windows} used · ${learner.metrics.heard_then_felt_available} available`);
  }
  for (const [check, title] of [[learner.sound_checks?.latest,"Predicting what comes into view after hearing"],
                                [learner.sound_checks?.latest_at_sound_time,"Predicting sight at the original sound time"]]) {
    if (!check) continue;
    panel.append(text("h4",title));
    measure(panel,"Samples in latest check",check.pairs.toLocaleString());
    if (check.camera_delay_ticks) measure(panel,"Camera aligned to original sound time",`${check.camera_delay_ticks} ticks before delivery`);
    measure(panel,"Error with heard sound",check.heard.toFixed(4));
    measure(panel,"Error with swapped sound",check.swapped.toFixed(4));
    measure(panel,"Error without sound",check.silent.toFixed(4));
  }
  if (learner.action_checks?.pairs) {
    const check = learner.action_checks;
    panel.append(text("h4","Predicting the effect of an effort"));
    measure(panel,"Checked transitions",check.pairs.toLocaleString());
    measure(panel,"Motion error with issued effort",check.issued.toFixed(6));
    measure(panel,"Motion error with swapped effort",check.swapped.toFixed(6));
    measure(panel,"Motion error using the previous velocity",check.previous.toFixed(6));
    for (const [key,label] of [["independent","Moving on her own"],["carried","Being carried"]]) {
      if (check[key]) {
        const group = check[key];
        measure(panel,label,`${group.issued.toFixed(6)} issued · ${group.swapped.toFixed(6)} swapped · ${group.pairs} trials`);
      }
    }
    measure(panel,"Sight change error with issued effort",check.sight_issued.toFixed(4));
    measure(panel,"Sight change error with swapped effort",check.sight_swapped.toFixed(4));
    measure(panel,"Forecast available to the motor policy",learner.actions_in_policy ? "Yes" : "Awaiting stronger results");
  }
  if (learner.contact_checks?.contacts) {
    const {contacts, repeats, moved_clear} = learner.contact_checks;
    measure(panel,"Repeated leg efforts after side contact",`${repeats} of ${contacts}`);
    measure(panel,"Moved clear after side contact",`${moved_clear} of ${contacts}`);
  }
  if (learner.voice) {
    measure(panel,"Vocal practice updates",learner.voice.updates.toLocaleString());
    if (learner.voice.perceived != null) {
      measure(panel,"Sound events detected in Ember’s hearing",learner.voice.perceived.toLocaleString());
    }
    if (learner.voice.directional != null) {
      measure(panel,"Sounds recovered during Ember’s vocal efforts",learner.voice.directional.toLocaleString());
    }
    if (learner.voice.listening != null) {
      measure(panel,"Listening clips retained for practice",learner.voice.listening.toLocaleString());
    }
    const timing = learner.voice.hearing_timing;
    if (timing?.packets != null) {
      measure(panel,"Sound packets late since learner startup",`${timing.late} / ${timing.packets}`);
      if (timing.expired) measure(panel,"Sound packets missed entirely",timing.expired.toLocaleString());
    }
    measure(panel,"Own sounds heard",learner.heard_self.toLocaleString());
    if (learner.voice.imitations != null) {
      measure(panel,"Imitation attempts",learner.voice.imitations.toLocaleString());
      measure(panel,"Free vocal attempts",learner.voice.babbles.toLocaleString());
    }
    if (learner.voice.sequenced_vocals != null) {
      measure(panel,"Free vocal attempts from learned sound sequences",learner.voice.sequenced_vocals.toLocaleString());
    }
    const feedback = learner.voice.ear_feedback?.latest;
    if (feedback) {
      measure(panel,"Imitations checked from her hearing",learner.voice.ear_feedback.imitations.toLocaleString());
      measure(panel,feedback.imitation ? "Latest imitation match" : "Latest free vocal match",feedback.heard_match.toFixed(3));
      measure(panel,"Same comparison with the sound reversed",feedback.reversed_match.toFixed(3));
    }
    if (learner.voice.grounding) {
      measure(panel,"View and sound pairs",learner.voice.grounding.pairs.toLocaleString());
      if (learner.voice.grounding.rehearsal != null) {
        measure(panel,"Older sight and sound recordings available for practice",
          learner.voice.grounding.rehearsal.toLocaleString());
      }
      if (learner.voice.grounding.timed_views !== undefined) {
        measure(panel,"Pairs aligned to sound onset",learner.voice.grounding.timed_views.toLocaleString());
      }
      if (learner.voice.grounding.listening_views !== undefined) {
        measure(panel,"Pairs with views from while Ember listened",learner.voice.grounding.listening_views.toLocaleString());
      }
      if (learner.voice.grounding.printed_listening !== undefined) {
        measure(panel,"Sound recordings with steady visible print",learner.voice.grounding.printed_listening.toLocaleString());
      }
      if (learner.voice.grounding.recovered_listening) {
        measure(panel,"Earlier views recovered for replay",learner.voice.grounding.recovered_listening.toLocaleString());
      }
      if (learner.voice.grounding.grasp_views != null) {
        const grounding = learner.voice.grounding;
        measure(panel,"Sounds paired with Ember holding something she picked up",
          `${grounding.grasp_views} recorded · ${grounding.recovered_grasps ?? 0} recovered from recent experience`);
      }
      measure(panel,"Vocal recalls",learner.voice.recalls.toLocaleString());
      if (learner.voice.grounding.held) {
        const {hits,held} = learner.voice.grounding;
        measure(panel,"Held-out vocal predictions",`${hits} / ${held}`);
      }
      const alignment = learner.voice.grounding.alignment;
      if (alignment?.held) {
        measure(panel,"Sight matched to its sound",`${alignment.scene_to_sound} / ${alignment.held}`);
        measure(panel,"Sound matched to its scene",`${alignment.sound_to_scene} / ${alignment.held}`);
        measure(panel,"Matched versus swapped score",alignment.margin.toFixed(4));
      }
      if (alignment?.distinct?.held) {
        const {scene_to_sound, sound_to_scene, held, chance_hits, excluded_pairs} = alignment.distinct;
        measure(panel,"Matches among distinct recordings",
          `Sight to sound ${scene_to_sound}, sound to sight ${sound_to_scene} · ${held} trials each · Chance ${chance_hits.toFixed(1)} · ${excluded_pairs} pairs excluded`);
      }
      if (alignment?.listening) {
        const {onset, with_listening} = alignment.listening;
        measure(panel,"Sound matches with onset views",`${onset.scene_to_sound} / ${onset.held}`);
        measure(panel,"Sound matches with onset and listening views",`${with_listening.scene_to_sound} / ${with_listening.held}`);
      }
      if (alignment?.grasp?.with_grasp?.held) {
        const {scene, with_grasp} = alignment.grasp;
        measure(panel,"Sound to view matches with and without the view of her grip",
          `${with_grasp.sound_to_scene} with · ${scene.sound_to_scene} without · ${with_grasp.held} comparisons`);
      }
      const phrasing = learner.voice.grounding.phrasing;
      if (phrasing?.held) {
        measure(panel,"Speech sequences held out",phrasing.held.toLocaleString());
        measure(panel,"Starting sound error with actual context",phrasing.actual_start.toFixed(3));
        measure(panel,"Starting sound error with a swapped view",phrasing.shuffled_view_start.toFixed(3));
        measure(panel,"Starting sound error without scene or earlier sound",phrasing.quiet_start.toFixed(3));
        if (phrasing.actual_prefix != null) {
          measure(panel,"Sequence error with the actual prefix",phrasing.actual_prefix.toFixed(3));
          measure(panel,"Sequence error with an unrelated prefix",phrasing.unrelated_prefix.toFixed(3));
        }
        measure(panel,"Contextual speech available",phrasing.helps ? "Yes" : "Awaiting stronger results");
      }
    }
  }
  if (learner.parameters) measure(panel,"Trainable parameters",learner.parameters.toLocaleString());
  if (learner.replayed > 0) measure(panel,"Warm-up transitions from earlier experience",learner.replayed.toLocaleString());
  const acoustic = recognition?.sensory_transfer?.acoustic_contour;
  if (recognition?.isolated_complete_names) {
    panel.append(text("h4","Offline name-matching test"));
    measure(panel,"Held-out recordings of an isolated name that passed the audio check",recognition.name_examples.toLocaleString());
    if (!acoustic?.tested) measure(panel,"Independent name comparisons",
      recognition.comparable_pairs?.toLocaleString() ?? "Waiting for comparable recordings");
    if (recognition.cross_speaker_pairs != null) {
      measure(panel,"Independent name comparisons using a different voice",recognition.cross_speaker_pairs.toLocaleString());
    }
  }
  if (acoustic?.tested) {
    if (!recognition.isolated_complete_names) panel.append(text("h4","Offline name-matching test"));
    measure(panel,"Repeated names matched by sound alone",`${acoustic.correct} / ${acoustic.tested}`);
    for (const [model, label] of [["utterance_mean", "New recording matched to its scene"],
                                 ["visual_detail", "New recording matched to its scene with finer visual features"],
                                 ["recurring_sound", "New recording matched to its scene after practice with repeated sounds"]]) {
      const scores = recognition.runs.filter(run => run.model === model).map(run => run.spoken_object_transfer);
      if (!scores.length || !scores[0].tested) continue;
      const counts = scores.map(score => score.correct);
      const low = Math.min(...counts), high = Math.max(...counts);
      measure(panel,label,`${low === high ? low : `${low}–${high}`} / ${scores[0].tested} across ${scores.length} runs · Chance 50%`);
    }
  }
}

function showReview(panel, review) {
  panel.replaceChildren();
  if (!review) {
    panel.append(text("p","Waiting for the first timed review."));
    return;
  }
  measure(panel,"Reviewed",new Date(review.at).toLocaleTimeString());
  measure(panel,"New learning transitions",review.learner.frames.toLocaleString());
  if (review.learner.perceived != null) {
    measure(panel,"New sound events from Ember’s hearing",review.learner.perceived.toLocaleString());
  }
  if (review.food) {
    measure(panel,"Portions handed to residents",review.food.handoffs.toLocaleString());
    measure(panel,"Portions residents ate",review.food.meals_eaten.toLocaleString());
    if (review.food.ember_servings != null) measure(panel,"Portions Ember took from trays",review.food.ember_servings.toLocaleString());
    if (review.food.ember_windfalls) measure(panel,"Ember’s windfall pickups",review.food.ember_windfalls.join(" ") || "None in this window");
    if (review.food.ember_meals) measure(panel,"Ember’s own meals",review.food.ember_meals.join(" ") || "None in this window");
    if (review.food.ember_assisted_meals?.length) {
      measure(panel,"Meals Mara gave Ember",review.food.ember_assisted_meals.join(" "));
    }
    if (review.food.latest_ember_meal) {
      const meal = review.food.latest_ember_meal;
      measure(panel,"Ember’s latest independent meal",`${meal.content} · Tick ${meal.tick.toLocaleString()}`);
    }
    for (const delivery of review.food.recent_handoffs) measure(panel,delivery.who,delivery.content);
  }
  measure(panel,"Mara’s speech Ember could hear",review.mara.heard_by_ember.toLocaleString());
  if (review.heard_residents) {
    for (const [name, turns] of Object.entries(review.heard_residents)) {
      measure(panel,`Recorded in Ember’s hearing from ${name}`,turns.toLocaleString());
    }
  }
  if (review.mara.grounded_turns != null) {
    measure(panel,"Mara’s turns with something Ember could see or hold",review.mara.grounded_turns.toLocaleString());
  }
  if (review.mara.look_invitations != null) {
    measure(panel,"Mara’s invitations to look",review.mara.look_invitations.toLocaleString());
  }
  measure(panel,"Mara pointed and spoke",review.mara.showed_and_spoke.toLocaleString());
  if (review.mara.held_in_view != null) {
    measure(panel,"Mara held an object in view and spoke",review.mara.held_in_view.toLocaleString());
    measure(panel,"Presentations that missed Ember’s view",review.mara.missed_presentations.toLocaleString());
  }
  if (review.ember_attempts?.["held attention"] != null) {
    measure(panel,"Ember kept looking at something Mara held",review.ember_attempts["held attention"].toLocaleString());
    measure(panel,"Mara acknowledged a steady look with a touch",review.mara.held_attention_touches.toLocaleString());
  }
  if (review.mara.display_in_view != null) {
    measure(panel,"Mara named a display in Ember’s view",review.mara.display_in_view.toLocaleString());
  }
  if (review.mara.labels_read_aloud != null) {
    measure(panel,"Mara read a label Ember was looking at",review.mara.labels_read_aloud.toLocaleString());
    if (review.mara.labels_missed) measure(panel,"Labels that did not come into view",review.mara.labels_missed.toLocaleString());
  }
  if (review.mara.referred_to_ember_hand != null) {
    measure(panel,"Mara spoke about what Ember held",review.mara.referred_to_ember_hand.toLocaleString());
    measure(panel,"References missed when Ember’s hand changed or went out of view",review.mara.missed_hand_references.toLocaleString());
  }
  if (review.mara.named_handoffs != null) {
    measure(panel,"Mara acknowledged a handoff after Ember took the object",review.mara.named_handoffs.toLocaleString());
  }
  if (review.mara.heard_replies != null) {
    measure(panel,"Mara’s replies to Ember that reached her ears",review.mara.heard_replies.toLocaleString());
  }
  if (review.comparisons) {
    measure(panel,"Comparisons with both objects in view",review.comparisons.heard.toLocaleString());
    if (review.comparisons.missed != null) {
      measure(panel,"Comparisons that could not be shown",review.comparisons.missed.toLocaleString());
    }
    if (review.comparisons.looks != null) {
      measure(panel,"Ember turned to look at one of the objects",review.comparisons.looks.toLocaleString());
    }
    measure(panel,"Ember reached toward one of the objects",review.comparisons.reaches.toLocaleString());
    if (review.comparisons.reference_trials) {
      const {total, outcomes, by_side, recent} = review.comparisons.reference_trials;
      const reached = (outcomes.requested ?? 0) + (outcomes.other ?? 0);
      measure(panel,"Recent spoken object-choice trials",total.toLocaleString());
      if (total) {
        measure(panel,"Reached for the named object",`${outcomes.requested ?? 0} of ${reached} reaches`);
        measure(panel,"Trials with no reach or interrupted",`${outcomes["no reach"] ?? 0} · ${outcomes.interrupted ?? 0}`);
        if (outcomes["no shared view"]) {
          measure(panel,"Trials with no usable view after the question",outcomes["no shared view"].toLocaleString());
        }
        for (const side of ["left", "right"]) {
          if (!Object.keys(by_side[side]).length) continue;
          const {requested = 0, other = 0} = by_side[side];
          measure(panel,`Named object on Ember’s ${side}`,`${requested} of ${requested + other} reaches`);
        }
        for (const trial of [...recent].reverse()) {
          const reach = trial.reachedFor ? `Reached for ${trial.reachedFor}` : trial.outcome === "interrupted" ? "Interrupted" : "No reach";
          const detail = [reach];
          if (trial.lookedAt) detail.push(`Looked at ${trial.lookedAt}`);
          if (trial.visibleChecks != null) detail.push(`Both objects in view and reach at ${trial.visibleChecks} checks after speech`);
          measure(panel,`Tick ${trial.askedAt.toLocaleString()} · ${trial.speaker} asked for ${trial.requested}`,
            detail.join(" · "));
        }
      }
    }
  }
  if (review.market_checks) {
    measure(panel,"Market explanations in view and within earshot",review.market_checks.heard.toLocaleString());
    measure(panel,"Market displays that missed Ember’s view",review.market_checks.missed.toLocaleString());
  }
  if (review.serving_checks) {
    measure(panel,"Table presentations that began in Ember’s view",review.serving_checks.heard.toLocaleString());
    if (review.serving_checks.heard_counts != null) {
      measure(panel,"Counts delivered to Ember’s ears",review.serving_checks.heard_counts.toLocaleString());
    }
    if (review.serving_checks.clear_counts != null) {
      measure(panel,"Counts with a clear view throughout the speech",review.serving_checks.clear_counts.toLocaleString());
    }
    if (review.serving_checks.heard_rechecks != null) {
      measure(panel,"Earlier and current counts Ember heard compared together",review.serving_checks.heard_rechecks.toLocaleString());
    }
    for (const view of review.serving_checks.views ?? []) {
      const observed = view.observed === view.audible ? "" : ` · ${view.observed} ticks checked`;
      measure(panel,`${view.speaker} counting at ${view.table}`,`Clear view for ${view.clear} of ${view.audible} audible ticks${observed}`);
    }
    if (review.serving_checks.changed) {
      measure(panel,"Counts withheld because the portions changed",review.serving_checks.changed.toLocaleString());
    }
    if (review.serving_checks.missed) {
      measure(panel,"Table presentations that missed Ember’s view",review.serving_checks.missed.toLocaleString());
    }
    for (const placement of review.serving_checks.placements ?? []) {
      measure(panel,placement.who,placement.content);
    }
  }
  measure(panel,"Reassuring touches",review.mara.reassurance.toLocaleString());
  if (review.outings) {
    measure(panel,"Ember came closer on foot during an outing",review.outings.approaches.toLocaleString());
    measure(panel,"Mara acknowledged an approach with a touch",review.outings.approach_touches.toLocaleString());
    if (review.outings.arrivals != null) {
      measure(panel,"Mara and Ember reached an outing destination together",review.outings.arrivals.toLocaleString());
      measure(panel,"Ember pushed down out of a carry",review.outings.got_down.toLocaleString());
    }
  }
  if (review.shared_objects) {
    if (review.shared_objects.object_variety != null) {
      const recent = Object.entries(review.shared_objects.presentations_by_object ?? {});
      measure(panel,"Object names in recent visible exchanges",
        recent.length ? `${review.shared_objects.object_variety} · ${recent.map(([name,count]) => `${name} × ${count}`).join(", ")}` : "0");
    }
    for (const [name, count] of Object.entries(review.shared_objects.offers_heard)) {
      measure(panel,`${name} held out an object and spoke`,count.toLocaleString());
    }
    if (review.mara.offers_ended) {
      measure(panel,"Mara’s offers that ended before Ember took the object",review.mara.offers_ended.toLocaleString());
    }
    measure(panel,"Ember reached for and took an offered object",review.shared_objects.objects_ember_took.toLocaleString());
    if (review.shared_objects.neighbors_named_offers != null) {
      measure(panel,"Ember heard a second resident name a shared object",
        review.shared_objects.neighbors_named_offers.toLocaleString());
    }
    if (review.shared_objects.ember_cupboard_takes != null) {
      measure(panel,"Items Ember took from barrels",review.shared_objects.ember_cupboard_takes.toLocaleString());
    }
    for (const [name, speakers] of Object.entries(review.shared_objects.seen_with_multiple_speakers)) {
      measure(panel,`${name} shown with speech by multiple residents`,speakers.join(", "));
    }
  }
  const cues = {point:"pointed to", showed:"showed", "showed display":"showed", "offered object":"held out", "put down":"set down",
    "neighbor hand reference":"named the shared",
    "read label":"read the label", "named handoff":"named the handoff of",
    compared:"compared", "counter view":"showed", "servings view":"showed the portions at", "counted portions":"counted portions at",
    "rechecked count":"checked an earlier count at"};
  if (review.mara.exchanges?.length) panel.append(text("h4","Recent exchanges"));
  for (const exchange of [...(review.mara.exchanges ?? [])].reverse()) {
    const cue = exchange.cue === "hand reference" ? `${exchange.speaker || "Mara"} named Ember’s` :
      `${exchange.speaker || "Mara"} ${cues[exchange.cue]}`;
    measure(panel,`Tick ${exchange.tick.toLocaleString()} · ${cue} ${exchange.object}`,`“${exchange.said}”`);
  }
  const bids = {vocal:"Ember’s sound", "held attention":"Ember’s steady look", gesture:"Ember reaching toward her"};
  for (const reply of [...(review.mara.replies ?? [])].reverse()) {
    const seconds = ((reply.tick - reply.bidTick) / 20).toFixed(1);
    measure(panel,`Mara answered ${bids[reply.bidKind]} after ${seconds} world seconds while ${reply.during}`,`“${reply.said}”`);
  }
  const detected = review.flags.length ? review.flags : [review.paused ? "World paused." : "No stalls flagged in this window."];
  for (const finding of detected) panel.append(text("p",finding));
}

const mindLayers = ({width, depth, context, heads, motorGroups, motorScores, bodyChannels, printBytes}) => ({
  vision: {
    title:"Vision", shape:`3 × 90 × 160 → ${width}`,
    description:"Ember receives a first-person color frame. Its pixels give her access to the visible scene, including whatever her movement or an obstruction brings into view.",
    pipeline:[["Camera and scale","3 × 90 × 160"],["Three convolutions","24, 48, 64 channels"],["Pool to a grid","64 × 2 × 3"],["Flatten and project", `384 → ${width}`]],
    details:[["Camera","The learner keeps the full 160 × 90 RGB frame from its camera and scales RGB values to 0–1."],
             ["Spatial features","Kernels of 5, 3 and 3 pixels run at strides of 3, 2 and 2. A 2 × 3 pooled grid retains coarse spatial layout before projection and layer normalization."]],
  },
  hearing: {
    title:"Hearing", shape:`2 × 24 × 32 → ${width}`,
    description:"The learner mixes nearby sound that reaches her ears. Each channel keeps its own energy so differences between left and right survive the encoding.",
    pipeline:[["Stereo PCM","16 kHz per ear"],["Time and frequency","2 × 24 × 32"],["Two convolutions","24, 48 channels"],["Pool and project", `288 → ${width}`]],
    details:[["Local audio","A short buffer plays nearby sounds in world-time order, mixing them only where they overlap. Each observation converts the resulting stereo pressure into 24 time slices and 32 frequency groups per ear."],
             ["Acoustic features","Two stride-2 convolutions use 5 × 5 and 3 × 3 kernels. Pooling gives 48 × 2 × 3. A linear layer and layer normalization produce the hearing token."]],
  },
  body: {
    title:"Body sensation", shape:`${bodyChannels} → 48 → ${width}`,
    description:"Ember feels movement, support, contact, hunger, a reassuring touch, and fatigue. She can also feel head tilt, an object in her hand, and a held action while it is underway.",
    pipeline:[["Sensation vector",`${bodyChannels} values`],["Linear and GELU","48 features"],["Linear and normalize", `${width} features`]],
    details:[["Movement and contact","Three local velocity components describe sideways, vertical, and forward motion. Floor contact, side collision, and being carried are binary inputs."],
             ["Hunger","The client converts its food level to a bounded hunger signal and smooths it across ticks. The exact resource levels shown elsewhere in the Deck are observer readings."]],
  },
  ink: {
    title:"Visible print", shape:`Up to ${printBytes + 2} positions → ${width}`,
    description:"Ember can see the lettering on a sign she faces or the current page of a book she opened at a lectern. She learns the byte representation from scratch.",
    pipeline:[["Visible lettering",`Up to ${printBytes} UTF-8 bytes`],["Byte embedding", `259 IDs × ${width}`],["Two convolutions", `${width} channels · kernel 5`],["Pool and project", `${4 * width} → ${width}`]],
    details:[["Sequence boundaries","Begin, end, and padding have their own IDs. The convolution outputs at padding positions are cleared. Four pooled positions preserve coarse sequence order."],
             ["Body controls","Reach for a lectern to open it. While reading, reaching turns forward, touching turns back, and stepping backward closes the book."]],
  },
  effort: {
    title:"Previous effort", shape:`${motorGroups} choices → ${motorScores} bits → ${width}`,
    description:"A copy of the last acknowledged command enters the next encounter alongside the resulting senses. This lets the model learn which changes followed its own effort.",
    pipeline:[["Prior decision",`${motorGroups} groups`],["One-hot encode",`${motorScores} bits`],["Linear projection", `${width} features`]],
    details:[["What is copied","Each group has one active slot. This records the command the learner issued, which can differ from what the body could carry out."],
             ["Where it goes","The projection becomes the sixth fusion token, after the summary and four sensed tokens. The original leg choices also bias the next movement decision."]],
  },
  fusion: {
    title:"Fuse senses", shape:`6 × ${width} → ${width}`,
    description:"One attention block combines the four sensed channels and a copy of the last movement command into a single encounter vector.",
    pipeline:[["Assemble tokens","Summary + 4 senses + effort"],["Add token kind", `6 × ${width}`],["Self-attention", `${heads} heads · width ${width}`],["Read the summary", `1 × ${width}`]],
    details:[["Attention within an encounter","Every token can read the others. The summary starts at zero before its learned kind embedding is added. After the block, only the updated summary is carried into the timeline."],
             ["Block structure", `Pre-layer normalization, multi-head attention, a residual path, and a GELU feed-forward network with ${3 * width} hidden features. A final normalization follows the block.`]],
  },
  timeline: {
    title:"Read the past", shape:`Up to ${context} × ${width} → ${width}`,
    description:`The time stack integrates encounters in order through ${depth} causal attention ${depth === 1 ? "block" : "blocks"}. This gives the controller context for how the scene, body, and effort changed together.`,
    pipeline:[["Recent summaries", `Up to ${context} × ${width}`],["Add time positions", `${context} learned position vectors`],[`Causal attention × ${depth}`, `${heads} heads per block`],["Latest encounter state", `${width} features`]],
    details:[["Causal mask","An encounter can attend to itself and earlier entries in the window. Pick an encounter in the diagram to see the positions it may read."],
             ["What is carried forward","The model uses the latest state to act. During training the same stack computes a state at each position, so prediction and control losses can look back through a window."]],
  },
  move: {
    title:"Movement", shape:`${width} → ${motorScores} scores across ${motorGroups} groups`,
    description:"The learner samples body efforts from learned scores. Slot changes, letting go, and sustained use share one hand choice. When the motion forecast passes a recent check, the policy can use the predicted bodily changes as well.",
    pipeline:[["Latest state", `${width} features`],["Learned policy",`${motorScores} scores`],["Group softmax",`${motorGroups} distributions`],["Sample efforts","5-tick decisions, with sustained reach"]],
    details:[["Neutral and continuation","Neutral has a fixed score bias in each group. A previous leg effort gets a continuation bias while Ember actually moves freely. At rest or after side contact, she samples her next effort from the learned scores and the neutral bias."],
             ["Body response","Head choices turn by up to 6° sideways or 5° vertically per command. A sustained reach can use the object in her hand even as she looks elsewhere. While an item is in use, she can let that use continue or choose to stop. Minecraft resolves the effects."],
             ["Forecast feedback","The forecast tries each choice in one control group while holding the others at their previous settings. The current encounter supplies learned weights for those predicted changes."]],
  },
  voice: {
    title:"Voice", shape:"36-feature steps → 257 pressure bands",
    description:"The vocal policy chooses whether to speak and whether to try repeating a recently heard sound. Its acoustic motor learns from recordings made through Ember’s ears.",
    pipeline:[["Heard sound","257 spectral bands"],["Convolutions compress time","36 features per step · 4× shorter"],["Causal prediction × 3","Up to 120 steps · 4 heads · width 96"],["Pressure commands","257 bands × up to 480 slices"]],
    details:[["Two learned routes", `The linear gate reads ${width} encounter features and samples whether to make a sound. Its training signal includes whether another sound follows and changes in discomfort. The separate acoustic model learns reconstruction and next-step prediction from waveforms.`],
             ["Feedback through Hearth","Hearth renders the pressure commands into sound. A return heard shortly after a vocal effort is compared with the effort and the earlier sound. This gives the imitation policy acoustic feedback alongside social responses."],
             ["Sounds recalled from a scene","A separate head pairs the view at a sound’s onset with its completed waveform. Scene-to-voice recall becomes an option once the head outperforms shuffled views and a generic sound on held-out encounters."]],
  },
  forecast: {
    title:"World prediction", shape:`${width + motorScores} → ${2 * width} → 2 × 4 × ${width}`,
    description:"The forecast learns how sensory representations may change after an issued effort. It works at two time horizons and uses a slowly updated sensory encoder as its target.",
    pipeline:[["State and issued effort", `${width} + ${motorScores}`],["Linear and GELU", `${2 * width} features`],["Predict sensory features", `2 horizons × 4 channels × ${width}`]],
    details:[["Near and farther targets","The near head compares with the mean encoding 1–3 encounters later. The farther head compares with the mean at offsets 5–8."],
             ["Learning signal","Cosine error brings the forecast toward the actual later encoding. A margin separates it from shuffled alternatives. A variation penalty discourages constant visual and body forecasts."]],
  },
  expression: {
    title:"Print prediction", shape:`${width}-wide context → 257 symbol scores`,
    description:"The print head practices completing text from an encounter state and the preceding bytes. A model can get better at this task before it can use language in conversation.",
    pipeline:[["Encounter context", `${width} features`],["Earlier print","Byte and position embeddings"],["Causal block × 2", `${heads} heads per block`],["Predict next symbol","256 bytes + end"]],
    details:[["Training input","The current print channel is concealed in the fused encounter. The decoder receives the prefix of the actual text, with a causal mask that prevents reading later positions."],
             ["What reaches Minecraft","The live learner trains the print head when it encounters text. Its Minecraft action loop sends bodily efforts and vocal pressure commands."]],
  },
  training: {
    title:"Learning from experience", shape:"Replay of up to 8,192 transitions",
    description:"The learner saves acknowledged efforts and the sensations that follow. Updates use windows of experience that stay within the same uninterrupted segment.",
    pipeline:[["Observe and act","Senses and issued effort"],["Record the result","Next acknowledged sample"],["Replay encounter windows", `Up to ${context} encounters`],["Update model weights","AdamW"]],
    details:[["One shared update","After each 64 recorded transitions, eligible replay windows train sensory forecasting, movement policy and value, and next-byte prediction where new print was visible."],
             ["What affects movement learning","Hunger relief and reassuring touch reinforce efforts that preceded them. Fatigue adds a small effort cost. The mouth learns sound patterns and can try to imitate what Ember just heard."]],
  },
});

const mindInputs = ["vision", "hearing", "body", "ink", "effort"];
const mindOutputs = ["move", "voice", "forecast", "expression"];

function mindPipeline(stages) {
  const list = text("ol",null,"mind-pipeline");
  list.setAttribute("aria-label","Layer sequence");
  for (const [name,shape] of stages) {
    const step = text("li");
    step.append(text("strong",name),text("span",shape));
    list.append(step);
  }
  return list;
}

function mindAttention(context) {
  const panel = text("div",null,"mind-attention");
  const label = text("label","Query position");
  const chosen = text("output");
  label.htmlFor = "mind-query";
  label.append(chosen);
  const query = document.createElement("input");
  Object.assign(query,{id:"mind-query",type:"range",min:1,max:context,value:Math.ceil(2*context/3)});
  const mask = document.createElement("canvas");
  mask.width = mask.height = 288;
  mask.setAttribute("role","img");
  const paint = () => {
    const index = Number(query.value);
    chosen.textContent = `${index} of ${context}`;
    mask.setAttribute("aria-label",`Causal attention mask for a full ${context}-encounter window. Row ${index} may attend to encounters 1 through ${index}.`);
    const ctx = mask.getContext("2d");
    const unit = mask.width/context;
    const gap = unit >= 3 ? 1 : 0;
    ctx.fillStyle = "#1a261f";
    ctx.fillRect(0,0,mask.width,mask.height);
    for (let row=0; row<context; row++) {
      ctx.fillStyle = row === index-1 ? "#a5dbc0" : "#3c5a48";
      ctx.fillRect(0,row*unit,(row+1)*unit-gap,unit-gap);
    }
    if (gap) {
      ctx.fillStyle = "#111a16";
      for (let boundary=unit; boundary<mask.width; boundary+=unit) {
        ctx.fillRect(boundary-gap,0,gap,mask.height);
        ctx.fillRect(0,boundary-gap,mask.width,gap);
      }
    }
  };
  query.addEventListener("input",paint);
  panel.append(label,query,mask,text("span","Earlier keys → later keys  ·  highlight shows allowed positions", "mind-axis-label"));
  paint();
  return panel;
}

function mindControls(groups) {
  const controls = text("div",null,"mind-controls");
  const choices = [["Head turn","Neutral","Left","Right"],["Head tilt","Neutral","Up","Down"],
    ["Stride","Neutral","Forward","Back"],["Sidestep","Neutral","Left","Right"],
    ["Jump","Neutral","Jump"],["Crouch","Neutral","Crouch"],["Reach","Neutral","Use"],["Touch","Neutral","Touch"],
    ["Hand selection","Neutral","Previous","Next"],["Grip","Hold","Release"]];
  for (const [label,neutral,...options] of choices.slice(0,groups)) {
    const row = text("div",null,"mind-control");
    row.append(text("strong",label),text("span",neutral,"mind-neutral"),...options.map(option=>text("span",option)));
    controls.append(row);
  }
  return controls;
}

function mindMedia(id, width, height, name) {
  const canvas = document.createElement("canvas");
  Object.assign(canvas,{id,width,height,hidden:true});
  canvas.className = "mind-picture";
  canvas.setAttribute("role","img");
  canvas.setAttribute("aria-label",name);
  return canvas;
}

function paintMindStage(stage) {
  const selected = mindLayers(mindArchitecture)[stage];
  if (!selected) return;
  mindStage = stage;
  const isInput = mindInputs.includes(stage), isOutput = mindOutputs.includes(stage);
  const route = new Set([stage,"fusion","timeline"]);
  if (!isInput) mindInputs.forEach(input=>route.add(input));
  if (!isOutput && !isInput) mindOutputs.forEach(output=>route.add(output));
  document.querySelectorAll("[data-mind-stage]").forEach(button=>{
    button.setAttribute("aria-pressed",String(button.dataset.mindStage === stage));
    button.classList.toggle("on-route",route.has(button.dataset.mindStage));
  });
  document.querySelector(".mind-flow").classList.toggle("input-focus",isInput);
  $("mind-detail-title").textContent = selected.title;
  $("mind-shape").textContent = selected.shape;
  $("mind-description").textContent = selected.description;
  const diagram = $("mind-diagram");
  diagram.replaceChildren(mindPipeline(selected.pipeline));
  if (stage === "timeline") diagram.append(mindAttention(mindArchitecture.context));
  if (stage === "move") diagram.append(mindControls(mindArchitecture.motorGroups));
  if (stage === "vision") {
    const label = text("figcaption","Waiting for the observer camera preview.","mind-diagram-label");
    label.id = "mind-image-label";
    const figure = text("figure",null,"mind-figure");
    figure.append(mindMedia("mind-image",160,90,"Observer camera preview resized to 160 by 90 pixels"),label);
    diagram.append(figure);
  }
  if (stage === "hearing") {
    const label = text("figcaption","Waiting for a heard clip.","mind-diagram-label");
    label.id = "mind-wave-label";
    const figure = text("figure",null,"mind-figure");
    figure.append(mindMedia("mind-wave",300,96,"Stereo waveform from the latest heard clip"),label);
    const button = text("button","Play heard clip","mind-clip");
    Object.assign(button,{type:"button",id:"mind-heard-play",disabled:true});
    button.onclick = () => replaySound(`/api/minecraft/hearing/${game.senses.heard_sequence}`);
    diagram.append(figure,button);
  }
  if (stage === "voice") {
    const button = text("button","Play latest vocalization","mind-clip");
    Object.assign(button,{type:"button",id:"mind-voice-play",disabled:true});
    button.onclick = () => replaySound("/api/minecraft/voice");
    diagram.append(button);
  }
  if (stage === "body") {
    const readings = text("dl",null,"mind-data");
    readings.id = "mind-body-live";
    readings.setAttribute("aria-label","Latest observed body inputs");
    diagram.append(readings);
  }
  if (stage === "ink") {
    const readings = text("div",null,"mind-bytes");
    readings.id = "mind-ink-live";
    readings.setAttribute("aria-label","Latest observed print bytes in hexadecimal");
    diagram.append(readings);
  }
  const details = $("mind-steps");
  details.replaceChildren();
  for (const [title,description] of selected.details) {
    const row = text("div",null,"mind-step");
    row.append(text("dt",title),text("dd",description));
    details.append(row);
  }
  const {width,depth,context,heads} = mindArchitecture;
  $("mind-model-size").textContent = `Width ${width} · ${depth} temporal layers · ${heads} attention heads · ${context}-encounter window`;
  $("mind-timeline-depth").textContent = `${depth} attention ${depth === 1 ? "layer" : "layers"}`;
}

function openMindStage(stage) {
  paintMindStage(stage);
  if (game) paintMindObservation(game);
}

async function paintMindPicture(senses,capture) {
  const canvas = $("mind-image");
  if (!canvas || senses?.frame == null || canvas.dataset.frame === String(senses.frame)) return;
  if (capture?.displayStride === 0 && !canvas.hidden) {
    $("mind-image-label").textContent = "Last observer preview · camera display paused";
    return;
  }
  canvas.dataset.frame = String(senses.frame);
  try {
    const response = await fetch("/api/minecraft/view",{headers});
    if (!response.ok) throw Error("Observer preview unavailable");
    const bitmap = await createImageBitmap(await response.blob());
    if (canvas.isConnected && canvas.dataset.frame === String(senses.frame)) {
      canvas.getContext("2d").drawImage(bitmap,0,0,canvas.width,canvas.height);
      canvas.hidden = false;
      $("mind-image-label").textContent = capture?.displayStride === 0
        ? "Last observer preview · camera display paused" : "Observer preview · shown at the learner’s 160 × 90 resolution";
    }
    bitmap.close();
  } catch {
    if (canvas.dataset.frame === String(senses.frame)) delete canvas.dataset.frame;
  }
}

function drawMindWave(canvas, buffer) {
  const wav = new DataView(buffer);
  let channels, data, length;
  for (let cursor = 12; cursor+8 <= wav.byteLength;) {
    const size = wav.getUint32(cursor+4,true), start = cursor+8;
    const id = wav.getUint32(cursor);
    if (start+size > wav.byteLength) break;
    if (id === 0x666d7420 && size >= 16 && wav.getUint16(start,true) === 1 && wav.getUint16(start+14,true) === 16) {
      channels = wav.getUint16(start+2,true);
    }
    if (id === 0x64617461) { data = start; length = size; break; }
    cursor = start+size+(size%2);
  }
  if (channels !== 2 || !length || length % (2*channels)) return false;
  const {width,height} = canvas, frames = length/(2*channels);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0,0,width,height);
  for (let channel=0; channel<channels; channel++) {
    const middle = height/4 + channel*height/2;
    ctx.strokeStyle = channel ? "#efb98e" : "#a5dbc0";
    ctx.beginPath();
    for (let x=0; x<width; x++) {
      const first = Math.floor(x*frames/width), end = Math.min(frames,Math.ceil((x+1)*frames/width));
      let low = 0, high = 0;
      for (let index=first; index<end; index++) {
        const sample = wav.getInt16(data+(index*channels+channel)*2,true)/32768;
        low = Math.min(low,sample);
        high = Math.max(high,sample);
      }
      ctx.moveTo(x+0.5,middle-low*(height/4-2));
      ctx.lineTo(x+0.5,middle-high*(height/4-2)-0.5);
    }
    ctx.stroke();
  }
  return true;
}

async function paintMindHearing(sequence) {
  const canvas = $("mind-wave");
  if (!canvas) return;
  $("mind-heard-play").disabled = !(sequence >= 0);
  if (!(sequence >= 0) || canvas.dataset.sequence === String(sequence)) return;
  canvas.dataset.sequence = String(sequence);
  try {
    const response = await fetch(`/api/minecraft/hearing/${sequence}`,{headers});
    if (!response.ok) return;
    const wav = await response.arrayBuffer();
    if (!canvas.isConnected || canvas.dataset.sequence !== String(sequence)) return;
    canvas.hidden = !drawMindWave(canvas,wav);
    $("mind-wave-label").textContent = canvas.hidden ? "Waveform unavailable for this clip." : "Last heard clip · left above, right below";
  } catch {
    delete canvas.dataset.sequence;
  }
}

function paintMindObservation({state,senses,capture,learner,vocal,recognition}) {
  const config = learner?.architecture;
  const sizes = learner?.motor_sizes;
  const fields = {...config, heads:learner?.attention_heads,
    motorGroups:sizes?.length, motorScores:sizes?.reduce((sum,size)=>sum+size,0), bodyChannels:learner?.body_channels,
    printBytes:learner?.print_bytes};
  const architecture = {...defaultMindArchitecture};
  for (const field of Object.keys(architecture)) {
    if (Number.isSafeInteger(fields[field]) && fields[field] > 0) architecture[field] = fields[field];
  }
  if (Object.keys(architecture).some(field => architecture[field] !== mindArchitecture[field])) {
    mindArchitecture = architecture;
    paintMindStage(mindStage);
  }
  $("mind-tick").textContent = state.tick?.toLocaleString() ?? "—";
  $("mind-frame").textContent = senses?.frame?.toLocaleString() ?? "—";
  $("mind-updates").textContent = learner?.updates?.toLocaleString() ?? "—";
  const checkpoint = JSON.stringify([learner,recognition]);
  if (checkpoint !== mindCheckpoint) {
    showLearner($("minecraft-mind-status"),learner,recognition);
    mindCheckpoint = checkpoint;
  }
  if (mindStage === "vision") paintMindPicture(senses,capture);
  if (mindStage === "hearing") paintMindHearing(senses?.heard_sequence);
  if (mindStage === "voice") $("mind-voice-play").disabled = !vocal;
  if (mindStage === "body") {
    const panel = $("mind-body-live");
    const body = senses?.body;
    panel.replaceChildren();
    if (!body) {
      panel.append(text("div","Waiting for body sensations."));
      return;
    }
    const values = [["Sideways velocity",body[0].toFixed(3)],["Vertical velocity",body[1].toFixed(3)],
      ["Forward velocity",body[2].toFixed(3)],["On floor",body[3] ? "Yes" : "No"],
      ["Side contact",body[4] ? "Yes" : "No"],["Being carried",body[5] ? "Yes" : "No"],
      ["Felt hunger",`${Math.round(100*body[6])}%`]];
    if (body.length >= 9) values.push(["Reassuring touch",`${Math.round(100*body[7])}%`],
      ["Felt fatigue",`${Math.round(100*body[8])}%`]);
    if (body.length >= 12) values.push(["Hand contact",body[10] ? "Holding something" : "Empty hand"],
      ["Held action",body[11] ? "Underway" : "At rest"]);
    for (const [label,value] of values) {
      const row = text("div");
      row.append(text("dt",label),text("dd",value));
      panel.append(row);
    }
  }
  if (mindStage === "ink") {
    const panel = $("mind-ink-live");
    const encoded = senses?.text;
    const printKey = `${mindArchitecture.printBytes}:${encoded ?? ""}`;
    if (panel.dataset.print === printKey) return;
    panel.dataset.print = printKey;
    panel.replaceChildren();
    if (encoded) {
      const bytes = Uint8Array.from(atob(encoded),byte=>byte.charCodeAt(0)).slice(0,mindArchitecture.printBytes);
      const decoded = text("p",new TextDecoder().decode(bytes),"mind-print-readout");
      panel.append(decoded,text("span","Begin"));
      for (const byte of bytes) panel.append(text("span",byte.toString(16).padStart(2,"0")));
      panel.append(text("span","End"));
    } else panel.append(text("p","No print in the current observation."));
  }
}

function resourceMeter(label, value, max, reading, tone) {
  const row = text("div",null,`resource-meter ${tone}`);
  const title = text("div",null,"resource-meter-title");
  title.append(text("span",label),text("strong",reading));
  const meter = text("meter");
  meter.setAttribute("aria-label",label);
  meter.max = max;
  meter.value = value;
  row.append(title,meter);
  return row;
}

function showResources(panel, state, senses, stamina) {
  const body = state.ember_resources;
  panel.replaceChildren();
  if (!body) {
    panel.append(text("p","Waiting for Ember’s body readings."));
    return;
  }
  const meters = text("div",null,"resource-meters");
  meters.append(resourceMeter("Food",body.food,20,`${body.food} / 20`,"food"),
    resourceMeter("Health",body.health,body.max_health,`${body.health.toFixed(1)} / ${body.max_health}`,"health"));
  const sensations = senses?.body;
  if (stamina) {
    meters.append(resourceMeter("Stamina",stamina.remaining,stamina.capacity,
      `${stamina.remaining.toFixed(1)} / ${stamina.capacity.toFixed(1)}`,"stamina"));
  } else if (sensations?.length >= 9) {
    const percent = Math.round(100*(1-sensations[8]));
    meters.append(resourceMeter("Stamina",percent,100,`${percent}%`,"stamina"));
  }
  const readings = text("div",null,"resource-readings");
  if (sensations) measure(readings,"Felt hunger", `${Math.round(100*sensations[6])}%`);
  measure(readings,"Food reserve (saturation)", body.saturation.toFixed(1));
  if (sensations?.length >= 9) measure(readings,"Felt fatigue",`${Math.round(100*sensations[8])}%`);
  if (body.can_walk === false) measure(readings,"Movement", "Too hungry to walk");
  measure(readings,"Time of day",state.phase);
  if (state.ember_block_light != null) measure(readings,"Block light at Ember’s eyes",`${state.ember_block_light} / 15`);
  measure(readings,"Hearth date", `Year ${state.year} · Month ${state.month} · Day ${state.day} · ${state.season}`);
  panel.append(meters,readings,text("h4","Inventory"));
  if (!body.inventory.length) panel.append(text("p","Empty"));
  else {
    for (const item of body.inventory) {
      const held = item.slot === body.selected_slot || item.slot === 40;
      measure(panel,item.name,`${item.count}×${held ? " · In hand" : ""}`);
    }
  }
  const tables = Object.entries(state.serving_tables ?? {});
  if (tables.length) {
    panel.append(text("h4","Serving tables"));
    for (const [table, stock] of tables) {
      const portions = Object.entries(stock).map(([food,count])=>`${count}× ${food}`);
      measure(panel,table,portions.join(" · ") || "Empty trays");
    }
  }
  if (state.orchard_windfalls != null) measure(panel,"Fallen fruit in the orchard",state.orchard_windfalls.toLocaleString());
}

function plot(records) {
  const canvas = $("learning-chart"), ctx = canvas.getContext("2d");
  const box = canvas.getBoundingClientRect(), width = box.width, height = box.height;
  if (width === 0 || height === 0 || records.length === 0) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.ceil(width * scale); canvas.height = Math.ceil(height * scale);
  ctx.scale(scale,scale);
  const x1=48, y1=24, x2=width-14, y2=height-33;
  const low=records[0].updates, high=records.at(-1).updates;
  const ys=records.flatMap(row=>[row.bits_per_byte.reading,row.bits_per_byte.conversation]);
  const min=Math.floor(Math.min(...ys)*10)/10,max=Math.ceil(Math.max(...ys)*10)/10;
  const css=getComputedStyle(document.documentElement);
  const quiet=css.getPropertyValue("--quiet"), border=css.getPropertyValue("--border");
  ctx.font="11px monospace";
  for (let i=0;i<4;i++) {
    const y=y2-(y2-y1)*i/3;
    ctx.strokeStyle=border;ctx.beginPath();ctx.moveTo(x1,y);ctx.lineTo(x2,y);ctx.stroke();
    ctx.fillStyle=quiet;ctx.fillText((min+(max-min)*i/3).toFixed(2),6,y+4);
  }
  const series=[["reading","--mint"],["conversation","--amber"]];
  series.forEach(([key,color],i)=>{
    ctx.strokeStyle=css.getPropertyValue(color);
    ctx.fillStyle=ctx.strokeStyle;ctx.lineWidth=2;
    ctx.fillText(key,x1+i*90,13);
    ctx.beginPath();
    records.forEach((row,index)=>{
      const x=x1+(x2-x1)*(row.updates-low)/Math.max(1,high-low);
      const y=y2-(y2-y1)*(row.bits_per_byte[key]-min)/Math.max(0.1,max-min);
      if(index===0) ctx.moveTo(x,y);else ctx.lineTo(x,y);
    });ctx.stroke();
  });
  ctx.fillStyle=quiet;ctx.fillText(low.toLocaleString(),x1,y2+18);
  const highText=high.toLocaleString();
  if(high!==low)ctx.fillText(highText,x2-ctx.measureText(highText).width,y2+18);
  canvas.setAttribute("aria-label",`Held-out language loss across ${records.length} checkpoints. ${high.toLocaleString()} latest updates.`);
}

function renderMeasurements(data) {
  const recent=data.english.at(-1), stats=$("language-stats");
  const market=$("market-data"), audio=$("audio-data");
  const motor=$("motor-data"), grammar=$("acceptability");
  const capture=$("capture-data");
  stats.replaceChildren();market.replaceChildren();audio.replaceChildren();motor.replaceChildren();grammar.replaceChildren();capture.replaceChildren();
  if (recent) {
    const values=[["Updates",recent.updates.toLocaleString()],["Reading · bits per byte",recent.bits_per_byte.reading.toFixed(3)],
      ["Conversation · bits per byte",recent.bits_per_byte.conversation.toFixed(3)]];
    for (const [name,value] of values) {
      const cell=text("div");cell.append(text("span",name,"result-label"),text("strong",value,"metric"));stats.append(cell);
    }
  } else stats.append(text("p","Language measurements will appear after a checkpoint is evaluated."));
  if(data.acceptability) {
    const report=data.acceptability;
    const percent=(hit,total)=>`${(100*hit/total).toFixed(1)}%`;
    measure(grammar,`Grammar contrasts at ${report.updates.toLocaleString()} updates`,percent(report.correct,report.pairs));
    measure(grammar,"Grammar contrasts of equal byte length",percent(...report.equal_byte_pairs));
  }
  if (data.market) {
    const tests={count:"Visible count",change:"Change between views",claim:"Check a claim",fiction:"Count in a story"};
    for(const [key,label] of Object.entries(tests)) {
      const score=data.market.ordinary[key];
      if (score) measure(market,label,`${score.correct} / ${score.trials}`);
    }
    const pairs=data.market.paired_claims;
    if(pairs) measure(market,"Both views of the same claim",`${pairs.correct_on_both_views} / ${pairs.pairs}`);
  } else market.append(text("p","No saved market evaluation is available."));
  if(data.hearing) {
    measure(audio,"Checkpoint updates",data.hearing.updates.toLocaleString());
    if(data.hearing.town) measure(audio,"Town word error",`${(100*data.hearing.town.word_error).toFixed(1)}%`);
    if(data.hearing.public) measure(audio,"Other held-out word error",`${(100*data.hearing.public.word_error).toFixed(1)}%`);
    audio.append(text("p","Scores use held-out text rendered as sound. Lower word error is better."));
  } else audio.append(text("p","The listening benchmark will appear after the first evaluation."));
  const body=data.motor_spatial || data.motor;
  if(body) {
    const near=body.practiced_distance.uncomfortable_with_food;
    const farther=body.new_distance.uncomfortable_with_food;
    const calm=body.new_distance.comfortable_with_food;
    measure(motor,"Ate when uncomfortable at practiced distances",`${near.ate} / ${near.trials}`);
    measure(motor,"Ate when uncomfortable at held-out distances",`${farther.ate} / ${farther.trials}`);
    measure(motor,"Ate when comfortable at held-out distances",`${calm.ate} / ${calm.trials}`);
    motor.append(text("p",`Body practice uses Hearth physics. These results are from a checkpoint at ${body.updates.toLocaleString()} training updates.`));
  } else motor.append(text("p","Body-practice measurements will appear after the first evaluation."));
  if(data.capture?.length) {
    const labels={inspect:"Inspection",accelerated:"Accelerated with observer camera",training:"Learner camera only",
      matched_clock:"Learner camera and client clock follow server"};
    for(const profile of data.capture) {
      measure(capture,labels[profile.profile],`${profile.game_ticks_per_second} ticks/s · ${profile.camera_frames_per_second} sampled frames/s`);
    }
  } else capture.append(text("p","No camera throughput measurements are available."));
  plot(data.english);
}

async function loadMeasurements() {
  if (!access) {showError("Open the complete deck link to see training measurements.");return;}
  try {
    const reply=await fetch("/api/learning",{headers});
    if(!reply.ok) throw Error("Training measurements are unavailable.");
    measured=await reply.json();
    if(view==="learning") renderMeasurements(measured);
  } catch(error) {
    if(view==="learning") showError(error.message);
  }
}

$("refresh").onclick=loadMeasurements;
new ResizeObserver(()=>{if (view==="learning" && measured) plot(measured.english);}).observe($("learning-chart"));
$("views").addEventListener("click",event=>{
  const button=event.target.closest("[data-view]");
  if(button) select(button.dataset.view);
});
$("minecraft-mind").addEventListener("click",event=>{
  const button = event.target.closest("[data-mind-stage]");
  if (!button) return;
  openMindStage(button.dataset.mindStage);
  if (matchMedia("(max-width:995px)").matches) {
    $("mind-detail").scrollIntoView({block:"start"});
    $("mind-detail-title").focus({preventScroll:true});
  }
});
openMindStage(mindStage);
fetch("/api/deck").then(async response=>{
  if(!response.ok) throw Error("Hearth did not return its list of sessions.");
  const {benches,minecraft}=await response.json();
  voxelDeck = minecraft === true;
  if (voxelDeck && access && benches.includes("inside")) {
    $("mind-earlier").href = `/bench/inside/#${new URLSearchParams({access})}`;
    $("mind-earlier").hidden = false;
  }
  ready = voxelDeck ? new Set(["minecraft","inside","learning","resources"]) : new Set([...benches,"learning","design"]);
  document.querySelectorAll("[data-view]").forEach(button=>{button.hidden=!ready.has(button.dataset.view);});
  select(ready.has(start.get("view")) ? start.get("view") : voxelDeck ? "minecraft" : "town");
  if(!access) showError("Open the complete deck link to use live observations.");
}).catch(error=>showError(error.message));
