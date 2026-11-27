"use strict";

const el = (id) => document.getElementById(id);
const record = el("recording");
const archive = record ? JSON.parse(record.textContent) : null;
const access = archive ? null : new URLSearchParams(window.location.hash.slice(1)).get("access");
const mounted = location.pathname.startsWith("/bench/");
const endpoint = path => mounted ? path : `/${path}`;
if (mounted) document.body.classList.add("observation-deck");
const canvas = el("workshop");
const ctx = canvas.getContext("2d");
const W = 900;
const H = 395;
const rails = { x: 69, right: 831 };
let frames = archive ? archive.frames : [];
let info = archive ? archive.info : null;
let index = 0;
let running = false;
let timer = null;
let playbackVersion = 0;
let pending = false;
let streamRequest = null;
let freezing = null;
let view = "observer";
let speaker = null;
let audioOn = false;
let audioChosen = false;
const playingWaves = new Map();
const roomAudio = new Set();
let roomAudioNext = 0;
let tickOfLastSound = null;
const spoke = new Map();
const grid = Array.from({length: 13}, () => document.createElement("span"));
el("camera").replaceChildren(...grid);

const px = (value) => 450 + value * 123;
const radius = (x, y, w, h, r, fill, stroke) => {
  ctx.beginPath(); ctx.roundRect(x, y, w, h, r);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.stroke(); }
};
function line(a, b, c, d, color, width = 1) {
  ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(c, d); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  ctx.lineWidth = 1;
}
function type(value, x, y, color = "#9cb0b1", size = 15, align = "left") {
  ctx.fillStyle = color; ctx.font = `500 ${size}px system-ui,sans-serif`; ctx.textAlign = align;
  ctx.fillText(value, x, y);
}
function circle(x, y, r, color, stroke) {
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
  if (stroke) { ctx.strokeStyle = stroke; ctx.stroke(); }
}
function background() {
  ctx.fillStyle = "#19252a"; ctx.fillRect(0, 0, W, H);
  for (let x = 0; x <= W; x += 24) line(x, 0, x, H, "#233238");
  for (let y = 0; y <= H; y += 24) line(0, y, W, y, "#233238");
}
function waves(x, y, color, left) {
  ctx.strokeStyle = color;
  for (const r of [8, 14, 20]) {
    ctx.beginPath(); ctx.arc(x, y, r, left ? 2.55 : -0.59, left ? 3.73 : 0.59); ctx.stroke();
  }
}
function drawObserver(frame) {
  const {canisters, ember, caregiver, voice} = frame;
  background();
  radius(rails.x, 143, rails.right - rails.x, 107, 10, "#26353b", "#42535a");
  for (let x = 100; x <= 800; x += 38) line(x, 239, x + 13, 239, "#44575d");
  type("CAREGIVER SIDE", 70, 41, "#8ca3a6", 13);
  type("EMBER’S RAIL", 70, 364, "#8ca3a6", 13);
  line(70, 341, 830, 341, "#4f6268", 3);
  line(70, 330, 830, 330, "#34474e", 2);
  for (let x = 86; x <= 824; x += 22) line(x, 332, x, 340, "#536971");
  if (frame.access !== "Shared view") {
    line(470, 134, 782, 134, "#68838a", 2);
    for (let x = 475; x < 782; x += 12) line(x, 134, x + 6, 126, "#68838a");
    type("divider", 786, 135, "#9aadae", 13);
  }

  const caregiverX = px(caregiver.position);
  const caregiverTarget = canisters[caregiver.target];
  if (caregiver.lamp != null) {
    const aim = px(caregiver.lamp);
    ctx.beginPath(); ctx.moveTo(caregiverX, 112); ctx.lineTo(aim - 28, 197); ctx.lineTo(aim + 28, 197);
    ctx.closePath(); ctx.fillStyle = "#8ee7b32a"; ctx.fill();
    line(caregiverX, 112, aim, 165, "#8ee7b3", 2);
    circle(aim, 151, 5, "#aaf0c6");
  }
  if (caregiverTarget && frame.active) {
    const x = px(caregiverTarget.position);
    line(caregiverX, 111, x, 146, "#548a7c", 2);
  }
  radius(caregiverX - 21, 75, 42, 46, 12, "#78b9a8", "#a6ddcc");
  radius(caregiverX - 13, 86, 26, 13, 5, "#1d544c");
  circle(caregiverX - 8, 92.5, 2.4, "#c2f2e6");
  circle(caregiverX + 8, 92.5, 2.4, "#c2f2e6");
  type(info.caregiverName || "Caregiver", caregiverX, 63, "#d7eee8", 16, "center");
  if (voice.caregiver) waves(caregiverX + 26, 94, "#a3ead3", false);

  for (const tray of frame.trays || []) {
    const x = px(tray.position);
    const violet = tray.color === "violet";
    const rim = violet ? "#bb9bef" : "#8bdbab";
    radius(x - 36, 207, 72, 21, 6, violet ? "#47345e" : "#2b5546", rim);
    type(`${tray.color[0].toUpperCase()}${tray.color.slice(1)} tray`, x, 247, rim, 14, "center");
  }

  if (Number.isFinite(frame.observer.lamp)) {
    const x = px(frame.observer.lamp);
    ctx.beginPath(); ctx.moveTo(x - 7, 111); ctx.lineTo(x + 7, 111);
    ctx.lineTo(x + 37, 217); ctx.lineTo(x - 37, 217); ctx.closePath();
    ctx.fillStyle = "rgba(246, 209, 130, 0.26)"; ctx.fill();
    radius(x - 8, 103, 16, 10, 3, "#e8c679");
  }

  canisters.forEach((item, i) => {
    const x = px(item.position);
    const red = item.color === "red";
    const amber = item.color === "amber";
    const label = item.size ? `${item.size[0].toUpperCase()}${item.size.slice(1)} ${item.color}` :
      item.effect ? `${item.color[0].toUpperCase()}${item.color.slice(1)} · ${item.effect}` :
      `${item.color[0].toUpperCase()}${item.color.slice(1)} canister`;
    const well = item.size ? 47 : 62;
    if (!frame.trays) radius(x - well, 154, well * 2, 78, 9, "#1d2a2e", "#3c5055");
    if (item.effect) radius(x - well, 154, well * 2, 78, 9, null, "#a38354");
    if (item.effect === "leaking") {
      const offset = Math.sin(frame.age / 3) * 4;
      ctx.beginPath(); ctx.ellipse(x + 24, 214, 27 + offset, 8, 0, 0, Math.PI * 2);
      ctx.fillStyle = "#4b8e78"; ctx.fill();
      circle(x+16, 203 + offset, 4, "#83bea2");
    }
    const drift = item.effect === "jammed" ? 2.5 * Math.sin(frame.age * .88) : 0;
    const half = item.size === "small" ? 13 : 19;
    const lift = item.carried ? -32 : item.deposited ? 10 : 0;
    const rim = (item.size === "small" ? 177 : 164) + lift;
    const edge = amber ? "#f6c662" : red ? "#ec9582" : "#82b7d9";
    radius(x - half + drift, rim, half * 2, 208 + lift - rim, 6,
      amber ? "#a9792f" : red ? "#b8574d" : "#457ca0", edge);
    radius(x - half * .58 + drift, rim - 5, half * 1.16, 8, 3, edge);
    line(x - half * .74 + drift, rim + 17, x + half * .74 + drift, rim + 17, edge, 2);
    if (item.effect === "jammed") { line(x - 27, 171, x - 32, 178, "#ddad63"); line(x + 27, 171, x + 32, 178, "#ddad63"); }
    if (item.marked) circle(x + 29, 168, 6, "#e0ba68");
    type(label, x, 227 + (item.carried ? -100 : item.deposited ? -49 : 0), item.effect ? "#f0ce9a" : "#bacacc", 14, "center");
    if (item.size && item.effect) type(item.effect, x, 246, "#f0ce9a", 13, "center");
    if (frame.observer.surveyPlates) type(frame.observer.surveyPlates[i].toUpperCase(), x, 137, "#a3ead3", 13, "center");
    if (i === caregiver.openCover) {
      line(x - 10, 151, x + 9, 141, "#a3ead3", 4);
    } else if (frame.active && i === caregiver.target) circle(x, 148, 3, "#91dcc3");
    if (frame.active && i === frame.observer.hose) {
      line(x, 209, x + 42, 243, "#94b6d6", 3);
      circle(x + 42, 243, 4, "#b4d5ef");
    }
  });

  if (frame.observer.blind) {
    radius(px(-1.54), 133, px(1.54) - px(-1.54), 111, 4, "#303c48", "#71839a");
    type("Blind drawn", px(0), 194, "#adb8c6", 14, "center");
  }

  const left = px(ember.feet[0]), right = px(ember.feet[1]), center = (left + right) / 2;
  if (frame.observer.supply != null) {
    const station = px(frame.observer.supply);
    const contact = frame.observer.inContact;
    const flowing = frame.observer.supplyFlowing ?? contact;
    radius(station - 18, 254, 36, 70, 7, "#554979", "#a99ad5");
    radius(station - 9, 263, 18, 28, 4, flowing ? "#e1d7fa" : "#8c79bd");
    const label = frame.observer.supplyOpen === false ? "Supply closed" : flowing ? "Supply flowing" : "Supply";
    type(label, station, 244, "#d1c5ef", 14, "center");
  }
  if (frame.observer.supplyScreen != null) {
    const screen = px(frame.observer.supplyScreen);
    radius(screen - 4, 252, 8, 72, 2, "#536268", "#a8b8bd");
    type(frame.observer.maraSeesPort ? "Mara can see the port" : "Port screened from Mara",
      screen, 346, "#bacacc", 12, "center");
  }
  const held = ember.load > 0.4 ? canisters.reduce((a, b) => Math.abs(px(a.position) - center) <
    Math.abs(px(b.position) - center) ? a : b) : null;
  if (held) {
    const x = px(held.position);
    line(center, 281, x, 240, "#cda06c", 3);
    line(x - 7 * (1 - ember.jaw), 239, x - 12 * (1 - ember.jaw), 230, "#ffd595", 3);
    line(x + 7 * (1 - ember.jaw), 239, x + 12 * (1 - ember.jaw), 230, "#ffd595", 3);
  }
  line(left, 326, center - 11, 301, "#c99265", 3);
  line(right, 326, center + 11, 301, "#c99265", 3);
  ember.feet.forEach((foot, i) => radius(px(foot) - 16, 322, 32, 10, 4,
    ember.pads[i] > 0.5 ? "#ffc180" : "#704e39", "#c58b5d"));
  radius(center - 28, 272, 56, 35, 9, "#da955a", "#efb681");
  radius(center - 19, 278, 38, 13, 4, "#764e36");
  circle(center + 11, 284, 2.7, "#ffe7b3");
  type("Ember", center, 362, "#f2c094", 16, "center");
  if (voice.ember) waves(center + 33, 289, "#f2bf79", false);
  if (frame.observer.work > 0.02) {
    radius(690, 269, 116, 8, 4, "#34474e");
    radius(690, 269, 116 * Math.min(1, frame.observer.work / 1.75), 8, 4, "#8acdb3");
    type("Repair progress", 747, 294, "#a5babc", 13, "center");
  }
}
function rgb(sample) {
  return `rgb(${sample.slice(0, 3).map(value => Math.round(value * 228 + 18)).join(",")})`;
}
function drawCamera(samples, label) {
  background();
  type(label, 70, 63, "#e6eeec", 23);
  const start = 70;
  const gap = (W - 2 * start) / samples.length;
  samples.forEach((sample, i) => {
    const x = start + i * gap;
    radius(x, 100, gap - 3, 139, 5, rgb(sample), "#455c61");
    const upper = Math.round(sample[3] * 220 + 18);
    const lower = Math.round(sample[4] * 220 + 18);
    radius(x, 247, gap - 3, 18, 3, `rgb(${upper},${upper},${upper})`);
    radius(x, 271, gap - 3, 18, 3, `rgb(${lower},${lower},${lower})`);
  });
  line(450, 299, 450, 312, "#98b9b3");
  type("Left", 70, 326, "#9cb0b1", 16);
  type("Ahead", 450, 334, "#d8e7e4", 16, "center");
  type("Right", 830, 326, "#9cb0b1", 16, "right");
}
const townInset = {x:22, y:16};
function drawTown(frame) {
  background();
  if (view !== "observer") {
    const side = 34;
    const x0 = (W - side * frame.camera.length) / 2;
    type("Light near Ember", W/2, 32, "#e6eeec", 17, "center");
    frame.camera.forEach((row, y) => row.forEach((color, x) => {
      ctx.fillStyle = `rgb(${color.join(",")})`;
      ctx.fillRect(x0 + x * side, 51 + y * side, side - 1, side - 1);
    }));
    return;
  }
  const town = frame.town;
  const dx = (W - 2*townInset.x) / town.tiles[0].length;
  const dy = (H - 2*townInset.y) / town.tiles.length;
  const left = (x) => townInset.x + dx*x;
  const top = (y) => townInset.y + dy*y;
  const plot = ([x,y]) => [left(x+.5), top(y+.5)];
  for (let y=0; y<town.tiles.length; y++) {
    town.tiles[y].forEach((kind,x) => {
      ctx.fillStyle = `rgb(${town.palette[kind].join(",")})`;
      ctx.fillRect(left(x), top(y), dx+.3, dy+.3);
      if (kind===2) line(left(x), top(y), left(x+1), top(y), "#adb5aa35");
    });
  }
  for (const place of town.places) {
    const [x0,y0,x1] = place.bounds;
    const x = left((x0+x1+1)/2);
    const y = top(y0 + 1.2);
    radius(x-56,y-11,112,22,5,"#1d292b");
    type(place.name,x,y+5,"#d7e7de",14,"center");
    const [doorX,doorY] = plot(place.door);
    radius(doorX-6,doorY-8,12,16,3,"#dbca9d");
  }
  type("Square", left(15.5), top(7.8), "#e8e2cc", 16, "center");
  for (const item of town.items) {
    const [x,y] = plot(item.at);
    circle(x+(item.holder ? 8 : 0),y+(item.holder ? 3 : 0),4.2,`rgb(${item.color.join(",")})`,"#19342c");
  }
  for (const [origin,target] of town.gestures || []) {
    const distance = Math.hypot(target[0]-origin[0],target[1]-origin[1]);
    if (!distance) continue;
    const scale = Math.min(1.45/distance,1);
    const end = origin.map((value,i) => value + (target[i]-value)*scale);
    line(...plot(origin),...plot(end),"#f5d2aa",2.6);
  }
  for (const person of town.people) {
    const [x,y] = plot(person.at);
    circle(x,y,7.6,`rgb(${person.color.join(",")})`,"#20342e");
    type(person.name,x,y+20,"#f9eedf",13,"center");
  }
  if (town.lantern) {
    const [x,y] = plot(town.lantern);
    circle(x,y,21,"#ffd9792b","#ffe5a16b");
    circle(x,y,5,"#ffdf83");
  }
  const [x,y] = plot(frame.ember.position);
  radius(x-10,y-8,20,16,5,"#f4b16a","#ffd591");
  type("Ember",x,y-11,"#ffd6a5",14,"center");
}

function paintHearing(frame) {
  el("hearing-row").hidden = !frame.soundHistory;
  if (!frame.soundHistory) return;
  const spectrum = el("hearing").getContext("2d");
  spectrum.fillStyle = "#10191a";
  spectrum.fillRect(0, 0, 300, 48);
  frame.soundHistory.forEach((tick, x) => tick.forEach((energy, band) => {
    if (!energy) return;
    spectrum.fillStyle = `rgba(150, 239, 196, ${energy / 255})`;
    spectrum.fillRect(10 * x, 4 * (11 - band), 10, 4);
  }));
}

let emberEventsOnly = true;
function paintEvents(frame) {
  if (view !== "observer") return;
  const town = Boolean(frame.town);
  el("town-event-filter").hidden = !town;
  el("ember-events").setAttribute("aria-pressed", emberEventsOnly);
  el("all-events").setAttribute("aria-pressed", !emberEventsOnly);
  const events = town && emberEventsOnly ?
    frame.emberEvents ?? frame.events.filter(event => /^Ember(?:\b|:)/.test(event.text)) : frame.events;
  el("no-events").hidden = events.length > 0 || !town;
  el("events").replaceChildren(...events.slice(-8).reverse().map(event => {
    const li = document.createElement("li");
    const seek = document.createElement("button");
    seek.type = "button"; seek.textContent = `Tick ${event.tick}`;
    seek.disabled = !frames.some(item => item.tick === event.tick);
    seek.onclick = () => {
      pause();
      const found = frames.findIndex(item => item.tick === event.tick);
      if (found >= 0) { index = found; tickOfLastSound = null; paint(); }
    };
    const text = document.createElement("span"); text.textContent = event.text;
    li.append(seek, text);
    return li;
  }));
}

function paintTown(frame, historical) {
  el("town-guide").hidden = Boolean(archive || info.bodyCases) || view !== "observer" || historical;
  el("clear-guide").disabled = pending || !frame.town.lantern;
  el("town-people").hidden = view !== "observer" || frame.town.people.length === 0;
  const bodyCase = el("body-case");
  el("body-lab-controls").hidden = !info.bodyCases || view !== "observer" || Boolean(archive);
  if (info.bodyCases && !bodyCase.options.length) {
    for (const [value, name] of Object.entries(info.bodyCases)) bodyCase.add(new Option(name, value));
  }
  if (frame.motor) {
    el("town-drive").textContent = frame.motor.movement;
    el("town-grip-drive").textContent = `${Math.round(100 * frame.motor.pressure)}%`;
    bodyCase.value = frame.motor.case;
  }
  el("town-motor").hidden = !frame.motor;
  el("town-support-row").hidden = !info.development;
  el("town-support").textContent = `${Math.round(100 * (frame.ember.support || 0))}%`;
  bodyCase.disabled = pending;
  el("town-ember-activity").hidden = !frame.activity;
  el("town-ember-activity").textContent = frame.activity ?? "";
  el("town-writing").hidden = !frame.writing.length;
  el("town-words").replaceChildren(...frame.writing.map(words => {
    const item = document.createElement("li"); item.textContent = words; return item;
  }));
  if (view === "observer") {
    el("town-residents").replaceChildren(...frame.town.people.map(person => {
      const item = document.createElement("li"), name = document.createElement("b");
      name.textContent = person.name;
      const activity = person.unavailable ? " · waiting to reconnect" : person.thinking ? " · thinking" : "";
      item.append(name, `${activity} · ${person.goal}`); return item;
    }));
  }
  const dialogue = frame.dialogue;
  el("caregiver-label").textContent = view === "observer" && dialogue ? dialogue.speaker : "Local sound";
  el("caregiver-voice").textContent = view === "observer" ? dialogue?.words || "Quiet" : frame.audioSlice !== undefined ? "Speech" : "Quiet";
  el("town-interpreted-row").hidden = !info.townListening;
  el("town-interpreted").textContent = frame.inferredSpeech?.words || "Waiting for a turn";
  el("town-speech-status").hidden = Boolean(info.townListening);
  el("town-speech-status").textContent = "Nearby residents can hear you. Ember answers written notes in this session.";
  el("town-note").hidden = Boolean(archive) || !info.townReading;
  el("town-note").querySelector("button").disabled = pending || frame.answering;
  const written = frame.response;
  const answer = frame.answering ? frame.activity || "Ember is preparing a reply…" :
    written?.error ? "Ember's reply could not be played." : written?.words ?
    `${written.source === "sound" ? "Ember answers" : "Ember wrote"} “${written.words}”${written.heard ? ` · Heard as “${written.heard}”` : ""}` : "";
  if (el("town-answer").textContent !== answer) el("town-answer").textContent = answer;
  el("repairs").textContent = info.bodyCases ? frame.motor.bites : frame.tallies.repairs;
  el("completed-label").textContent = info.bodyCases ? "bites" : "lanterns reached";
  paintHearing(frame);
  paintEvents(frame);
}

function paint() {
  const frame = frames[index];
  if (!frame) return;
  publishObservation();
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== W * ratio || canvas.height !== H * ratio) {
    canvas.width = W * ratio; canvas.height = H * ratio;
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const inTown = info.task === "town";
  if (inTown) drawTown(frame);
  else if (view === "observer") drawObserver(frame);
  else if (view === "anticipation") drawCamera(frame.anticipatedCamera, "Ember’s anticipated view");
  else drawCamera(frame.camera, "Local light samples");

  const historical = index < frames.length - 1;
  el("mode").textContent = archive ? (running ? "Replay playing" : "Recorded run") :
    historical ? "History" : running ? "Live" : "Paused";
  el("mode").classList.toggle("playing", running);
  el("session").textContent = info.origin;
  el("session").title = `${info.checkpoint} · ${info.trainingFrames.toLocaleString()} training ticks`;
  if (info.emberHearsAudio) el("audio").title = "Play the sounds exchanged in Hearth";
  else if (info.learnedVoice) el("audio").title = "Play Ember’s learned audio and the caregiver’s text read aloud";
  el("world-title").textContent = inTown ? "Town" : "Workshop";
  el("scene-title").textContent = inTown ? "Town map" : "Workshop floor";
  el("visibility").textContent = inTown ? (view === "observer" ? `Ember · ${frame.observer.place}` : "Only nearby light and sound") : view === "observer" ? frame.access :
    view === "anticipation" ? "What Ember expects the camera to see" : "Local camera and bodily signals";
  el("scene-desc").textContent = inTown ? `Town, tick ${frame.tick}. ${view === "observer" ? frame.observer.place : "Local light samples"}.` : view === "observer" ?
    `Tick ${frame.tick}. Ember’s feet are at ${frame.ember.feet.map(n => n.toFixed(2)).join(" and ")}. ${frame.access}.` :
    `Tick ${frame.tick}. Thirteen ${view === "anticipation" ? "anticipated" : "local camera"} samples.`;
  el("observer").setAttribute("aria-pressed", view === "observer");
  el("ember-view").setAttribute("aria-pressed", view === "ember");
  el("anticipation").hidden = !frame.anticipatedCamera;
  el("anticipation").setAttribute("aria-pressed", view === "anticipation");
  el("reserve-row").hidden = view !== "observer";
  el("event-panel").hidden = view !== "observer";
  el("play").textContent = running ? "Pause" : "Play";
  el("play").disabled = !running && !!archive && !historical;
  el("back").disabled = pending || index === 0;
  el("step").disabled = pending || (!!archive && !historical);
  el("restart").disabled = pending;
  el("cue").hidden = !!archive || info.cue == null;
  el("cue").value = info.cue || "original";
  el("cue").disabled = pending;
  el("timeline").max = frames.length - 1;
  el("timeline").value = index;
  el("timeline").disabled = pending;
  el("timeline").setAttribute("aria-valuetext", `Tick ${frame.tick}`);
  el("time").textContent = `Tick ${frame.tick.toLocaleString()}`;
  el("rail-camera-row").hidden = inTown;
  if (!inTown) {
    el("town-ember-activity").hidden = true;
    el("town-speech-status").hidden = true;
    el("town-interpreted-row").hidden = true;
    el("town-motor").hidden = true;
    el("town-support-row").hidden = true;
  }
  el("talk-title").textContent = inTown ? "Conversation" : "Voice";
  el("visitor-label").textContent = inTown ? "Speak nearby" : "Speak to Ember";
  el("ember-voice-row").hidden = inTown;
  el("timeout-tally").hidden = inTown;
  el("speak-to-ember").hidden = Boolean(archive) || !info.humanSpeech;
  el("run-with-speech").hidden = !info.liveTransport;
  el("visitor-speech").disabled = pending;
  el("speak-to-ember").querySelector("button").disabled = pending;

  for (const [key, value] of Object.entries({
    jaw: frame.ember.jaw, load: frame.ember.load, sensation: frame.ember.sensation,
    reserve: frame.observer.reserve / 100,
  })) {
    el(key).value = value;
    el(`${key}-value`).textContent = `${Math.round(100 * value)}%`;
  }
  if (inTown) { paintTown(frame, historical); return; }
  const gaze = view === "observer" ? frame.observer.surveyGaze : null;
  const work = view === "observer" ? frame.observer.workGaze : null;
  const deliveryAim = view === "observer" ? frame.observer.deliveryAim || [] : [];
  grid.forEach((cell, i) => {
    cell.style.background = rgb(frame.camera[i]);
    cell.classList.toggle("reference", gaze?.reference === i || deliveryAim[0] === i);
    cell.classList.toggle("neighbor", gaze?.neighbor === i || deliveryAim[1] === i);
    cell.classList.toggle("work-target", work === i);
  });
  const fields = deliveryAim.map((aim, i) => Number.isInteger(aim) ? `${["Spool", "Tray"][i]} at sample ${aim + 1}` : "").filter(Boolean);
  el("survey-gaze").hidden = !gaze && !fields.length;
  el("survey-gaze").textContent = gaze ? `Reference at sample ${gaze.reference + 1} · Neighbor at sample ${gaze.neighbor + 1}` : fields.join(" · ");
  el("work-gaze").hidden = !Number.isInteger(work);
  el("work-gaze").textContent = Number.isInteger(work) ? `Guiding the grip toward sample ${work + 1}` : "";
  const detail = frame.namingCamera;
  el("naming-camera-row").hidden = !detail;
  if (detail) {
    const panel = el("naming-camera");
    if (panel.children.length !== detail.length) {
      panel.replaceChildren(...detail.map(() => document.createElement("span")));
      panel.style.gridTemplateColumns = `repeat(${detail.length}, minmax(0, 1fr))`;
    }
    detail.forEach((light, i) => { panel.children[i].style.background = rgb(light); });
  }
  paintHearing(frame);
  const spans = frame.observer.soundSpans;
  el("sound-spans-row").hidden = view !== "observer" || !spans;
  if (!el("sound-spans-row").hidden) {
    const graph = el("sound-spans").getContext("2d");
    graph.clearRect(0, 0, 300, 32);
    spans.forEach((groups, row) => groups.forEach(([center, width], index) => {
      const y = 16 * row + 3 + 6 * (index % 2);
      graph.fillStyle = row ? "#e5bf80" : "#96efc4";
      graph.globalAlpha = 0.44;
      graph.fillRect(300 * (center - width), y + 2, 600 * width, 2);
      graph.globalAlpha = 1;
      graph.fillRect(300 * center, y, 1, 6);
    }));
  }
  el("caregiver-model").hidden = !info.caregiverModel;
  el("caregiver-model").textContent = frame.observer.caregiverError || info.caregiverModel || "";
  el("caregiver-label").textContent = frame.observer.humanTurn ? "You" : info.caregiverName || "Caregiver";
  el("naming-controls").hidden = Boolean(archive) || !info.humanNaming;
  el("name-memory-row").hidden = view !== "observer" || !info.humanNaming;
  el("name-memory").textContent = frame.observer.rememberedNames ?? "";
  if (info.humanNaming) {
    const lamp = el("name-lamp");
    if (lamp.options.length !== frame.canisters.length + 1) {
      lamp.replaceChildren(new Option("Lamp off", ""), ...frame.canisters.map((_, i) => new Option("", i)));
    }
    frame.canisters.forEach((spool, i) => { lamp.options[i + 1].textContent = `${spool.size} ${spool.color} spool`; });
    const showing = frame.canisters.findIndex(spool => Math.abs(spool.position - frame.observer.lamp) < 0.035);
    lamp.value = frame.observer.lamp != null && showing >= 0 ? String(showing) : "";
    lamp.disabled = pending || frame.observer.blind;
    el("rearrange").disabled = pending || frame.observer.blind || !frame.observer.canRearrange;
  }
  el("caregiver-goal-row").hidden = view !== "observer" || !frame.observer.caregiverGoal;
  el("caregiver-goal").textContent = frame.observer.caregiverGoal || "";
  const activity = {work: "Repairing", show: "Showing a fitting", wait: "Waiting",
    supply: "Helping at the supply port"}[frame.observer.caregiverActivity];
  el("caregiver-activity-row").hidden = view !== "observer" || !activity;
  el("caregiver-activity").textContent = activity || "";
  el("inspection-window-row").hidden = view !== "observer" || !frame.observer.inspectionWindow;
  el("inspection-window").textContent = frame.observer.inspectionWindow || "";
  el("survey-task-row").hidden = view !== "observer" || !frame.observer.surveyTask;
  el("survey-task").textContent = frame.observer.surveyTask || "";
  el("remembered-row").hidden = view !== "observer" || !frame.observer.followupLesson;
  el("remembered").textContent = Number.isInteger(frame.observer.rememberedTick)
    ? `From tick ${frame.observer.rememberedTick}` : "None yet";
  for (const [id, value] of [["delivery-order", frame.observer.deliveryOrder], ["delivery-result", frame.observer.deliveryResult]]) {
    el(`${id}-row`).hidden = view !== "observer" || !value;
    el(id).textContent = value || "";
  }
  el("caregiver-heard-row").hidden = view !== "observer" || !frame.observer.caregiverHeard;
  el("caregiver-heard").textContent = frame.observer.caregiverHeard || "";
  for (const actor of ["caregiver", "ember"]) {
    const output = el(`${actor}-voice`);
    const message = frame.messages?.[actor];
    output.textContent = (view !== "observer" && message && info.emberHearsAudio
      && (message.audio !== undefined || info.audioTickSeconds) ? "Audio" : message?.text)
      || (frame.voice[actor] ? `${frame.voice[actor]} Hz` : "Quiet");
    output.classList.toggle("speaking", Boolean(frame.voice[actor]) || message?.tick >= frame.tick - 1);
  }
  el("repairs").textContent = frame.tallies.repairs;
  el("completed-label").textContent = info.task === "delivery" ? "placements" : "repairs";
  el("timeouts").textContent = frame.tallies.timeouts;
  paintEvents(frame);
}

async function getState(operation = null, fields = {}) {
  const headers = access ? {Authorization: `Bearer ${access}`} : {};
  const settings = operation ? {
    method: "POST",
    headers: {...headers, "Content-Type": "application/json"},
    body: JSON.stringify({op: operation, revision: frames.at(-1).revision, ...fields}),
  } : {headers};
  const response = await fetch(endpoint(operation ? "control" : "state"), settings);
  if (response.status === 401) throw new Error("Open the complete inspector link to access this workshop.");
  if (!response.ok) throw new Error(`Workshop request failed (${response.status})`);
  return response.json();
}
function error(message) {
  el("error").textContent = message;
  el("error").hidden = !message;
}
function stopWaves() {
  for (const node of playingWaves.values()) node.stop();
  playingWaves.clear();
  for (const node of roomAudio) node.stop();
  roomAudio.clear();
  roomAudioNext = 0;
}

function queueSound(encoded) {
  const speed = running ? Number(el("speed").value) : 1;
  const now = speaker.currentTime;
  const slice = info.audioTickSeconds / speed;
  if (roomAudioNext <= now) roomAudioNext = now + (running ? 0.20 : 0.004);
  const begin = roomAudioNext;
  roomAudioNext += slice;
  if (!encoded) return;
  const wav = Uint8Array.from(atob(encoded), letter => letter.charCodeAt(0));
  const header = new DataView(wav.buffer);
  const samples = (wav.length - 44) / 2;
  const buffer = speaker.createBuffer(1, samples, header.getUint32(24, true));
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < samples; i++) channel[i] = header.getInt16(44 + 2 * i, true) / 32768;
  const node = speaker.createBufferSource();
  node.buffer = buffer;
  node.playbackRate.value = speed;
  node.connect(speaker.destination);
  node.onended = () => roomAudio.delete(node);
  roomAudio.add(node);
  node.start(begin);
}
async function playWave(source, event, version) {
  try {
    let bytes;
    if (archive) {
      bytes = Uint8Array.from(atob(archive.audio[event.audio]), letter => letter.charCodeAt(0)).buffer;
    } else {
      const response = await fetch(endpoint(`audio/${event.audio}`), {headers: access ? {Authorization: `Bearer ${access}`} : {}});
      if (!response.ok) return;
      bytes = await response.arrayBuffer();
    }
    const buffer = await speaker.decodeAudioData(bytes);
    if (!audioOn || version !== playbackVersion || spoke.get(source) !== event.tick) return;
    playingWaves.get(source)?.stop();
    const node = speaker.createBufferSource();
    playingWaves.set(source, node);
    node.onended = () => { if (playingWaves.get(source) === node) playingWaves.delete(source); };
    if (source === "workshop" && running) node.playbackRate.value = Number(el("speed").value);
    node.buffer = buffer; node.connect(speaker.destination); node.start();
  } catch (failure) { error(`Could not play the workshop audio. ${failure.message}`); }
}
function sound(frame) {
  if (!audioOn || !speaker || tickOfLastSound === frame.tick) return;
  tickOfLastSound = frame.tick;
  if (info.audioTickSeconds) {
    if (archive || frame.liveSound !== undefined || frame.audioSlice === undefined && info.liveTransport) {
      queueSound(archive ? archive.audio[frame.audioSlice] : frame.liveSound);
      return;
    }
    if (frame.audioSlice !== undefined) {
      spoke.set("workshop", frame.tick);
      playWave("workshop", {tick: frame.tick, audio: frame.audioSlice}, playbackVersion);
    }
    return;
  }
  if (frame.messages) {
    const voice = window.speechSynthesis?.getVoices().find(item => item.localService && item.lang.startsWith("en"));
    for (const [source, event] of Object.entries(frame.messages)) {
      if (!event || event.tick < frame.tick - 1 || spoke.get(source) === event.tick) continue;
      spoke.set(source, event.tick);
      if (event.audio !== undefined) { playWave(source, event, playbackVersion); continue; }
      if (!voice || (info.learnedVoice && source === "ember")) continue;
      const text = new SpeechSynthesisUtterance(event.text);
      text.voice = voice;
      speechSynthesis.speak(text);
    }
  }
  for (const f of [frame.voice.caregiver, frame.voice.ember]) {
    if (!f) continue;
    const note = speaker.createOscillator(), level = speaker.createGain(), time = speaker.currentTime;
    note.frequency.value = f;
    level.gain.setValueAtTime(0, time);
    level.gain.linearRampToValueAtTime(0.10, time + 0.008);
    level.gain.exponentialRampToValueAtTime(0.001, time + 0.15);
    note.connect(level); level.connect(speaker.destination);
    note.start(time); note.stop(time + 0.16);
  }
}

function accept(frame, follow = true) {
  const last = frames.at(-1);
  if (frame.revision < last.revision) return;
  if (frame.tick === last.tick) {
    frames[frames.length - 1] = {...last, ...frame};
  } else {
    frames.push(frame);
    if (frames.length > 1220) {
      index = Math.max(0, index - frames.length + 1200);
      frames = frames.slice(-1200);
    }
  }
  if (follow) index = frames.length - 1;
}

async function stream(version) {
  if (freezing) await freezing;
  if (!running || version !== playbackVersion) return;
  const request = new AbortController();
  streamRequest = request;
  let incomplete = "";
  try {
    const response = await fetch(endpoint(`stream?speed=${el("speed").value}`), {
      headers: access ? {Authorization: `Bearer ${access}`} : {}, signal: request.signal,
    });
    if (!response.ok) throw new Error(`The live stream failed (${response.status}).`);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    while (running && version === playbackVersion) {
      const {value, done} = await reader.read();
      if (done) break;
      if (version !== playbackVersion) return;
      const lines = (incomplete + value).split("\n");
      incomplete = lines.pop();
      for (const line of lines) {
        const packet = JSON.parse(line);
        if (!packet.frame) continue;
        packet.frame.liveSound = packet.sound ?? null;
        accept(packet.frame);
        sound(packet.frame);
      }
      paint();
    }
    if (running && version === playbackVersion) {
      pause();
      error("The stream stopped. Press Play to reconnect.");
    }
  } catch (failure) {
    if (!request.signal.aborted) { pause(); error(failure.message); }
  } finally {
    if (streamRequest === request) streamRequest = null;
  }
}

async function advance() {
  if (pending || frames.length === 0) return;
  if (freezing) await freezing;
  error("");
  if (index < frames.length - 1) {
    index += 1;
  } else if (!archive) {
    pending = true; paint();
    try {
      const state = await getState("step");
      if (state.frame.revision !== frames.at(-1).revision) {
        frames.push(state.frame);
        if (frames.length > 1220) frames = frames.slice(-1200);
      }
      index = frames.length - 1;
    } catch (failure) {
      pause(); error(failure.message);
    } finally { pending = false; }
  }
  if (archive && index === frames.length - 1) pause();
  paint(); sound(frames[index]);
}
function pause() {
  running = false; playbackVersion += 1; clearTimeout(timer); timer = null; paint();
  if (streamRequest) {
    streamRequest.abort();
    streamRequest = null;
    freezing = getState("pause").then(({frame}) => {
      accept(frame, index === frames.length - 1);
      paint();
    }).catch(failure => error(failure.message)).finally(() => { freezing = null; });
  }
  if (window.speechSynthesis) speechSynthesis.cancel();
  stopWaves();
}
async function playback(version) {
  if (!running || version !== playbackVersion) return;
  if (!archive && info.liveTransport && index === frames.length - 1) { await stream(version); return; }
  const started = performance.now();
  await advance();
  const interval = info.audioTickSeconds ? 1000 * info.audioTickSeconds : 230;
  const left = interval / Number(el("speed").value) - (performance.now() - started);
  if (running && version === playbackVersion) timer = setTimeout(() => playback(version), Math.max(0, left));
}
function toggle() {
  if (running) { pause(); return; }
  if (el("play").disabled || !frames.length) return;
  running = true; playbackVersion += 1; paint(); playback(playbackVersion);
}
el("play").onclick = toggle;
el("step").onclick = () => { pause(); advance(); };
el("back").onclick = () => { pause(); index = Math.max(0, index - 1); tickOfLastSound = null; spoke.clear(); paint(); };
el("timeline").oninput = () => {
  const next = Number(el("timeline").value);
  pause(); index = next; tickOfLastSound = null; spoke.clear(); paint();
};
el("speed").onchange = () => {
  if (running) { pause(); toggle(); }
};
async function restart(operation = "restart", fields = {}) {
  if (pending) return;
  pause(); pending = true; paint();
  try {
    if (freezing) await freezing;
    if (!archive && frames.length) {
      const result = await getState(operation, fields);
      frames = [result.frame]; info = result.info;
    }
    index = 0; tickOfLastSound = null; spoke.clear(); error("");
  } catch (failure) { error(failure.message); }
  finally { pending = false; paint(); }
}
el("restart").onclick = () => restart();
el("cue").onchange = (event) => restart("cue", {cue:event.currentTarget.value});
el("body-case").onchange = (event) => restart("body_case", {case:event.currentTarget.value});
async function takeTurn(action, fields = {}) {
  if (pending || !frames.length || archive) return false;
  if (!["speak", "guide", "write"].includes(action) || !info.liveTransport) pause();
  pending = true; paint();
  try {
    if (freezing) await freezing;
    const result = await getState(action, fields);
    accept(result.frame);
    error("");
    return true;
  } catch (failure) { error(failure.message); }
  finally { pending = false; paint(); }
  return false;
}
el("speak-to-ember").onsubmit = async (event) => {
  event.preventDefault();
  const input = el("visitor-speech");
  const speech = input.value.trim();
  if (new TextEncoder().encode(speech).length > 60) { error("Use up to 60 bytes for this speaking turn."); return; }
  if (info.liveTransport && !audioChosen) setSound(true);
  if (await takeTurn("speak", {speech})) {
    input.value = "";
    input.focus();
    if (!running && info.liveTransport && el("run-when-speaking").checked) toggle();
  }
};
el("town-note").onsubmit = async event => {
  event.preventDefault();
  const input = el("visitor-note");
  const note = input.value.trim();
  if (new TextEncoder().encode(note).length > 160) { error("Use a shorter note."); return; }
  if (!audioChosen) setSound(true);
  if (await takeTurn("write", {note})) {
    input.value = "";
    if (!running && el("run-when-speaking").checked) toggle();
  }
};
el("name-lamp").onchange = (event) => {
  const value = event.currentTarget.value;
  takeTurn("lamp", {spool: value === "" ? null : Number(value)});
};
el("rearrange").onclick = () => takeTurn("rearrange");
el("clear-guide").onclick = () => takeTurn("guide", {spot:null});
el("ember-events").onclick = () => { emberEventsOnly = true; paint(); };
el("all-events").onclick = () => { emberEventsOnly = false; paint(); };
canvas.onclick = (event) => {
  if (info?.task !== "town" || info.bodyCases || view !== "observer" || archive || index !== frames.length - 1) return;
  const town = frames[index].town, box = canvas.getBoundingClientRect();
  const x = Math.floor(((event.clientX - box.left) / box.width * W - townInset.x) / (W - 2*townInset.x) * town.tiles[0].length);
  const y = Math.floor(((event.clientY - box.top) / box.height * H - townInset.y) / (H - 2*townInset.y) * town.tiles.length);
  const square = town.tiles[y]?.[x];
  if (square === undefined || square === 2) return;
  takeTurn("guide", {spot:[x,y]});
};
el("observer").onclick = () => { view = "observer"; paint(); };
el("ember-view").onclick = () => { view = "ember"; paint(); };
el("anticipation").onclick = () => { view = "anticipation"; paint(); };
async function setSound(enabled) {
  try {
    if (enabled) {
      if (!speaker) speaker = new AudioContext();
      await speaker.resume();
    }
    audioOn = enabled;
    if (!audioOn) {
      stopWaves();
      if (window.speechSynthesis) speechSynthesis.cancel();
    }
    el("audio").textContent = audioOn ? "Sound on" : "Sound off";
    el("audio").setAttribute("aria-pressed", audioOn);
  } catch (failure) { error(failure.message); }
}
el("audio").onclick = () => { audioChosen = true; setSound(!audioOn); };
function publishObservation() {
  if (!mounted || parent === window) return;
  const frame = frames[index];
  if (!frame) return;
  const inTown = info?.task === "town";
  const hearing = inTown && !info.townListening ? "Sound reaches the microphone" :
    info?.emberHearsAudio ? "Learned sound input" : "—";
  parent.postMessage({kind:"hearth-frame",tick:frame.tick,playing:running,
    place:inTown ? frame.observer.place : (info?.origin?.split(" · ")[0] || "Workshop"),
    activity:frame.activity || frame.messages?.ember?.text || "On the rail",hearing},location.origin);
}
window.addEventListener("message",event=>{
  if (!mounted || event.source !== parent || event.origin !== location.origin) return;
  if (event.data?.kind === "hearth-suspend" && running) pause();
  if (event.data?.kind === "hearth-status") publishObservation();
});
document.addEventListener("keydown", (event) => {
  if (["INPUT","BUTTON","SELECT","TEXTAREA"].includes(event.target.tagName)) return;
  const controls = {" ": "play", "ArrowLeft": "back", "ArrowRight": "step"};
  const control = controls[event.key];
  if (control) { event.preventDefault(); el(control).click(); }
});
if (archive) paint();
else getState().then(state => { frames = [state.frame]; info = state.info; paint(); })
  .catch(failure => { el("mode").textContent = "Unavailable"; error(failure.message); });
