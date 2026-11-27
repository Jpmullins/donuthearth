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
  $("clock").textContent = data.tick == null ? "—" : `Tick ${data.tick.toLocaleString()}`;
  $("place").textContent = data.place || "—";
  $("activity").textContent = data.activity || "—";
  $("hearing").textContent = data.hearing || "—";
  connection(data.playing ? "World running" : "World paused", Boolean(data.playing));
}

function select(next) {
  if (next === view || !ready.has(next)) return;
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
  const world = !["inside","design","learning"].includes(view);
  $("readouts").hidden = !world;
  $("learning").hidden = view !== "learning";
  if (view === "learning") {
    connection("Training measurements");
    loadMeasurements();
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
  stats.replaceChildren();market.replaceChildren();audio.replaceChildren();motor.replaceChildren();grammar.replaceChildren();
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
fetch("/api/deck").then(async response=>{
  if(!response.ok) throw Error("Hearth did not return its list of sessions.");
  const {benches}=await response.json();
  ready=new Set([...benches,"learning","design"]);
  document.querySelectorAll("[data-view]").forEach(button=>{button.hidden=!ready.has(button.dataset.view);});
  select(ready.has(start.get("view")) ? start.get("view") : "town");
  if(!access) showError("Open the complete deck link to use live observations.");
}).catch(error=>showError(error.message));
