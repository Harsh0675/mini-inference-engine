// Runs the Python engine off the page's main thread, so the page stays responsive.
"use strict";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/";
const ENGINE = ["__init__.py", "loader.py", "tokenizer.py", "model.py", "generate.py"];
// Exact sizes, so a cut-off download is noticed.
const FILES = { "config.json": 861, "tokenizer.json": 2104556, "model.safetensors": 269060552 };
const TOTAL = Object.values(FILES).reduce((a, b) => a + b, 0);

let chat = null;
let stopped = false;

const say = (text) => postMessage({ type: "status", text });

async function text(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${url}: the server answered ${response.status}`);
  return response.text();
}

async function modelFile(base, name, cache, onBytes) {
  const url = base + name;
  const saved = cache && (await cache.match(url));
  const response = saved || (await fetch(url));
  if (!response.ok) throw new Error(`${name}: the server answered ${response.status}`);

  const data = new Uint8Array(FILES[name]);
  let received = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > data.length) { received = -1; break; }
    data.set(value, received);
    received += value.length;
    onBytes(value.length);
  }
  if (received !== data.length) {
    if (saved) await cache.delete(url);
    throw new Error(`${name} did not download completely. Try again.`);
  }
  // Saving is a convenience; a full or private browser can refuse it.
  if (cache && !saved) await cache.put(url, new Response(data)).catch(() => {});
  return data;
}

async function load({ base, save }) {
  say("Starting Python in your browser");
  importScripts(PYODIDE + "pyodide.js");
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage("numpy");

  py.FS.mkdirTree("/app/engine");
  py.FS.mkdirTree("/model");
  for (const name of ENGINE) py.FS.writeFile("/app/engine/" + name, await text("py/engine/" + name));
  py.FS.writeFile("/app/bridge.py", await text("py/bridge.py"));

  const cache = save && self.caches ? await caches.open("smollm2-135m").catch(() => null) : null;
  let done = 0;
  let reported = 0;
  say("Getting the model");
  for (const name of Object.keys(FILES)) {
    const data = await modelFile(base, name, cache, (bytes) => {
      done += bytes;
      if (done - reported > 1e6 || done === TOTAL) {
        reported = done;
        postMessage({ type: "progress", done, total: TOTAL });
      }
    });
    py.FS.writeFile("/model/" + name, data, { canOwn: true });
  }

  say("Loading the model into memory. This can take a minute.");
  py.runPython("import sys; sys.path.insert(0, '/app')");
  chat = py.pyimport("bridge").load("/model");
  py.FS.unlink("/model/model.safetensors"); // the weights are in Python's memory now
  postMessage({ type: "ready" });
}

async function answer({ question }) {
  stopped = false;
  const start = performance.now();
  let count = 0;
  chat.ask(question);
  while (!stopped) {
    const piece = chat.next_piece();
    if (piece === undefined) break;
    count += 1;
    postMessage({ type: "piece", text: piece });
    await new Promise((resolve) => setTimeout(resolve)); // let a Stop message arrive
  }
  postMessage({
    type: "done",
    reason: stopped ? "stopped" : chat.reason,
    count,
    seconds: (performance.now() - start) / 1000,
  });
}

onmessage = async ({ data }) => {
  if (data.type === "stop") { stopped = true; return; }
  try {
    await (data.type === "load" ? load(data) : answer(data));
  } catch (error) {
    postMessage({ type: "error", during: data.type, message: String(error).slice(-300) });
  }
};
