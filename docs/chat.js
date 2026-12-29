// The "Ask it yourself" section. The work happens in worker.js.
"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const HUB = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/";

  // While developing, ?model=<folder> loads a local copy instead of downloading one.
  const local = ["localhost", "127.0.0.1"].includes(location.hostname)
    && new URLSearchParams(location.search).get("model");
  const base = local ? new URL(local, location.href).href : HUB;

  let worker = null;

  function answering(busy) {
    $("send").disabled = busy;
    $("halt").disabled = !busy;
  }

  function fail(during, message) {
    if (during === "ask") {
      $("replyStatus").textContent = `The answer failed: ${message}`;
      answering(false);
      return;
    }
    worker.terminate();
    worker = null;
    $("progress").hidden = true;
    $("load").hidden = false;
    $("load").disabled = false;
    $("load").textContent = "Try again";
    $("loadStatus").textContent =
      `The model did not load. It needs a good connection and about 1 GB of free memory. (${message})`;
  }

  const handlers = {
    status: ({ text }) => { $("loadStatus").textContent = text; },
    progress: ({ done, total }) => {
      $("progress").value = done / total;
      $("loadStatus").textContent = `Getting the model: ${Math.round(done / 1e6)} of ${Math.round(total / 1e6)} MB`;
    },
    ready: () => {
      $("load").hidden = true;
      $("progress").hidden = true;
      $("loadStatus").textContent = "The model is ready.";
      $("askForm").hidden = false;
      $("question").focus();
    },
    piece: ({ text }) => {
      $("reply").textContent += text;
      $("replyStatus").textContent = "Writing";
    },
    done: ({ reason, count, seconds }) => {
      const why = { stopped: "Stopped. ", length: "Cut off at the length limit. " }[reason] || "";
      $("replyStatus").textContent = `${why}${count} tokens in ${seconds.toFixed(1)} seconds.`;
      answering(false);
    },
    error: ({ during, message }) => fail(during, message),
  };

  $("load").addEventListener("click", () => {
    $("load").disabled = true;
    $("progress").hidden = false;
    worker = new Worker("worker.js");
    worker.onmessage = ({ data }) => handlers[data.type](data);
    worker.onerror = (event) => fail("load", event.message || "the browser stopped the background task");
    worker.postMessage({ type: "load", base, save: !local });
  });

  $("askForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const question = $("question").value.trim();
    if (!question || $("send").disabled) return;
    answering(true);
    $("replyPart").hidden = false;
    $("reply").textContent = "";
    $("replyStatus").textContent = "Reading your question";
    worker.postMessage({ type: "ask", question });
  });

  $("halt").addEventListener("click", () => worker.postMessage({ type: "stop" }));
})();
