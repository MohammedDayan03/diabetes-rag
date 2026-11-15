/* Healthcare RAG Assistant (pixel edition) - sprite engine for the scene
   plus the client for POST /api/ask, which runs the project's real chain. */
(function () {
  "use strict";

  /* ------------------------------------------------------------------ *
   * 1. Setup
   * ------------------------------------------------------------------ */

  var canvas = document.getElementById("scene");
  var form = document.getElementById("intake-form");
  var button = document.getElementById("check");
  var input = document.getElementById("question");
  var result = document.getElementById("result");

  if (!canvas || !canvas.getContext) return;

  var ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;

  var W = canvas.width;   // 192
  var H = canvas.height;  // 120
  var FLOOR = 104;

  /* Palette: one character per colour, "." is transparent. */
  var PAL = {
    ".": null,
    h: "#5b3a29", // hair
    s: "#f3c69e", // skin
    d: "#d59f74", // skin shadow
    e: "#241f1c", // eye
    m: "#b8634f", // mouth
    c: "#fbfcfe", // doctor coat
    q: "#dbe2ec", // coat shadow
    p: "#3d5f8a", // trousers
    P: "#2c4666", // trousers shadow
    u: "#242a35", // shoes
    T: "#3a4b5c", // stethoscope tube
    n: "#1b2733", // stethoscope bell
    z: "#6f83a8"  // sleep "z"
  };

  /* ------------------------------------------------------------------ *
   * 2. Sprites
   * ------------------------------------------------------------------ */

  /* Doctor: 14 wide x 30 tall, facing right. */
  var DOCTOR = [
    ".....hhhh.....",
    "....hhhhhh....",
    "....hhssss....",
    "....hssssss...",
    "....hssseess..",
    "....ssssmsss..",
    ".....sssss....",
    "......sds.....",
    "...cccccccc...",
    "..cccccccccc..",
    "..ccTccccTcc..",
    "..ccTccccTcc..",
    "..cccccccccc..",
    "..cccccccccc..",
    "..cccccccccc..",
    "..cccccccccc..",
    "..qccccccccq..",
    "..cccccccccc..",
    "...cccccccc...",
    "....pppppp....",
    "....pppppp....",
    "....pppppp....",
    "...pppppppp...",
    "...PPPPPPPP...",
    "...pppppppp...",
    "...pppppppp...",
    "...pppppppp...",
    "...pppppppp...",
    "...uu....uu...",
    "..uuu....uuu.."
  ];

  /* Doctor's outstretched arm + stethoscope bell: 11 wide x 3 tall. */
  var ARM = [
    "cccccssTTn.",
    "cccccssTTnn",
    "ccccc...nn."
  ];

  /* Patient's head resting on the pillow: 10 wide x 8 tall. */
  var PATIENT_HEAD = [
    "...hhhhhh.",
    "..hhhhsss.",
    "..hssssss.",
    "..sseeees.",
    "..sssss...",
    "...ssmss..",
    "....sss...",
    "....ddd..."
  ];

  /* Little sleep bubble: 3 wide x 3 tall. */
  var ZED = [
    "zzz",
    "..z",
    "zzz"
  ];

  /* Blinking pixel heart: 5 wide x 4 tall. */
  var HEART = [
    "rr.rr",
    "rrrrr",
    ".rrr.",
    "..r.."
  ];
  var HEART_C = { r: "#ff5d5d" };

  function drawSprite(sprite, x, y, colors) {
    var map = colors || PAL;
    for (var r = 0; r < sprite.length; r++) {
      var row = sprite[r];
      for (var col = 0; col < row.length; col++) {
        var fill = map[row.charAt(col)];
        if (!fill) continue;
        ctx.fillStyle = fill;
        ctx.fillRect(x + col, y + r, 1, 1);
      }
    }
  }

  /* ------------------------------------------------------------------ *
   * 3. Scenery
   * ------------------------------------------------------------------ */

  function drawRoom() {
    ctx.fillStyle = "#cfe6e2";
    ctx.fillRect(0, 0, W, FLOOR);

    /* lower wall band */
    ctx.fillStyle = "#b8d6d1";
    ctx.fillRect(0, FLOOR - 16, W, 16);
    ctx.fillStyle = "#9ec2bc";
    ctx.fillRect(0, FLOOR - 16, W, 1);

    /* floor tiles */
    for (var x = 0; x < W; x += 8) {
      for (var y = FLOOR; y < H; y += 8) {
        var odd = (x / 8 + (y - FLOOR) / 8) % 2;
        ctx.fillStyle = odd ? "#bccbc5" : "#cdd8d3";
        ctx.fillRect(x, y, 8, 8);
      }
    }
  }

  function drawWindow() {
    var x = 112, y = 14, w = 32, h = 24;
    ctx.fillStyle = "#6b7889";
    ctx.fillRect(x - 2, y - 2, w + 4, h + 4);
    ctx.fillStyle = "#aee3f5";
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#cdeefb";
    ctx.fillRect(x, y, w, 4);
    /* clouds */
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(x + 4, y + 6, 9, 3);
    ctx.fillRect(x + 6, y + 4, 5, 2);
    ctx.fillRect(x + 19, y + 14, 10, 3);
    ctx.fillRect(x + 21, y + 12, 6, 2);
    /* frame cross */
    ctx.fillStyle = "#6b7889";
    ctx.fillRect(x, y + h / 2 - 1, w, 2);
    ctx.fillRect(x + w / 2 - 1, y, 2, h);
    /* sill */
    ctx.fillStyle = "#8b98a8";
    ctx.fillRect(x - 3, y + h + 2, w + 6, 2);
  }

  function drawClock(t) {
    var x = 48, y = 14;
    ctx.fillStyle = "#6b7889";
    ctx.fillRect(x, y, 16, 16);
    ctx.fillStyle = "#f7f9fc";
    ctx.fillRect(x + 2, y + 2, 12, 12);
    /* hour hand (static-ish) + minute hand (spinning, because video time) */
    ctx.fillStyle = "#2b3540";
    ctx.fillRect(x + 8, y + 5, 1, 4);
    var a = t * 0.7;
    var mx = Math.round(x + 8 + Math.cos(a) * 4);
    var my = Math.round(y + 8 + Math.sin(a) * 4);
    ctx.fillStyle = "#e2564d";
    ctx.fillRect(mx, my, 1, 1);
  }

  /* ---- heart monitor ---------------------------------------------- */

  var BEAT = [0, 0, 0, 0, 1, -1, 0, 0, 2, 0, -6, 4, -2, 0, 1, 0, 0, 1, 0, 0, 0, 0];
  var ecg = BEAT.slice();
  var beatIndex = 0;
  var ecgClock = 0;

  function drawMonitor(t) {
    /* stand */
    ctx.fillStyle = "#6b7889";
    ctx.fillRect(20, 76, 5, 24);
    ctx.fillStyle = "#4d5a68";
    ctx.fillRect(14, 100, 17, 4);

    /* case */
    ctx.fillStyle = "#2b3540";
    ctx.fillRect(6, 46, 36, 30);
    ctx.fillStyle = "#3d4a58";
    ctx.fillRect(8, 48, 32, 26);

    /* screen */
    ctx.fillStyle = "#07130d";
    ctx.fillRect(10, 52, 28, 18);

    /* faint grid */
    ctx.fillStyle = "#0e2a1e";
    for (var gx = 12; gx < 38; gx += 4) {
      for (var gy = 54; gy < 70; gy += 4) ctx.fillRect(gx, gy, 1, 1);
    }

    /* trace */
    ctx.fillStyle = "#7cf29c";
    for (var i = 0; i < ecg.length; i++) {
      var v = ecg[i];
      ctx.fillRect(10 + i, 61 - v, 1, v < -3 ? 3 : (v > 2 ? 2 : 1));
    }
    ctx.fillStyle = "#d8ffe4";
    ctx.fillRect(10 + ecg.length - 1, 61 - ecg[ecg.length - 1], 1, 2);

    /* blinking heart + rate */
    if (Math.sin(t * 6) > -0.2) drawSprite(HEART, 32, 54, HEART_C);
    ctx.fillStyle = "#7cf29c";
    ctx.font = "5px monospace";
    ctx.textBaseline = "top";
    ctx.fillText("72", 32, 60);

    /* buttons */
    ctx.fillStyle = "#e2564d"; ctx.fillRect(12, 71, 4, 2);
    ctx.fillStyle = "#f6d64a"; ctx.fillRect(18, 71, 4, 2);
    ctx.fillStyle = "#7cf29c"; ctx.fillRect(24, 71, 4, 2);
  }

  /* ---- bed + patient ---------------------------------------------- */

  function drawBed() {
    ctx.fillStyle = "#78502f";
    ctx.fillRect(48, 102, 5, 2);
    ctx.fillRect(145, 102, 5, 2);

    ctx.fillStyle = "#9a6b45";                       /* wooden frame */
    ctx.fillRect(44, 96, 110, 6);
    ctx.fillStyle = "#78502f";
    ctx.fillRect(44, 100, 110, 2);

    ctx.fillStyle = "#f7f9fc";                       /* mattress + sheet */
    ctx.fillRect(44, 86, 110, 10);
    ctx.fillStyle = "#dde5ee";
    ctx.fillRect(44, 94, 110, 2);

    ctx.fillStyle = "#ffffff";                       /* pillow */
    ctx.fillRect(124, 80, 26, 8);
    ctx.fillStyle = "#dfe7f0";
    ctx.fillRect(124, 86, 26, 2);
  }

  function drawPatient(t) {
    var breath = Math.sin(t * 1.7) > 0.35 ? 1 : 0;

    /* pyjama shoulders */
    ctx.fillStyle = "#bfe0ea";
    ctx.fillRect(112, 80, 22, 8);
    ctx.fillStyle = "#a3cfdc";
    ctx.fillRect(112, 86, 22, 2);

    /* blanket */
    ctx.fillStyle = "#2fa6a6";
    ctx.fillRect(52, 84, 74, 12);
    ctx.fillStyle = "#258f8f";
    ctx.fillRect(60, 86, 1, 8);
    ctx.fillRect(92, 86, 1, 8);
    ctx.fillRect(112, 86, 1, 6);
    ctx.fillStyle = "#228a8a";
    ctx.fillRect(52, 94, 74, 2);

    /* knees rising with each breath */
    ctx.fillStyle = "#2fa6a6";
    ctx.fillRect(66, 80 - breath, 20, 4 + breath);
    ctx.fillStyle = "#258f8f";
    ctx.fillRect(66, 82 - breath, 20, 1);

    /* sleeping eye line already in sprite; add a slow blinking "z" */
    var phase = (t % 4.5) / 4.5;
    if (phase < 0.85) {
      drawSprite(
        ZED,
        143 - Math.round(phase * 5),
        70 - Math.round(phase * 16),
        { z: phase < 0.55 ? "#6f83a8" : "#9fb2d0" }
      );
    }

    drawSprite(PATIENT_HEAD, 130, 72);
  }

  /* ---- doctor ------------------------------------------------------ */

  function drawDoctor(t) {
    var bob = Math.sin(t * 2.4) > 0.55 ? -1 : 0;         /* idle sway */
    var tap = Math.sin(t * 5.5) > 0 ? 0 : 1;             /* stethoscope press */

    drawSprite(DOCTOR, 90, 74 + bob);
    drawSprite(ARM, 102, 84 + bob + tap);
  }

  /* ---- speech bubble ----------------------------------------------- */

  /* All bubble timing runs off frame deltas so the clock source is always
     the same one (RAF timestamps) — no mixing with performance.now(). */
  var bubble = { on: false, full: "", shown: 0, life: 0, typeClock: 0 };

  function say(text, ms) {
    bubble.on = true;
    bubble.full = text;
    bubble.shown = 0;
    bubble.life = ms || 3200;
    bubble.typeClock = 0;
  }

  function wrapWords(text, maxChars) {
    var words = text.split(" ");
    var lines = [];
    var line = "";
    for (var i = 0; i < words.length; i++) {
      var candidate = line ? line + " " + words[i] : words[i];
      if (candidate.length > maxChars && line) {
        lines.push(line);
        line = words[i];
      } else {
        line = candidate;
      }
      if (lines.length === 3) break;
    }
    if (line && lines.length < 3) lines.push(line);
    return lines;
  }

  function drawBubble() {
    var x = 44, y = 40, w = 58, h = 32;

    ctx.fillStyle = "#241f1c";
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(x + 2, y + 2, w - 4, h - 4);

    /* tail pointing at the doctor */
    ctx.fillStyle = "#241f1c";
    ctx.fillRect(x + w - 16, y + h, 10, 6);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(x + w - 14, y + h, 6, 4);

    ctx.fillStyle = "#241f1c";
    ctx.font = "6px monospace";
    ctx.textBaseline = "top";

    var lines = wrapWords(bubble.full, 13);
    var textY = y + Math.max(4, Math.round((h - lines.length * 8) / 2));
    var used = 0;
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      var visible = Math.max(0, Math.min(line.length, bubble.shown - used));
      used += line.length;
      ctx.fillText(line.slice(0, visible), x + 5, textY + i * 8);
    }
  }

  /* ------------------------------------------------------------------ *
   * 4. Animation loop
   * ------------------------------------------------------------------ */

  var last = 0;

  function frame(now) {
    var t = now / 1000;
    var dt = last ? Math.min(now - last, 100) : 16;
    last = now;

    /* scroll the ECG trace */
    ecgClock += dt;
    if (ecgClock > 110) {
      ecgClock = 0;
      ecg.shift();
      ecg.push(BEAT[beatIndex % BEAT.length]);
      beatIndex++;
    }

    drawRoom();
    drawWindow();
    drawClock(t);
    drawMonitor(t);
    drawBed();
    drawPatient(t);
    drawDoctor(t);

    if (bubble.on) {
      bubble.life -= dt;
      bubble.typeClock += dt;
      while (bubble.typeClock >= 55) {
        bubble.typeClock -= 55;
        if (bubble.shown < bubble.full.length) bubble.shown++;
      }
      if (bubble.life <= 0) bubble.on = false;
      else drawBubble();
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
  var introTimer = window.setTimeout(function () { say("HI! I'M DR. BYTE.", 3500); }, 700);


  /* ------------------------------------------------------------------ *
   * 5. Ask the assistant - POST /api/ask runs the real retrieval chain
   *    (Chroma + all-MiniLM-L6-v2 + Ollama gemma4), see server.py.
   * ------------------------------------------------------------------ */

  var API = "/api/ask";
  var TIMEOUT_MS = 420000;            /* local 8B model: measured 175-221s/answer */
  var busy = false;

  function typeInto(el, text) {
    var i = 0;
    if (el._timer) window.clearInterval(el._timer);
    el.textContent = "";
    el._timer = window.setInterval(function () {
      i++;
      el.textContent = text.slice(0, i);
      if (i >= text.length) window.clearInterval(el._timer);
    }, 16);
  }

  function esc(str) {
    return String(str).replace(/[&<>"]/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch];
    });
  }

  /* Filenames -> something a patient would recognise. */
  function prettySource(name) {
    var base = String(name || "guideline").replace(/\.pdf$/i, "");
    if (/^who/i.test(base)) return "WHO GUIDELINES";
    if (/type-2-diabetes/i.test(base)) return "NICE NG28";
    return base.length > 22 ? base.slice(0, 21) + "\u2026" : base;
  }

  function citeLabel(src) {
    var label = prettySource(src.source);
    return src.page ? label + " \u00b7 p." + src.page : label;
  }

  function teaser(answer) {
    var words = String(answer).replace(/\s+/g, " ").trim().split(" ");
    return words.slice(0, 5).join(" ").toUpperCase();
  }

  function renderLoading() {
    result.className = "result is-loading";
    result.innerHTML =
      '<p class="result__kicker">RETRIEVAL IN PROGRESS</p>' +
      '<h3 class="result__title">SEARCHING THE GUIDELINES&hellip;</h3>' +
      '<p class="say">Matching your question against the guideline index, ' +
        'then answering from those passages only. It runs on this machine, ' +
        'so give gemma4 a few minutes.</p>';
  }

  function renderError(message) {
    result.className = "result is-error";
    result.innerHTML =
      '<p class="result__kicker">LOOKUP FAILED</p>' +
      '<h3 class="result__title">AN ERROR OCCURRED</h3>' +
      '<p class="say"></p>';
    typeInto(result.querySelector(".say"), message);
  }

  function sourcesBlock(sources) {
    if (!sources.length) return "";
    var items = sources.map(function (s) {
      return "<li><strong>" + esc(citeLabel(s)) + "</strong><span>" +
        esc(s.snippet || "") + "</span></li>";
    }).join("");
    return '<details class="sources"><summary>VIEW RETRIEVED SOURCES</summary>' +
      "<ol>" + items + "</ol></details>";
  }

  function renderAnswer(data) {
    var sources = data.sources || [];
    var chips = sources.slice(0, 4).map(function (s) {
      return "<li>" + esc(citeLabel(s)) + "</li>";
    }).join("");

    result.className = "result";
    result.innerHTML =
      '<p class="result__kicker">KNOWLEDGE BASE &middot; ' + sources.length +
        " PASSAGE" + (sources.length === 1 ? "" : "S") + " RETRIEVED</p>" +
      '<h3 class="result__title">ANSWER</h3>' +
      (chips ? '<ul class="vitals">' + chips + "</ul>" : "") +
      '<p class="rx">CONTEXT ONLY &middot; ' + esc(data.model || "local llm") +
        " &middot; " + esc(String(data.elapsed)) + "s</p>" +
      '<p class="say"></p>' +
      sourcesBlock(sources);

    typeInto(result.querySelector(".say"), data.answer);
  }

  function consult(ev) {
    if (ev) ev.preventDefault();
    var text = (input.value || "").trim();

    if (!text) {
      say("TYPE A QUESTION FIRST...", 2800);
      input.classList.remove("shake");
      void input.offsetWidth;              /* restart the animation */
      input.classList.add("shake");
      input.focus();
      return;
    }
    if (busy || !button) return;

    window.clearTimeout(introTimer);    /* never let the greeting override this */
    busy = true;
    button.disabled = true;
    button.dataset.label = button.textContent;
    button.textContent = "SEARCHING...";
    say("HMM... LET ME CHECK THE GUIDELINES.", 600000);
    renderLoading();

    var controller = typeof AbortController === "function" ? new AbortController() : null;
    var timer = controller
      ? window.setTimeout(function () { controller.abort(); }, TIMEOUT_MS)
      : null;

    function finish() {
      if (timer) window.clearTimeout(timer);
      busy = false;
      button.disabled = false;
      button.textContent = button.dataset.label || "GET ANSWER";
    }

    fetch(API, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question: text }),
      signal: controller ? controller.signal : undefined
    })
      .then(function (res) {
        return res.json()
          .catch(function () { return null; })
          .then(function (data) { return { res: res, data: data }; });
      })
      .then(function (out) {
        var data = out.data;
        if (!out.res.ok || !data || !data.ok) {
          renderError((data && data.error) || "HTTP " + out.res.status);
          say("UH OH... SOMETHING BROKE.", 5000);
          return;
        }
        renderAnswer(data);
        say(teaser(data.answer) || "HERE IT IS.", 6000);
      })
      .catch(function (err) {
        renderError(
          err && err.name === "AbortError"
            ? "The local model took longer than 7 minutes. Try a shorter question."
            : String((err && err.message) || err)
        );
        say("CAN'T REACH THE SERVER.", 5000);
      })
      .then(finish);
  }

  if (form) form.addEventListener("submit", consult);
})();
