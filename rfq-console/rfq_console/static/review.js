/* Review page: red is hidden. Click to let it through. Drag to hide more. */
(function () {
  "use strict";

  var drawn = [];
  var field = document.getElementById("drawn");
  var count = document.getElementById("dcount");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".pg"));

  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }

  function pageOf(card) {
    var el = card.querySelector("[data-page]");
    return el ? Number(el.getAttribute("data-page")) : 0;
  }

  function textOf(bx) {
    var m = bx.querySelector(".mark");
    return (m && m.getAttribute("data-t")) || "this area";
  }

  /* ---------------------------------------------------- the running total */
  function summarise() {
    var kept = document.querySelectorAll(".bx input:checked").length;
    var names = document.querySelectorAll(".bx.ident input:checked").length;
    var bits = [];
    if (kept) {
      bits.push(plural(kept, "box", "boxes") + " will stay visible"
                + (names ? " (" + names + " of them "
                   + (names === 1 ? "is a name" : "are names") + ")" : ""));
    }
    if (drawn.length) {
      bits.push(plural(drawn.length, "box", "boxes") + " you drew will be hidden");
    }
    if (count) {
      count.textContent = bits.length ? bits.join("  \u00b7  ") : "";
      count.hidden = bits.length === 0;
    }
  }

  /* ------------------------------------------ what changed, in plain words */
  function renderChanges(card) {
    var page = pageOf(card);
    var list = card.querySelector(".changes");
    var head = card.querySelector(".pcount");
    if (!list) { return; }
    list.textContent = "";

    var boxes = Array.prototype.slice.call(card.querySelectorAll(".bx"));
    var kept = boxes.filter(function (b) {
      var i = b.querySelector("input");
      return i && i.checked;
    });

    kept.forEach(function (bx) {
      var isName = bx.classList.contains("ident");
      var row = document.createElement("div");
      row.className = "chg" + (isName ? " name" : "");

      var w = document.createElement("span");
      w.className = "w";
      var t = document.createElement("span");
      t.className = "t";
      t.textContent = isName ? "Letting a name through \u2014 " : "Letting through \u2014 ";
      w.appendChild(t);
      w.appendChild(document.createTextNode(textOf(bx)));
      row.appendChild(w);

      var u = document.createElement("button");
      u.type = "button";
      u.className = "undo";
      u.textContent = "Undo";
      u.addEventListener("click", function (ev) {
        ev.preventDefault();
        var i = bx.querySelector("input");
        if (i) { i.checked = false; }
        refresh(card);
      });
      row.appendChild(u);
      list.appendChild(row);
    });

    drawn.forEach(function (r, idx) {
      if (r.page !== page) { return; }
      var row = document.createElement("div");
      row.className = "chg hide";
      var w = document.createElement("span");
      w.className = "w";
      var t = document.createElement("span");
      t.className = "t";
      t.textContent = "Hiding \u2014 ";
      w.appendChild(t);
      w.appendChild(document.createTextNode("an area you drew"));
      row.appendChild(w);

      var u = document.createElement("button");
      u.type = "button";
      u.className = "undo";
      u.textContent = "Undo";
      u.addEventListener("click", function (ev) {
        ev.preventDefault();
        drawn.splice(idx, 1);
        refresh(card);
      });
      row.appendChild(u);
      list.appendChild(row);
    });

    if (head) {
      var hidden = boxes.length - kept.length
                   + drawn.filter(function (r) { return r.page === page; }).length;
      var parts = [hidden + " will be hidden"];
      if (kept.length) { parts.push(kept.length + " let through"); }
      head.textContent = "\u00b7 " + parts.join("  \u00b7  ");
    }
  }

  /* ---------------------------------------------------- the drawn overlay */
  function renderDrawn(card) {
    var stage = card.querySelector(".stage");
    var layer = stage && stage.querySelector(".dlayer");
    var page = pageOf(card);
    if (!layer) { return; }
    layer.textContent = "";
    drawn.forEach(function (r, i) {
      if (r.page !== page) { return; }
      var el = document.createElement("div");
      el.className = "drawn";
      el.style.left = (r.x0 * 100) + "%";
      el.style.top = (r.y0 * 100) + "%";
      el.style.width = ((r.x1 - r.x0) * 100) + "%";
      el.style.height = ((r.y1 - r.y0) * 100) + "%";

      var x = document.createElement("button");
      x.type = "button";
      x.className = "dx";
      x.setAttribute("aria-label", "Remove this box");
      x.title = "Remove this box";
      x.textContent = "\u00d7 UNDO";
      ["pointerdown", "mousedown", "touchstart"].forEach(function (t) {
        x.addEventListener(t, function (ev) {
          ev.preventDefault();
          ev.stopPropagation();
        }, true);
      });
      x.addEventListener("click", function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        drawn.splice(i, 1);
        refresh(card);
      });
      el.appendChild(x);
      layer.appendChild(el);
    });
  }

  function refresh(card) {
    if (field) { field.value = drawn.length ? JSON.stringify(drawn) : ""; }
    if (card) { renderDrawn(card); renderChanges(card); }
    else { cards.forEach(function (c) { renderDrawn(c); renderChanges(c); }); }
    cards.forEach(function (c) {
      var clear = c.querySelector(".dclr");
      if (clear) {
        var pg = pageOf(c);
        clear.hidden = !drawn.some(function (r) { return r.page === pg; });
      }
    });
    summarise();
  }

  /* -------------------------------------------------------- per-page wiring */
  cards.forEach(function (card) {
    var stage = card.querySelector(".stage");
    var btn = card.querySelector(".dtog");
    var out = card.querySelector(".inspect");
    var page = pageOf(card);

    Array.prototype.forEach.call(card.querySelectorAll(".bx"), function (bx) {
      var input = bx.querySelector("input");
      if (input) { input.addEventListener("change", function () { refresh(card); }); }
      if (out) {
        var rest = out.getAttribute("data-idle") || out.textContent;
        out.setAttribute("data-idle", rest);
        var show = function () {
          var kept = input && input.checked;
          out.innerHTML = "";
          out.classList.remove("idle");
          var b = document.createElement("b");
          b.textContent = kept ? "Staying visible: " : "Will be hidden: ";
          out.appendChild(b);
          out.appendChild(document.createTextNode(textOf(bx)));
        };
        var reset = function () {
          out.textContent = out.getAttribute("data-idle") || "";
          out.classList.add("idle");
        };
        bx.addEventListener("mouseenter", show);
        bx.addEventListener("focusin", show);
        bx.addEventListener("mouseleave", reset);
        bx.addEventListener("focusout", reset);
      }
    });

    if (!stage || !btn) { return; }
    var on = false, start = null, live = null;
    var label = btn.querySelector(".dtog-t") || btn;
    var clear = card.querySelector(".dclr");

    function killLive() {
      start = null;
      if (live && live.parentNode) { live.parentNode.removeChild(live); }
      live = null;
    }

    if (clear) {
      clear.addEventListener("click", function (ev) {
        ev.preventDefault();
        drawn = drawn.filter(function (r) { return r.page !== page; });
        refresh(card);
      });
    }

    btn.addEventListener("click", function () {
      on = !on;
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      stage.classList.toggle("draw", on);
      card.classList.toggle("drawing", on);
      label.textContent = on ? "Finish drawing" : "Draw a box to hide";
      if (!on) { killLive(); }
    });

    document.addEventListener("keydown", function (ev) {
      if (ev.key !== "Escape") { return; }
      if (start) { killLive(); ev.preventDefault(); }
      else if (on) { btn.click(); }
    });

    function at(ev) {
      var b = stage.getBoundingClientRect();
      if (!b.width || !b.height) { return { x: 0, y: 0 }; }
      return {
        x: Math.min(1, Math.max(0, (ev.clientX - b.left) / b.width)),
        y: Math.min(1, Math.max(0, (ev.clientY - b.top) / b.height))
      };
    }

    stage.addEventListener("dragstart", function (ev) { ev.preventDefault(); });

    stage.addEventListener("pointerdown", function (ev) {
      if (!on || (ev.pointerType === "mouse" && ev.button !== 0)) { return; }
      if (ev.target && ev.target.closest && ev.target.closest(".dx")) { return; }
      ev.preventDefault();
      start = at(ev);
      live = document.createElement("div");
      live.className = "live";
      stage.appendChild(live);
      try { stage.setPointerCapture(ev.pointerId); } catch (e) { /* not fatal */ }
    });

    stage.addEventListener("pointermove", function (ev) {
      if (!start || !live) { return; }
      var p = at(ev);
      live.style.left = (Math.min(start.x, p.x) * 100) + "%";
      live.style.top = (Math.min(start.y, p.y) * 100) + "%";
      live.style.width = (Math.abs(p.x - start.x) * 100) + "%";
      live.style.height = (Math.abs(p.y - start.y) * 100) + "%";
    });

    stage.addEventListener("pointerup", function (ev) {
      if (!start) { return; }
      var p = at(ev), s = start;
      killLive();
      var r = {
        page: page,
        x0: Math.min(s.x, p.x), y0: Math.min(s.y, p.y),
        x1: Math.max(s.x, p.x), y1: Math.max(s.y, p.y)
      };
      if (r.x1 - r.x0 < 0.004 || r.y1 - r.y0 < 0.003) { return; }
      drawn.push(r);
      refresh(card);
    });

    stage.addEventListener("pointercancel", killLive);
  });

  refresh(null);
}());
