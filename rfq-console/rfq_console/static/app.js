// rfq-console: small progressive enhancements (no inline scripts; CSP script-src 'self').
(function () {
  "use strict";
  var dateFmt = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  var timeFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  var hmFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" });

  // ---- the viewer's time zone, so "today" and day/week buckets match their clock (read by the server)
  (function setTz() {
    var off = String(new Date().getTimezoneOffset());
    var had = document.cookie.split("; ").some(function (c) { return c === "rfq_tzo=" + off; });
    document.cookie = "rfq_tzo=" + off + "; path=/; max-age=31536000; samesite=lax";
    if (!had && document.body && document.body.dataset.tzSensitive === "1") { window.location.reload(); }
  })();

  function localizeTimes(root) {
    (root || document).querySelectorAll("time[data-local]").forEach(function (el) {
      var raw = el.getAttribute("datetime");
      if (!raw) return;
      var d = new Date(raw);
      if (isNaN(d.getTime())) return;
      el.title = d.toString();
      var f = el.dataset.format;
      el.textContent = f === "time" ? timeFmt.format(d) : (f === "hm" ? hmFmt.format(d) : dateFmt.format(d));
    });
  }

  // ---- run side panel: click (or Enter on) anything with data-peek
  var drawer, body, lastFocus;
  function openPeek(url) {
    drawer = drawer || document.getElementById("drawer");
    body = body || document.getElementById("drawer-body");
    if (!drawer || !body || !window.htmx) { window.location.href = url.replace(/\/peek$/, ""); return; }
    lastFocus = document.activeElement;
    body.innerHTML = '<div class="drawer-loading">Loading…</div>';
    drawer.hidden = false;
    document.documentElement.classList.add("drawer-open");
    requestAnimationFrame(function () { drawer.classList.add("open"); });
    window.htmx.ajax("GET", url, { target: "#drawer-body", swap: "innerHTML" });
    var panel = drawer.querySelector(".drawer-panel");
    if (panel) panel.focus();
  }
  function closePeek() {
    if (!drawer || drawer.hidden) return;
    drawer.classList.remove("open");
    document.documentElement.classList.remove("drawer-open");
    setTimeout(function () { drawer.hidden = true; body.innerHTML = ""; }, 180); // emptying stops the live polling
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }
  document.addEventListener("click", function (ev) {
    var t = ev.target;
    if (t.closest("[data-drawer-close]")) { ev.preventDefault(); closePeek(); return; }
    var row = t.closest("[data-peek]");
    if (!row) return;
    if (t.closest("a, button, input, select, textarea, summary, form")) return; // real links keep working
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey) { window.open(row.dataset.peek.replace(/\/peek$/, ""), "_blank"); return; }
    ev.preventDefault();
    openPeek(row.dataset.peek);
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") { closePeek(); return; }
    var row = ev.target.closest && ev.target.closest("[data-peek]");
    if (row && ev.target === row && (ev.key === "Enter" || ev.key === " ")) { ev.preventDefault(); openPeek(row.dataset.peek); }
  });

  // ---- date picker submits on change
  document.addEventListener("change", function (ev) {
    var form = ev.target.form;
    if (form && form.hasAttribute("data-autosubmit") && ev.target.value) form.submit();
  });

  // Confirm before destructive actions: <form data-confirm="...">
  document.addEventListener("submit", function (ev) {
    var form = ev.target;
    if (form && form.dataset && form.dataset.confirm && !window.confirm(form.dataset.confirm)) {
      ev.preventDefault();
    }
  }, true);

  document.addEventListener("DOMContentLoaded", function () { localizeTimes(document); });
  // outerHTML swaps replace the target, so re-scan the document after htmx settles.
  document.addEventListener("htmx:afterSettle", function () { localizeTimes(document); });
})();
