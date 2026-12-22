// Shared UI helpers: two-click confirmation without native confirm()/alert() dialogs.
(function () {
  "use strict";
  document.addEventListener("submit", function (e) {
    const form = e.target;
    if (!(form instanceof HTMLFormElement)) return;
    const msg = form.dataset.confirm;
    if (!msg) return;
    if (form.dataset.confirmed === "1") return;
    e.preventDefault();
    const btn = form.querySelector("button[type=submit], button:not([type])");
    if (!btn) return;
    const original = btn.textContent;
    form.dataset.confirmed = "1";
    btn.textContent = msg;
    btn.classList.add("armed");
    setTimeout(function () {
      delete form.dataset.confirmed;
      btn.textContent = original;
      btn.classList.remove("armed");
    }, 5000);
  });
})();
