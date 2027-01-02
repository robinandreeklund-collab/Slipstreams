/* Applies the theme before the first paint: dark unless the visitor has chosen light. Loaded in <head>, kept in its own file
   so the page needs no inline script. */
(function () {
  var t = "dark";
  try {
    if (localStorage.getItem("slipstream-theme") === "light") t = "light";
  } catch (e) {}
  document.documentElement.setAttribute("data-theme", t);
  document.documentElement.classList.add("js");
})();
