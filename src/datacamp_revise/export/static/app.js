(function () {
  const root = document.documentElement;
  const saved = localStorage.getItem("datacamp-revise-theme");
  if (saved === "dark" || saved === "light") {
    root.dataset.theme = saved;
  } else if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
    root.dataset.theme = "dark";
  }

  const toggle = document.querySelector(".theme-toggle");
  if (toggle) {
    toggle.addEventListener("click", function () {
      const theme = root.dataset.theme === "dark" ? "light" : "dark";
      root.dataset.theme = theme;
      localStorage.setItem("datacamp-revise-theme", theme);
    });
  }

  const search = document.querySelector("#course-search");
  const cards = Array.from(document.querySelectorAll("[data-course-title]"));
  if (search) {
    search.addEventListener("input", function () {
      const query = search.value.trim().toLowerCase();
      cards.forEach(function (card) {
        card.hidden = !card.dataset.courseTitle.includes(query);
      });
    });
  }
})();
