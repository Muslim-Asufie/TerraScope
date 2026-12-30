/* TerraScope comparison lab: Chart.js curves, F1 chart, confusion tabs, lightbox modal. */
(function () {
  "use strict";

  var COLORS = {
    forest: "#1B3B2B",
    forestSoft: "rgba(27, 59, 43, 0.2)",
    accent: "#8A4B1E",
    accentSoft: "rgba(138, 75, 30, 0.2)",
    sandLine: "#B8A583",
    ink: "#1E2A22",
    grid: "rgba(184, 165, 131, 0.35)",
  };

  /* Confusion Matrix tabs */
  var cmTabs = Array.prototype.slice.call(document.querySelectorAll("[data-cm-tab]"));
  var cmMobile = document.getElementById("cm-mobilenet");
  var cmCnn = document.getElementById("cm-cnn");

  function switchCmTab(tab) {
    var target = tab.getAttribute("data-cm-tab");
    cmTabs.forEach(function (other) {
      other.setAttribute("aria-selected", String(other === tab));
    });
    if (cmMobile) cmMobile.classList.toggle("is-hidden", target !== "mobilenet");
    if (cmCnn) cmCnn.classList.toggle("is-hidden", target !== "cnn");
  }

  cmTabs.forEach(function (tab, idx) {
    tab.addEventListener("click", function () {
      switchCmTab(tab);
    });
    tab.addEventListener("keydown", function (event) {
      if (event.key === "ArrowRight") {
        event.preventDefault();
        var next = cmTabs[(idx + 1) % cmTabs.length];
        next.focus();
        switchCmTab(next);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        var prev = cmTabs[(idx - 1 + cmTabs.length) % cmTabs.length];
        prev.focus();
        switchCmTab(prev);
      }
    });
  });

  /* Lightbox modal for experiment PNG figures */
  var modal = document.getElementById("lightbox-modal");
  var modalImg = document.getElementById("lightbox-img");
  var modalTitle = document.getElementById("lightbox-title");
  var modalCaption = document.getElementById("lightbox-caption");
  var modalClose = document.getElementById("lightbox-close");
  var lastBtn = null;

  function closeLightbox() {
    if (!modal) return;
    modal.classList.remove("is-open");
    modal.hidden = true;
    if (lastBtn) {
      lastBtn.focus();
      lastBtn = null;
    }
  }

  document.querySelectorAll("[data-lightbox-src]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      if (!modal || !modalImg) return;
      lastBtn = btn;
      modalImg.src = btn.getAttribute("data-lightbox-src") || "";
      modalImg.alt = btn.getAttribute("data-lightbox-title") || "";
      if (modalTitle) modalTitle.textContent = btn.getAttribute("data-lightbox-title") || "";
      if (modalCaption) modalCaption.textContent = btn.getAttribute("data-lightbox-caption") || "";
      modal.hidden = false;
      modal.classList.add("is-open");
      if (modalClose) modalClose.focus();
    });
  });

  if (modal && modalClose) {
    modalClose.addEventListener("click", closeLightbox);
    modal.addEventListener("click", function (event) {
      if (event.target === modal) closeLightbox();
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && modal.classList.contains("is-open")) {
        closeLightbox();
      }
    });
  }

  /* Interactive Chart.js visualizations */
  var accCanvas = document.getElementById("acc-chart");
  var lossCanvas = document.getElementById("loss-chart");
  var f1Canvas = document.getElementById("f1-chart");
  var fallbackNote = document.getElementById("chart-fallback-note");
  var curvesContainer = document.getElementById("curves-container");
  var curveTabs = Array.prototype.slice.call(document.querySelectorAll("[data-curve-tab]"));

  function initCharts() {
    if (!accCanvas || !lossCanvas || !f1Canvas) return;
    if (typeof window.Chart === "undefined") {
      if (fallbackNote) fallbackNote.classList.remove("is-hidden");
      if (curvesContainer) curvesContainer.classList.add("is-hidden");
      return;
    }

    var accChart = null;
    var lossChart = null;

    fetch("/api/metrics")
      .then(function (res) {
        return res.json();
      })
      .then(function (metrics) {
        var fontFamily = '"Plus Jakarta Sans", -apple-system, sans-serif';
        window.Chart.defaults.font.family = fontFamily;
        window.Chart.defaults.color = COLORS.ink;

        function renderCurves(key) {
          var history = key === "cnn" ? metrics.cnn_history : metrics.mobilenet_history;
          var labels = history.map(function (row) {
            return "E" + row.epoch;
          });
          var trainAcc = history.map(function (row) {
            return row.train_accuracy;
          });
          var valAcc = history.map(function (row) {
            return row.val_accuracy;
          });
          var trainLoss = history.map(function (row) {
            return row.train_loss;
          });
          var valLoss = history.map(function (row) {
            return row.val_loss;
          });

          if (accChart) accChart.destroy();
          if (lossChart) lossChart.destroy();

          accChart = new window.Chart(accCanvas, {
            type: "line",
            data: {
              labels: labels,
              datasets: [
                {
                  label: "Training Accuracy (%)",
                  data: trainAcc,
                  borderColor: COLORS.forest,
                  backgroundColor: COLORS.forestSoft,
                  borderWidth: 2.2,
                  pointRadius: 2.5,
                  tension: 0.22,
                },
                {
                  label: "Validation Accuracy (%)",
                  data: valAcc,
                  borderColor: COLORS.accent,
                  backgroundColor: COLORS.accentSoft,
                  borderWidth: 2.2,
                  pointRadius: 2.5,
                  tension: 0.22,
                },
              ],
            },
            options: {
              responsive: true,
              maintainAspectRatio: false,
              plugins: { legend: { position: "bottom" } },
              scales: {
                y: {
                  min: 30,
                  max: 100,
                  grid: { color: COLORS.grid },
                  title: { display: true, text: "Accuracy (%)" },
                },
                x: { grid: { display: false } },
              },
            },
          });

          lossChart = new window.Chart(lossCanvas, {
            type: "line",
            data: {
              labels: labels,
              datasets: [
                {
                  label: "Training Loss",
                  data: trainLoss,
                  borderColor: COLORS.forest,
                  backgroundColor: COLORS.forestSoft,
                  borderWidth: 2.2,
                  pointRadius: 2.5,
                  tension: 0.22,
                },
                {
                  label: "Validation Loss",
                  data: valLoss,
                  borderColor: COLORS.accent,
                  backgroundColor: COLORS.accentSoft,
                  borderWidth: 2.2,
                  pointRadius: 2.5,
                  tension: 0.22,
                },
              ],
            },
            options: {
              responsive: true,
              maintainAspectRatio: false,
              plugins: { legend: { position: "bottom" } },
              scales: {
                y: {
                  beginAtZero: true,
                  grid: { color: COLORS.grid },
                  title: { display: true, text: "Cross-Entropy Loss" },
                },
                x: { grid: { display: false } },
              },
            },
          });
        }

        renderCurves("mobilenet");

        curveTabs.forEach(function (tab, idx) {
          tab.addEventListener("click", function () {
            curveTabs.forEach(function (other) {
              other.setAttribute("aria-selected", String(other === tab));
            });
            renderCurves(tab.getAttribute("data-curve-tab"));
          });
          tab.addEventListener("keydown", function (event) {
            if (event.key === "ArrowRight") {
              event.preventDefault();
              var next = curveTabs[(idx + 1) % curveTabs.length];
              next.focus();
              next.click();
            } else if (event.key === "ArrowLeft") {
              event.preventDefault();
              var prev = curveTabs[(idx - 1 + curveTabs.length) % curveTabs.length];
              prev.focus();
              prev.click();
            }
          });
        });

        /* Per-class F1 grouped bar chart */
        var labels = metrics.mobilenet_report.map(function (row) {
          return row.label;
        });
        var cnnMap = {};
        metrics.cnn_report.forEach(function (row) {
          cnnMap[row.label] = row.f1;
        });

        new window.Chart(f1Canvas, {
          type: "bar",
          data: {
            labels: labels,
            datasets: [
              {
                label: "MobileNetV2 F1 (%)",
                data: metrics.mobilenet_report.map(function (row) {
                  return row.f1;
                }),
                backgroundColor: COLORS.forest,
                borderRadius: 4,
              },
              {
                label: "Custom CNN F1 (%)",
                data: labels.map(function (name) {
                  return cnnMap[name] || 0;
                }),
                backgroundColor: COLORS.accent,
                borderRadius: 4,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { position: "bottom" } },
            scales: {
              y: {
                min: 40,
                max: 100,
                grid: { color: COLORS.grid },
                title: { display: true, text: "F1-Score (%)" },
              },
              x: { grid: { display: false } },
            },
          },
        });
      })
      .catch(function () {
        if (fallbackNote) fallbackNote.classList.remove("is-hidden");
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initCharts);
  } else {
    initCharts();
  }
})();
