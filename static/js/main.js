/* TerraScope shared UI interactions: nav drawer, reveal, hero plate, encyclopedia, dashboard status. */
(function () {
  "use strict";

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  window.TerraScope = { escapeHtml: escapeHtml };

  /* Sticky header elevation on scroll */
  var header = document.getElementById("site-header");
  if (header) {
    var onScroll = function () {
      header.classList.toggle("is-scrolled", window.scrollY > 8);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  /* Mobile navigation drawer */
  var navToggle = document.getElementById("nav-toggle");
  var siteNav = document.getElementById("site-nav");
  var navBackdrop = document.getElementById("nav-backdrop");

  function setMenuOpen(open) {
    if (!navToggle || !siteNav || !navBackdrop) return;
    siteNav.classList.toggle("is-open", open);
    navBackdrop.classList.toggle("is-open", open);
    navBackdrop.hidden = !open;
    navToggle.setAttribute("aria-expanded", String(open));
    navToggle.setAttribute("aria-label", open ? "Tutup menu navigasi" : "Buka menu navigasi");
    if (open) {
      var firstLink = siteNav.querySelector("a");
      if (firstLink) firstLink.focus();
    } else {
      navToggle.focus();
    }
  }

  if (navToggle && siteNav && navBackdrop) {
    navToggle.addEventListener("click", function () {
      var expanded = navToggle.getAttribute("aria-expanded") === "true";
      setMenuOpen(!expanded);
    });
    navBackdrop.addEventListener("click", function () {
      setMenuOpen(false);
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && navToggle.getAttribute("aria-expanded") === "true") {
        setMenuOpen(false);
      }
    });
  }

  /* Scroll-reveal (MOTION 2, respects prefers-reduced-motion) */
  var revealItems = document.querySelectorAll("[data-reveal]");
  var prefersReduced =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (revealItems.length) {
    if (prefersReduced || !("IntersectionObserver" in window)) {
      revealItems.forEach(function (el) {
        el.classList.add("is-visible");
      });
    } else {
      var observer = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting) {
              entry.target.classList.add("is-visible");
              observer.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.12 }
      );
      revealItems.forEach(function (el) {
        observer.observe(el);
      });
    }
  }

  /* Homepage interactive specimen switcher */
  var specimenBtns = document.querySelectorAll("[data-specimen-btn]");
  var heroImg = document.getElementById("hero-specimen-img");
  var heroTitle = document.getElementById("hero-specimen-title");
  var heroSub = document.getElementById("hero-specimen-sub");
  var heroF1 = document.getElementById("hero-specimen-f1");

  if (specimenBtns.length && heroImg && heroTitle && heroSub && heroF1) {
    specimenBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        specimenBtns.forEach(function (other) {
          other.classList.remove("is-active");
          other.setAttribute("aria-pressed", "false");
        });
        btn.classList.add("is-active");
        btn.setAttribute("aria-pressed", "true");
        heroImg.src = btn.getAttribute("data-image") || "";
        heroImg.alt = "Contoh foto " + (btn.getAttribute("data-title") || "tanah") + " dari dataset Soil Data V3";
        heroTitle.textContent = btn.getAttribute("data-title") || "";
        heroSub.textContent = btn.getAttribute("data-sub") || "";
        heroF1.textContent = btn.getAttribute("data-f1") || "";
      });
    });
  }

  /* Encyclopedia search, filter, and accessible detail modal */
  var searchInput = document.getElementById("filter-search");
  var fertilitySelect = document.getElementById("filter-fertility");
  var drainageSelect = document.getElementById("filter-drainage");
  var filterReset = document.getElementById("filter-reset");
  var soilCards = document.querySelectorAll("[data-soil-card]");
  var emptyNotice = document.getElementById("encyclopedia-empty");

  function applySoilFilters() {
    if (!soilCards.length) return;
    var q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    var fert = (fertilitySelect ? fertilitySelect.value : "").trim();
    var drain = (drainageSelect ? drainageSelect.value : "").trim();
    var visibleCount = 0;

    soilCards.forEach(function (card) {
      var matchQ = !q || (card.getAttribute("data-search") || "").indexOf(q) !== -1;
      var matchF = !fert || card.getAttribute("data-fertility") === fert;
      var matchD = !drain || card.getAttribute("data-drainage") === drain;
      var show = matchQ && matchF && matchD;
      card.classList.toggle("is-hidden", !show);
      if (show) visibleCount += 1;
    });

    if (emptyNotice) {
      emptyNotice.classList.toggle("is-hidden", visibleCount > 0);
    }
  }

  if (searchInput) searchInput.addEventListener("input", applySoilFilters);
  if (fertilitySelect) fertilitySelect.addEventListener("change", applySoilFilters);
  if (drainageSelect) drainageSelect.addEventListener("change", applySoilFilters);
  if (filterReset) {
    filterReset.addEventListener("click", function () {
      if (searchInput) searchInput.value = "";
      if (fertilitySelect) fertilitySelect.value = "";
      if (drainageSelect) drainageSelect.value = "";
      applySoilFilters();
    });
  }

  var soilModal = document.getElementById("soil-modal");
  var soilModalClose = document.getElementById("soil-modal-close");
  var soilModalTitle = document.getElementById("soil-modal-title");
  var soilModalClass = document.getElementById("soil-modal-class");
  var soilModalBody = document.getElementById("soil-modal-body");
  var lastModalTrigger = null;

  function closeSoilModal() {
    if (!soilModal) return;
    soilModal.classList.remove("is-open");
    soilModal.hidden = true;
    if (lastModalTrigger) {
      lastModalTrigger.focus();
      lastModalTrigger = null;
    }
  }

  document.querySelectorAll("[data-soil-detail]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      if (!soilModal || !soilModalBody) return;
      var data;
      try {
        data = JSON.parse(btn.getAttribute("data-soil-detail") || "{}");
      } catch (_err) {
        return;
      }
      lastModalTrigger = btn;
      if (soilModalTitle) soilModalTitle.textContent = data.display_name || "Detail Tanah";
      if (soilModalClass) {
        soilModalClass.textContent =
          "Label dataset: " +
          (data.class_name || "") +
          " | " +
          (data.sample_total || 0) +
          " citra (F1 MobileNetV2: " +
          Number(data.f1_mobilenet || 0).toFixed(2) +
          "%)";
      }

      var cropsHtml = (data.suitable_crops || [])
        .map(function (crop) {
          return '<span class="meta-tag meta-tag-forest">' + escapeHtml(crop) + "</span>";
        })
        .join("");
      var tipsHtml = (data.management_tips || [])
        .map(function (tip) {
          return "<li>" + escapeHtml(tip) + "</li>";
        })
        .join("");

      soilModalBody.innerHTML =
        '<div class="modal-soil-layout">' +
        '<img src="' +
        escapeHtml(data.image) +
        '" alt="Foto tekstur ' +
        escapeHtml(data.display_name) +
        '" width="320" height="240">' +
        "<div>" +
        "<p>" +
        escapeHtml(data.summary) +
        "</p>" +
        '<p style="font-size:0.9rem;color:var(--ink-muted);"><strong>Warna khas:</strong> ' +
        escapeHtml(data.color_profile) +
        "</p>" +
        '<p style="font-size:0.9rem;color:var(--ink-muted);"><strong>Tekstur:</strong> ' +
        escapeHtml(data.texture) +
        "</p>" +
        '<p style="font-size:0.9rem;color:var(--ink-muted);"><strong>Sebaran umum:</strong> ' +
        escapeHtml(data.distribution) +
        "</p>" +
        "</div>" +
        "</div>" +
        '<div class="agro-meta-grid">' +
        '<div class="agro-meta-item"><span>Rentang pH</span><strong>' +
        escapeHtml(data.ph_range) +
        "</strong></div>" +
        '<div class="agro-meta-item"><span>Kesuburan</span><strong>' +
        escapeHtml(data.fertility) +
        "</strong></div>" +
        '<div class="agro-meta-item"><span>Drainase</span><strong>' +
        escapeHtml(data.drainage) +
        "</strong></div>" +
        '<div class="agro-meta-item"><span>Retensi Air</span><strong>' +
        escapeHtml(data.water_retention) +
        "</strong></div>" +
        '<div class="agro-meta-item"><span>Bahan Organik</span><strong>' +
        escapeHtml(data.organic_matter) +
        "</strong></div>" +
        '<div class="agro-meta-item"><span>Data Uji / Latih</span><strong>' +
        escapeHtml(data.sample_test || 0) +
        " / " +
        escapeHtml(data.sample_train || 0) +
        "</strong></div>" +
        "</div>" +
        '<h3 style="font-size:1.05rem;margin-top:1rem;">Rekomendasi Tanaman</h3>' +
        '<div class="chip-list">' +
        cropsHtml +
        "</div>" +
        '<h3 style="font-size:1.05rem;margin-top:0.85rem;">Panduan Pengelolaan Lahan</h3>' +
        '<ul class="clean-list">' +
        tipsHtml +
        "</ul>" +
        '<div class="btn-row mt-3">' +
        '<a class="btn btn-accent btn-sm" href="/classification?sample=' +
        encodeURIComponent(data.slug || "") +
        '">Uji Spesimen Ini</a>' +
        "</div>";

      soilModal.hidden = false;
      soilModal.classList.add("is-open");
      if (soilModalClose) soilModalClose.focus();
    });
  });

  if (soilModal && soilModalClose) {
    soilModalClose.addEventListener("click", closeSoilModal);
    soilModal.addEventListener("click", function (event) {
      if (event.target === soilModal) closeSoilModal();
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && soilModal.classList.contains("is-open")) {
        closeSoilModal();
      }
    });
  }

  /* Dashboard Streamlit status check */
  var statusBar = document.getElementById("streamlit-status-bar");
  var checkStatusBtn = document.getElementById("check-status-btn");
  var expandBtn = document.getElementById("expand-embed-btn");
  var statusBadge = document.getElementById("status-badge");
  var statusText = document.getElementById("status-text");
  var embedWrap = document.getElementById("streamlit-embed-wrap");
  var iframe = document.getElementById("streamlit-iframe");
  var offlinePanel = document.getElementById("streamlit-offline-panel");

  if (expandBtn && embedWrap) {
    expandBtn.addEventListener("click", function () {
      var expanded = embedWrap.classList.toggle("is-expanded");
      expandBtn.textContent = expanded ? "Tinggi Normal" : "Perluas Tinggi";
    });
  }

  if (checkStatusBtn && statusBar) {
    checkStatusBtn.addEventListener("click", function () {
      checkStatusBtn.disabled = true;
      checkStatusBtn.textContent = "Memeriksa...";
      fetch("/api/dashboard-status")
        .then(function (res) {
          return res.json();
        })
        .then(function (payload) {
          var running = Boolean(payload && payload.running);
          var url = (payload && payload.url) || statusBar.getAttribute("data-streamlit-url");
          if (statusBadge) {
            statusBadge.textContent = running ? "ONLINE" : "OFFLINE";
            statusBadge.classList.toggle("status-online", running);
            statusBadge.classList.toggle("status-offline", !running);
          }
          if (statusText) {
            statusText.textContent = running
              ? "Server Streamlit aktif di " + url
              : "Server Streamlit belum terdeteksi di " + url;
          }
          if (embedWrap) embedWrap.classList.toggle("is-hidden", !running);
          if (offlinePanel) offlinePanel.classList.toggle("is-hidden", running);
          if (expandBtn) expandBtn.classList.toggle("is-hidden", !running);
          if (running && iframe && !iframe.getAttribute("src")) {
            iframe.setAttribute("src", url + "/?embedded=true");
          }
        })
        .catch(function () {
          if (statusText) statusText.textContent = "Gagal memeriksa status server Streamlit.";
        })
        .finally(function () {
          checkStatusBtn.disabled = false;
          checkStatusBtn.textContent = "Periksa Ulang";
        });
    });
  }
})();
