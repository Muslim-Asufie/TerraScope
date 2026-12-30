/* TerraScope classification studio: upload/dropzone, specimen picker, /api/predict, Grad-CAM tabs. */
(function () {
  "use strict";

  var form = document.getElementById("classification-form");
  if (!form) return;

  var escapeHtml = (window.TerraScope && window.TerraScope.escapeHtml) || function (v) { return String(v); };

  var fileInput = document.getElementById("image-input");
  var dropzone = document.getElementById("dropzone");
  var previewImg = document.getElementById("preview-image");
  var placeholder = document.getElementById("dropzone-placeholder");
  var sourceLabel = document.getElementById("selected-source-name");
  var openCameraBtn = document.getElementById("open-camera-btn");
  var cameraFallbackInput = document.getElementById("camera-fallback-input");
  var cameraPanel = document.getElementById("camera-panel");
  var cameraVideo = document.getElementById("camera-video");
  var cameraStatus = document.getElementById("camera-status");
  var capturePhotoBtn = document.getElementById("capture-photo-btn");
  var switchCameraBtn = document.getElementById("switch-camera-btn");
  var closeCameraBtn = document.getElementById("close-camera-btn");
  var sampleBtns = document.querySelectorAll("[data-sample-slug]");
  var gradcamToggle = document.getElementById("gradcam-toggle");
  var soilCheckToggle = document.getElementById("soil-check-toggle");
  var submitBtn = document.getElementById("submit-btn");
  var resetBtn = document.getElementById("reset-btn");

  var stateEmpty = document.getElementById("state-empty");
  var stateLoading = document.getElementById("state-loading");
  var stateError = document.getElementById("state-error");
  var stateResult = document.getElementById("state-result");
  var errorMsg = document.getElementById("error-message");
  var loadingText = document.getElementById("loading-text");

  var selectedFile = null;
  var selectedSlug = "";
  var previewObjectUrl = null;
  var activeStream = null;
  var currentFacingMode = "environment";

  function setCameraStatus(text, isError) {
    if (!cameraStatus) return;
    cameraStatus.textContent = text || "";
    cameraStatus.classList.toggle("is-error", Boolean(isError));
  }

  function stopCamera() {
    if (activeStream) {
      activeStream.getTracks().forEach(function (track) {
        track.stop();
      });
      activeStream = null;
    }
    if (cameraVideo) {
      cameraVideo.srcObject = null;
    }
    if (cameraPanel) {
      cameraPanel.classList.add("is-hidden");
    }
    if (openCameraBtn) {
      openCameraBtn.setAttribute("aria-expanded", "false");
      openCameraBtn.textContent = "Gunakan Kamera";
    }
    setCameraStatus("", false);
  }

  function startCamera(facingMode) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (cameraFallbackInput) {
        cameraFallbackInput.click();
        return;
      }
      showError("Browser ini tidak mendukung akses kamera langsung. Gunakan unggah berkas biasa.");
      return;
    }

    stopCamera();
    currentFacingMode = facingMode || "environment";
    if (cameraPanel) cameraPanel.classList.remove("is-hidden");
    if (openCameraBtn) {
      openCameraBtn.setAttribute("aria-expanded", "true");
      openCameraBtn.textContent = "Kamera Aktif";
    }
    if (capturePhotoBtn) capturePhotoBtn.disabled = true;
    setCameraStatus("Meminta akses kamera...", false);

    navigator.mediaDevices
      .getUserMedia({
        video: { facingMode: { ideal: currentFacingMode } },
        audio: false,
      })
      .catch(function () {
        return navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      })
      .then(function (stream) {
        activeStream = stream;
        if (cameraVideo) {
          cameraVideo.srcObject = stream;
          cameraVideo.play().catch(function () {});
        }
        if (capturePhotoBtn) capturePhotoBtn.disabled = false;
        setCameraStatus("Arahkan kamera dekat ke permukaan tanah, lalu klik Ambil Foto.", false);
      })
      .catch(function (err) {
        var msg =
          err && err.name === "NotAllowedError"
            ? "Izin kamera ditolak. Izinkan akses kamera di browser atau unggah foto dari galeri."
            : "Kamera tidak ditemukan atau sedang dipakai aplikasi lain. Anda tetap dapat mengunggah foto dari perangkat.";
        setCameraStatus(msg, true);
        if (capturePhotoBtn) capturePhotoBtn.disabled = true;
      });
  }

  function capturePhoto() {
    if (!cameraVideo || !activeStream || !cameraVideo.videoWidth || !cameraVideo.videoHeight) {
      setCameraStatus("Kamera belum siap. Tunggu beberapa saat lalu coba lagi.", true);
      return;
    }
    var canvas = document.createElement("canvas");
    canvas.width = cameraVideo.videoWidth;
    canvas.height = cameraVideo.videoHeight;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(function (blob) {
      if (!blob) {
        setCameraStatus("Gagal mengambil gambar dari kamera. Coba lagi.", true);
        return;
      }
      var file = new File([blob], "kamera-tanah.png", { type: "image/png" });
      stopCamera();
      handleFileSelected(file, "Foto kamera: kamera-tanah.png");
    }, "image/png");
  }

  function showPanelState(name) {
    stateEmpty.classList.toggle("is-hidden", name !== "empty");
    stateLoading.classList.toggle("is-hidden", name !== "loading");
    stateError.classList.toggle("is-hidden", name !== "error");
    stateResult.classList.toggle("is-hidden", name !== "result");
  }

  function showError(message) {
    errorMsg.textContent = message;
    showPanelState("error");
  }

  function clearSampleActive() {
    sampleBtns.forEach(function (btn) {
      btn.classList.remove("is-active");
    });
  }

  function setPreviewUrl(url, caption) {
    previewImg.src = url;
    previewImg.classList.remove("is-hidden");
    placeholder.classList.add("is-hidden");
    sourceLabel.textContent = caption;
  }

  function revokePreviewUrl() {
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
  }

  function handleFileSelected(file, customLabel) {
    if (!file) return;
    if (file.size > 10 * 1024 * 1024) {
      showError("Ukuran berkas melebihi 10 MB. Pilih foto yang lebih kecil.");
      return;
    }
    stopCamera();
    revokePreviewUrl();
    selectedFile = file;
    selectedSlug = "";
    clearSampleActive();
    previewObjectUrl = URL.createObjectURL(file);
    setPreviewUrl(previewObjectUrl, customLabel || "Berkas dipilih: " + file.name);
    showPanelState("empty");
  }

  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files[0]) {
      handleFileSelected(fileInput.files[0]);
    }
  });

  if (cameraFallbackInput) {
    cameraFallbackInput.addEventListener("change", function () {
      if (cameraFallbackInput.files && cameraFallbackInput.files[0]) {
        handleFileSelected(cameraFallbackInput.files[0], "Foto kamera: " + cameraFallbackInput.files[0].name);
      }
    });
  }

  if (openCameraBtn) {
    openCameraBtn.addEventListener("click", function () {
      if (activeStream || (cameraPanel && !cameraPanel.classList.contains("is-hidden"))) {
        stopCamera();
      } else {
        startCamera(currentFacingMode);
      }
    });
  }

  if (capturePhotoBtn) {
    capturePhotoBtn.addEventListener("click", capturePhoto);
  }

  if (switchCameraBtn) {
    switchCameraBtn.addEventListener("click", function () {
      var nextMode = currentFacingMode === "environment" ? "user" : "environment";
      startCamera(nextMode);
    });
  }

  if (closeCameraBtn) {
    closeCameraBtn.addEventListener("click", stopCamera);
  }

  window.addEventListener("pagehide", stopCamera);

  ["dragenter", "dragover"].forEach(function (evtName) {
    dropzone.addEventListener(evtName, function (event) {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach(function (evtName) {
    dropzone.addEventListener(evtName, function (event) {
      event.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", function (event) {
    var files = event.dataTransfer && event.dataTransfer.files;
    if (files && files[0]) {
      handleFileSelected(files[0]);
    }
  });

  function selectSpecimen(btn) {
    stopCamera();
    revokePreviewUrl();
    selectedFile = null;
    fileInput.value = "";
    selectedSlug = btn.getAttribute("data-sample-slug") || "";
    clearSampleActive();
    btn.classList.add("is-active");
    setPreviewUrl(
      btn.getAttribute("data-sample-image") || "",
      "Spesimen dataset: " + (btn.getAttribute("data-sample-label") || selectedSlug)
    );
  }

  sampleBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      selectSpecimen(btn);
    });
  });

  resetBtn.addEventListener("click", function () {
    stopCamera();
    revokePreviewUrl();
    selectedFile = null;
    selectedSlug = "";
    fileInput.value = "";
    if (cameraFallbackInput) cameraFallbackInput.value = "";
    clearSampleActive();
    previewImg.classList.add("is-hidden");
    previewImg.src = "";
    placeholder.classList.remove("is-hidden");
    sourceLabel.textContent = "";
    stateResult.innerHTML = "";
    showPanelState("empty");
  });

  function renderProbabilities(probabilities) {
    return (
      '<div class="prob-list">' +
      probabilities
        .map(function (item, idx) {
          var topClass = idx === 0 ? " is-top" : "";
          var pct = Number(item.percentage || 0);
          return (
            '<div class="prob-row' +
            topClass +
            '">' +
            '<span class="prob-label">' +
            escapeHtml(item.label) +
            "</span>" +
            '<div class="prob-track" aria-hidden="true">' +
            '<div class="prob-fill" style="width:' +
            Math.max(0, Math.min(100, pct)) +
            '%"></div>' +
            "</div>" +
            '<span class="prob-pct">' +
            pct.toFixed(2) +
            "%</span>" +
            "</div>"
          );
        })
        .join("") +
      "</div>"
    );
  }

  function renderAgroGuide(soilInfo) {
    if (!soilInfo) return "";
    var crops = (soilInfo.suitable_crops || [])
      .map(function (crop) {
        return '<span class="meta-tag meta-tag-forest">' + escapeHtml(crop) + "</span>";
      })
      .join("");
    var tips = (soilInfo.management_tips || [])
      .map(function (tip) {
        return "<li>" + escapeHtml(tip) + "</li>";
      })
      .join("");
    return (
      '<div class="agro-box">' +
      "<h3>Panduan Agronomi: " +
      escapeHtml(soilInfo.display_name) +
      "</h3>" +
      '<p style="font-size:0.93rem;color:var(--ink-muted-sand);">' +
      escapeHtml(soilInfo.summary) +
      "</p>" +
      '<div class="agro-meta-grid">' +
      '<div class="agro-meta-item"><span>Rentang pH</span><strong>' +
      escapeHtml(soilInfo.ph_range) +
      "</strong></div>" +
      '<div class="agro-meta-item"><span>Kesuburan</span><strong>' +
      escapeHtml(soilInfo.fertility) +
      "</strong></div>" +
      '<div class="agro-meta-item"><span>Drainase</span><strong>' +
      escapeHtml(soilInfo.drainage) +
      "</strong></div>" +
      "</div>" +
      '<p style="font-size:0.86rem;font-weight:700;color:var(--forest);margin-bottom:0.35rem;">Tanaman yang Direkomendasikan</p>' +
      '<div class="chip-list">' +
      crops +
      "</div>" +
      '<p style="font-size:0.86rem;font-weight:700;color:var(--forest);margin:0.75rem 0 0.25rem;">Langkah Pengelolaan</p>' +
      '<ul class="clean-list">' +
      tips +
      "</ul>" +
      "</div>"
    );
  }

  function renderGradcamSection(cam, titleSuffix, tabGroupId) {
    if (!cam) return "";
    return (
      '<div class="mt-3" data-cam-group="' +
      escapeHtml(tabGroupId) +
      '">' +
      '<h3 style="font-size:1.1rem;margin-bottom:0.55rem;">Visualisasi Grad-CAM' +
      (titleSuffix ? " (" + escapeHtml(titleSuffix) + ")" : "") +
      "</h3>" +
      '<div class="tabs-bar" role="tablist" aria-label="Pilih tampilan Grad-CAM">' +
      '<button type="button" class="tab-btn" role="tab" aria-selected="true" data-cam-view="all">Semua (3 Panel)</button>' +
      '<button type="button" class="tab-btn" role="tab" aria-selected="false" data-cam-view="original">Citra Asli</button>' +
      '<button type="button" class="tab-btn" role="tab" aria-selected="false" data-cam-view="heatmap">Heatmap</button>' +
      '<button type="button" class="tab-btn" role="tab" aria-selected="false" data-cam-view="overlay">Overlay</button>' +
      "</div>" +
      '<div class="gradcam-viewer">' +
      '<figure class="gradcam-frame" data-cam-panel="original">' +
      '<img src="' +
      cam.original_b64 +
      '" alt="Citra asli tanah 224x224" width="224" height="224">' +
      "<figcaption>Citra Asli (224x224)</figcaption></figure>" +
      '<figure class="gradcam-frame" data-cam-panel="heatmap">' +
      '<img src="' +
      cam.heatmap_b64 +
      '" alt="Peta panas Grad-CAM kelas ' +
      escapeHtml(cam.target_label) +
      '" width="224" height="224">' +
      "<figcaption>Heatmap Grad-CAM</figcaption></figure>" +
      '<figure class="gradcam-frame" data-cam-panel="overlay">' +
      '<img src="' +
      cam.overlay_b64 +
      '" alt="Overlay Grad-CAM pada citra tanah" width="224" height="224">' +
      "<figcaption>Overlay Fokus Model</figcaption></figure>" +
      "</div>" +
      "</div>"
    );
  }

  function bindGradcamTabs() {
    stateResult.querySelectorAll("[data-cam-group]").forEach(function (group) {
      var tabs = Array.prototype.slice.call(group.querySelectorAll("[data-cam-view]"));
      var panels = group.querySelectorAll("[data-cam-panel]");

      function activate(tab) {
        var view = tab.getAttribute("data-cam-view");
        tabs.forEach(function (other) {
          other.setAttribute("aria-selected", String(other === tab));
        });
        panels.forEach(function (panel) {
          var kind = panel.getAttribute("data-cam-panel");
          panel.classList.toggle("is-hidden", view !== "all" && kind !== view);
        });
      }

      tabs.forEach(function (tab, index) {
        tab.addEventListener("click", function () {
          activate(tab);
        });
        tab.addEventListener("keydown", function (event) {
          if (event.key === "ArrowRight") {
            event.preventDefault();
            var next = tabs[(index + 1) % tabs.length];
            next.focus();
            activate(next);
          } else if (event.key === "ArrowLeft") {
            event.preventDefault();
            var prev = tabs[(index - 1 + tabs.length) % tabs.length];
            prev.focus();
            activate(prev);
          }
        });
      });
    });
  }

  function renderRejected(payload) {
    var val = payload.validation || {};
    var reasons = (val.reasons || [])
      .map(function (r) {
        return "<li>" + escapeHtml(r) + "</li>";
      })
      .join("");
    var m = val.metrics || {};
    var t = val.thresholds || {};
    var diagRows = [
      ["Cosine Similarity (Keras / Batas)", m.cosine_similarity, ">= " + t.hard_min_cosine + " / >= " + t.soft_min_cosine],
      ["Energy Score (Batas)", m.energy_score, "<= " + t.soft_max_energy],
      ["Confidence Maksimum (Batas)", m.max_confidence !== undefined ? (Number(m.max_confidence) * 100).toFixed(1) + "%" : "-", ">= " + (Number(t.soft_min_confidence || 0) * 100).toFixed(1) + "%"],
      ["Entropi Normalisasi (Batas)", m.normalized_entropy, "<= " + t.soft_max_entropy],
      ["Rasio Warna Non-Tanah (Keras / Batas)", m.non_earth_ratio !== undefined ? (Number(m.non_earth_ratio) * 100).toFixed(1) + "%" : "-", "<= " + (Number(t.max_non_earth_ratio || 0) * 100).toFixed(1) + "% / <= " + (Number(t.soft_max_non_earth || 0) * 100).toFixed(1) + "%"],
      ["Tekstur Permukaan (std)", m.texture_std, ">= " + t.min_texture_std],
    ]
      .map(function (row) {
        return (
          "<tr><td>" +
          escapeHtml(row[0]) +
          '</td><td class="num">' +
          escapeHtml(row[1]) +
          '</td><td class="num">' +
          escapeHtml(row[2]) +
          "</td></tr>"
        );
      })
      .join("");

    stateResult.innerHTML =
      '<div class="agro-box" style="border-color:#8A4B1E;background:#FAF0EC;margin-top:0;">' +
      '<span class="meta-tag meta-tag-accent">Validasi Ditolak</span>' +
      '<h3 style="margin-top:0.5rem;color:#7A2E12;">Citra Ditolak: Bukan Foto Tanah</h3>' +
      "<p>" +
      escapeHtml(val.message || payload.error || "Citra tidak menyerupai foto permukaan tanah.") +
      "</p>" +
      '<p style="font-size:0.88rem;font-weight:700;color:#7A2E12;margin:0.75rem 0 0.25rem;">Alasan Penolakan</p>' +
      '<ul class="clean-list">' +
      reasons +
      "</ul>" +
      '<p style="font-size:0.88rem;color:var(--ink-muted);margin-top:0.85rem;">Tips: arahkan kamera langsung ke permukaan tanah jarak dekat tanpa dominasi langit, daun hijau pekat, atau objek buatan manusia.</p>' +
      '<details class="mt-2">' +
      '<summary style="font-weight:600;color:var(--forest);">Lihat Diagnostik Skor OOD</summary>' +
      '<div class="table-scroll mt-1"><table class="data-table" style="min-width:340px;"><thead><tr><th>Sinyal</th><th class="num">Nilai Citra</th><th class="num">Batas Valid</th></tr></thead><tbody>' +
      diagRows +
      "</tbody></table></div>" +
      "</details>" +
      "</div>";
    showPanelState("result");
  }

  function renderResult(payload) {
    if (payload.mode === "rejected" || payload.is_soil === false) {
      renderRejected(payload);
      return;
    }
    var rec = payload.recommendation;
    var soilInfo = rec.soil_info || null;
    var displayName = soilInfo ? soilInfo.display_name : rec.predicted_label;
    var html = "";

    if (payload.mode === "both") {
      var m = payload.results.mobilenetv2;
      var c = payload.results.custom_cnn;
      var agreeText = payload.models_agree
        ? "Kedua model sepakat pada kelas " + m.predicted_label + "."
        : "Kedua model berbeda prediksi. Rekomendasi utama mengikuti MobileNetV2.";
      html +=
        '<div class="result-summary-header">' +
        "<div>" +
        '<span class="meta-tag ' +
        (payload.models_agree ? "meta-tag-forest" : "meta-tag-accent") +
        '">' +
        escapeHtml(payload.models_agree ? "Prediksi Sepakat" : "Prediksi Berbeda") +
        "</span>" +
        '<p class="result-class">' +
        escapeHtml(displayName) +
        "</p>" +
        '<p style="font-size:0.9rem;color:var(--ink-muted);margin:0;">' +
        escapeHtml(agreeText) +
        " Selisih keyakinan: " +
        Number(payload.confidence_gap_percent || 0).toFixed(2) +
        " pp.</p>" +
        "</div>" +
        "</div>" +
        '<div class="compare-pair">' +
        '<div class="compare-card is-primary">' +
        "<h4>MobileNetV2 (Model Utama)</h4>" +
        '<p class="predicted">' +
        escapeHtml(m.predicted_label) +
        "</p>" +
        '<p class="meta">Keyakinan ' +
        Number(m.confidence_percent).toFixed(2) +
        "% | " +
        Number(m.inference_time_ms).toFixed(2) +
        " ms</p>" +
        "</div>" +
        '<div class="compare-card">' +
        "<h4>Custom CNN (Baseline)</h4>" +
        '<p class="predicted">' +
        escapeHtml(c.predicted_label) +
        "</p>" +
        '<p class="meta">Keyakinan ' +
        Number(c.confidence_percent).toFixed(2) +
        "% | " +
        Number(c.inference_time_ms).toFixed(2) +
        " ms</p>" +
        "</div>" +
        "</div>" +
        '<h3 style="font-size:1.1rem;margin-bottom:0.55rem;">Distribusi Probabilitas MobileNetV2</h3>' +
        renderProbabilities(m.probabilities) +
        renderGradcamSection(m.gradcam, "MobileNetV2", "cam-mobile") +
        renderGradcamSection(c.gradcam, "Custom CNN", "cam-cnn") +
        renderAgroGuide(soilInfo);
    } else {
      html +=
        '<div class="result-summary-header">' +
        "<div>" +
        '<span class="meta-tag meta-tag-forest">' +
        escapeHtml(rec.model_name) +
        " | " +
        Number(rec.inference_time_ms).toFixed(2) +
        " ms</span>" +
        '<p class="result-class">' +
        escapeHtml(displayName) +
        "</p>" +
        '<p style="font-size:0.88rem;color:var(--ink-muted);margin:0;">Label dataset: ' +
        escapeHtml(rec.predicted_label) +
        " | Sumber: " +
        escapeHtml(payload.source_name || "") +
        "</p>" +
        "</div>" +
        '<div class="result-confidence">' +
        "<strong>" +
        Number(rec.confidence_percent).toFixed(2) +
        "%</strong>" +
        "<span>Tingkat Keyakinan</span>" +
        "</div>" +
        "</div>" +
        '<h3 style="font-size:1.1rem;margin-bottom:0.55rem;">Probabilitas Seluruh Kelas (8 Jenis Tanah)</h3>' +
        renderProbabilities(rec.probabilities) +
        renderGradcamSection(rec.gradcam, rec.model_name, "cam-single") +
        renderAgroGuide(soilInfo);
    }

    stateResult.innerHTML = html;
    bindGradcamTabs();
    showPanelState("result");
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (!selectedFile && !selectedSlug) {
      showError("Unggah foto tanah atau pilih salah satu spesimen dataset sebelum menekan Analisis.");
      return;
    }

    var modelInput = form.querySelector('input[name="model"]:checked');
    var modelValue = modelInput ? modelInput.value : "mobilenetv2";
    var formData = new FormData();
    formData.append("model", modelValue);
    formData.append("include_gradcam", gradcamToggle.checked ? "true" : "false");
    formData.append("validate_soil", !soilCheckToggle || soilCheckToggle.checked ? "true" : "false");

    if (selectedFile) {
      formData.append("image", selectedFile);
    } else {
      formData.append("sample_slug", selectedSlug);
    }

    submitBtn.disabled = true;
    loadingText.textContent = gradcamToggle.checked
      ? "Menjalankan prediksi dan menghitung peta fokus Grad-CAM..."
      : "Menjalankan inferensi model pada citra 224 x 224 piksel...";
    showPanelState("loading");

    fetch("/api/predict", {
      method: "POST",
      body: formData,
    })
      .then(function (response) {
        return response.json().then(function (body) {
          return { ok: response.ok, body: body };
        });
      })
      .then(function (res) {
        if (!res.ok) {
          showError(res.body.error || "Permintaan prediksi ditolak oleh server.");
          return;
        }
        renderResult(res.body);
      })
      .catch(function () {
        showError("Tidak dapat terhubung ke server Flask. Pastikan aplikasi masih berjalan.");
      })
      .finally(function () {
        submitBtn.disabled = false;
      });
  });

  /* Support deep link ?sample=<slug> from Beranda / Ensiklopedia */
  var params = new URLSearchParams(window.location.search);
  var initialSample = params.get("sample");
  if (initialSample) {
    var targetBtn = form.querySelector('[data-sample-slug="' + initialSample + '"]');
    if (targetBtn) {
      selectSpecimen(targetBtn);
    }
  }
})();
