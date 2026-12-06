(() => {
  const CLASS_LABELS_VI = {
    "Bacterial leaf blight": "Bệnh Bạc Lá",
    "Brown spot": "Bệnh Đốm Nâu",
    "Leaf smut": "Bệnh Đốm Than",
  };

  const els = {
    statusBadge: document.getElementById("statusBadge"),
    statusText: document.getElementById("statusText"),
    kpiTestAcc: document.getElementById("kpiTestAcc"),
    kpiMacroF1: document.getElementById("kpiMacroF1"),
    kpiModelSize: document.getElementById("kpiModelSize"),
    dataNotice: document.getElementById("dataNotice"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    browseBtn: document.getElementById("browseBtn"),
    clearBtn: document.getElementById("clearBtn"),
    samplesSummary: document.getElementById("samplesSummary"),
    sampleGrid: document.getElementById("sampleGrid"),
    filterChips: document.querySelectorAll(".filter-chip"),
    resultPlaceholder: document.getElementById("resultPlaceholder"),
    loadingBox: document.getElementById("loadingBox"),
    errorBox: document.getElementById("errorBox"),
    resultContent: document.getElementById("resultContent"),
    predTitleVi: document.getElementById("predTitleVi"),
    predSubEn: document.getElementById("predSubEn"),
    predConfidence: document.getElementById("predConfidence"),
    predMeta: document.getElementById("predMeta"),
    groundTruthTag: document.getElementById("groundTruthTag"),
    probBars: document.getElementById("probBars"),
    origPreview: document.getElementById("origPreview"),
    gradcamPreview: document.getElementById("gradcamPreview"),
    symptomsText: document.getElementById("symptomsText"),
    recommendationText: document.getElementById("recommendationText"),
    pytorchAuditList: document.getElementById("pytorchAuditList"),
    perClassTbody: document.getElementById("perClassTbody"),
    confusionMatrixContainer: document.getElementById("confusionMatrixContainer"),
    comparePyTorchAcc: document.getElementById("comparePyTorchAcc"),
    chartModal: document.getElementById("chartModal"),
    modalImage: document.getElementById("modalImage"),
    modalCaption: document.getElementById("modalCaption"),
    modalCloseBtn: document.getElementById("modalCloseBtn"),
  };

  let allSamples = [];
  let activeFilter = "all";
  let selectedSampleId = null;

  function formatPercent(val) {
    if (typeof val !== "number" || Number.isNaN(val)) return "—";
    return `${(val * 100).toFixed(2)}%`;
  }

  function setStatus(ready, text) {
    els.statusBadge.classList.toggle("ready", ready);
    els.statusBadge.classList.toggle("error", !ready);
    els.statusText.textContent = text;
  }

  function showLoading() {
    els.resultPlaceholder.classList.add("hidden");
    els.errorBox.classList.add("hidden");
    els.resultContent.classList.add("hidden");
    els.loadingBox.classList.remove("hidden");
  }

  function showError(message) {
    els.loadingBox.classList.add("hidden");
    els.resultPlaceholder.classList.add("hidden");
    els.resultContent.classList.add("hidden");
    els.errorBox.textContent = message;
    els.errorBox.classList.remove("hidden");
  }

  function resetResult() {
    selectedSampleId = null;
    renderSamples();
    els.loadingBox.classList.add("hidden");
    els.errorBox.classList.add("hidden");
    els.resultContent.classList.add("hidden");
    els.groundTruthTag.classList.add("hidden");
    els.resultPlaceholder.classList.remove("hidden");
  }

  function renderPrediction(data, groundTruthSample = null) {
    els.loadingBox.classList.add("hidden");
    els.errorBox.classList.add("hidden");
    els.resultPlaceholder.classList.add("hidden");
    els.resultContent.classList.remove("hidden");

    const pred = data.prediction;
    els.predTitleVi.textContent = pred.class_name_vi;
    els.predSubEn.textContent = pred.pathogen
      ? `${pred.class_name} · ${pred.pathogen}`
      : pred.class_name;
    els.predConfidence.textContent = `Độ tin cậy: ${pred.confidence_percent.toFixed(2)}%`;

    const imgMeta = data.image_meta || {};
    const deviceLabel = data.device ? data.device.toUpperCase() : "CPU";
    els.predMeta.textContent = `${data.inference_ms.toFixed(1)} ms · ${deviceLabel} · ${imgMeta.original_width || 0}×${imgMeta.original_height || 0}`;

    if (groundTruthSample) {
      const matched = groundTruthSample.class_name === pred.class_name;
      els.groundTruthTag.textContent = matched
        ? `Ảnh tập Test (${groundTruthSample.filename}) · Nhãn thực tế: ${groundTruthSample.class_name_vi} — Khớp dự đoán`
        : `Ảnh tập Test (${groundTruthSample.filename}) · Nhãn thực tế: ${groundTruthSample.class_name_vi} — Mô hình dự đoán: ${pred.class_name_vi}`;
      els.groundTruthTag.classList.remove("hidden");
    } else {
      els.groundTruthTag.classList.add("hidden");
    }

    els.probBars.replaceChildren();
    const sorted = data.probabilities_sorted || data.probabilities || [];
    sorted.forEach((item, index) => {
      const row = document.createElement("div");
      row.className = "prob-row";

      const top = document.createElement("div");
      top.className = "prob-row-top";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = `${item.class_name_vi} (${item.class_name})`;
      const pctSpan = document.createElement("strong");
      pctSpan.textContent = `${item.percentage.toFixed(2)}%`;
      top.append(nameSpan, pctSpan);

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = index === 0 ? "prob-fill top" : "prob-fill";
      fill.style.width = `${Math.max(0, Math.min(100, item.percentage))}%`;
      track.appendChild(fill);

      row.append(top, track);
      els.probBars.appendChild(row);
    });

    els.origPreview.src = data.visuals.original_png_base64;
    els.gradcamPreview.src = data.visuals.gradcam_png_base64;
    els.symptomsText.textContent = pred.symptoms || "Chưa có mô tả triệu chứng.";
    els.recommendationText.textContent =
      pred.recommendation || "Chưa có khuyến nghị bổ sung.";
  }

  async function submitImageBlob(blob, filename, groundTruthSample = null) {
    showLoading();
    const formData = new FormData();
    formData.append("file", blob, filename || "upload.png");

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const payload = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const msg = payload.detail || `Lỗi máy chủ (HTTP ${resp.status}).`;
        showError(`Không thể chẩn đoán (HTTP ${resp.status}): ${msg}`);
        return;
      }
      renderPrediction(payload, groundTruthSample);
    } catch (err) {
      showError(`Lỗi kết nối tới API suy luận: ${err.message}`);
    }
  }

  async function predictSample(sample) {
    selectedSampleId = sample.id;
    renderSamples();
    showLoading();
    try {
      const imgResp = await fetch(sample.url);
      if (!imgResp.ok) {
        const errData = await imgResp.json().catch(() => ({}));
        showError(errData.detail || `Không tải được ảnh mẫu (HTTP ${imgResp.status}).`);
        return;
      }
      const blob = await imgResp.blob();
      await submitImageBlob(blob, sample.filename, sample);
    } catch (err) {
      showError(`Không thể nạp ảnh mẫu: ${err.message}`);
    }
  }

  function renderSamples() {
    els.sampleGrid.replaceChildren();
    const visible =
      activeFilter === "all"
        ? allSamples
        : allSamples.filter((item) => item.class_name === activeFilter);

    if (!visible.length) {
      const empty = document.createElement("p");
      empty.className = "muted-small";
      empty.textContent = allSamples.length
        ? "Không có ảnh mẫu thuộc nhóm đã lọc."
        : "Thư mục data/ chưa có ảnh trên máy — hãy tải hoặc dán ảnh bất kỳ ở khung phía trên.";
      els.sampleGrid.appendChild(empty);
      return;
    }

    visible.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        sample.id === selectedSampleId ? "sample-btn selected" : "sample-btn";

      const fileSpan = document.createElement("span");
      fileSpan.className = "sample-file";
      fileSpan.textContent = sample.filename;

      const clsSpan = document.createElement("span");
      clsSpan.className = "sample-cls";
      clsSpan.textContent = sample.class_name_vi || sample.class_name;

      btn.append(fileSpan, clsSpan);
      btn.addEventListener("click", () => predictSample(sample));
      els.sampleGrid.appendChild(btn);
    });
  }

  function renderAudit(info) {
    const metrics = info.metrics || {};
    const dedup = metrics.dataset?.deduplication || {};
    const splits = metrics.splits?.counts || {};
    const testMetrics = metrics.test_metrics || {};
    const hw = metrics.hardware || {};

    els.kpiTestAcc.textContent = formatPercent(testMetrics.accuracy);
    els.kpiMacroF1.textContent =
      typeof testMetrics.macro_f1 === "number"
        ? testMetrics.macro_f1.toFixed(4)
        : "—";
    els.kpiModelSize.textContent =
      typeof hw.model_size_mb === "number" ? `${hw.model_size_mb.toFixed(2)} MB` : "—";

    if (els.comparePyTorchAcc && typeof testMetrics.accuracy === "number") {
      els.comparePyTorchAcc.textContent = `${(testMetrics.accuracy * 100).toFixed(2)}% (Test n=${splits.test || 18})`;
    }

    const items = [
      `Deduplication SHA-256: ${dedup.total_raw_images ?? "—"} ảnh gốc → loại ${dedup.duplicates_removed ?? 0} ảnh trùng → ${dedup.total_unique_images ?? "—"} ảnh duy nhất.`,
      `Chia stratified 70% / 15% / 15%: Train ${splits.train ?? "—"} · Val ${splits.val ?? "—"} · Test ${splits.test ?? "—"} (augmentation chỉ áp dụng trên Train).`,
      `Kết quả Test độc lập: Accuracy ${formatPercent(testMetrics.accuracy)} · Macro F1 ${testMetrics.macro_f1 ?? "—"} · Test Loss ${testMetrics.test_loss ?? "—"}.`,
      `Kiểm soát ổn định: Seed ${metrics.training?.seed ?? 42}; Stage 2 mở khóa features[-3:] và giữ toàn bộ nn.BatchNorm2d ở eval().`,
    ];

    els.pytorchAuditList.replaceChildren();
    items.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      els.pytorchAuditList.appendChild(li);
    });

    els.perClassTbody.replaceChildren();
    const perClass = testMetrics.per_class || {};
    Object.entries(perClass).forEach(([clsEn, stats]) => {
      const tr = document.createElement("tr");
      const nameTd = document.createElement("td");
      nameTd.textContent = `${stats.label_vi || clsEn} (${clsEn})`;
      const pTd = document.createElement("td");
      pTd.textContent = Number(stats.precision).toFixed(4);
      const rTd = document.createElement("td");
      rTd.textContent = Number(stats.recall).toFixed(4);
      const f1Td = document.createElement("td");
      f1Td.textContent = Number(stats.f1_score).toFixed(4);
      const supTd = document.createElement("td");
      supTd.textContent = String(stats.support);
      tr.append(nameTd, pTd, rTd, f1Td, supTd);
      els.perClassTbody.appendChild(tr);
    });

    const cm = testMetrics.confusion_matrix || [];
    const order = testMetrics.class_order || Object.keys(perClass);
    els.confusionMatrixContainer.replaceChildren();
    if (cm.length && order.length) {
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const table = document.createElement("table");
      table.className = "data-table";

      const thead = document.createElement("thead");
      const hRow = document.createElement("tr");
      const corner = document.createElement("th");
      corner.textContent = "Thực tế \\ Dự đoán";
      hRow.appendChild(corner);
      order.forEach((cls) => {
        const th = document.createElement("th");
        th.textContent = CLASS_LABELS_VI[cls] || cls;
        hRow.appendChild(th);
      });
      thead.appendChild(hRow);

      const tbody = document.createElement("tbody");
      cm.forEach((rowVals, rIdx) => {
        const tr = document.createElement("tr");
        const rowHead = document.createElement("th");
        rowHead.textContent = CLASS_LABELS_VI[order[rIdx]] || order[rIdx];
        tr.appendChild(rowHead);

        rowVals.forEach((val, cIdx) => {
          const td = document.createElement("td");
          td.textContent = String(val);
          if (rIdx === cIdx) {
            td.className = "cm-diag";
          } else if (val > 0) {
            td.className = "cm-off";
          }
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });

      table.append(thead, tbody);
      wrap.appendChild(table);
      els.confusionMatrixContainer.appendChild(wrap);
    }
  }

  function wireInteractions() {
    els.browseBtn.addEventListener("click", () => els.fileInput.click());
    els.clearBtn.addEventListener("click", resetResult);

    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files?.[0];
      if (file) {
        selectedSampleId = null;
        renderSamples();
        submitImageBlob(file, file.name);
        els.fileInput.value = "";
      }
    });

    els.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
    els.dropzone.addEventListener("dragleave", () => {
      els.dropzone.classList.remove("dragover");
    });
    els.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        selectedSampleId = null;
        renderSamples();
        submitImageBlob(file, file.name);
      }
    });

    window.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            selectedSampleId = null;
            renderSamples();
            submitImageBlob(file, file.name || "clipboard.png");
            break;
          }
        }
      }
    });

    els.filterChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        els.filterChips.forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        activeFilter = chip.dataset.filter || "all";
        renderSamples();
      });
    });

    document.querySelectorAll(".chart-card").forEach((card) => {
      card.addEventListener("click", () => {
        const img = card.querySelector("img");
        if (!img || !els.chartModal.showModal) return;
        els.modalImage.src = img.src;
        els.modalImage.alt = img.alt;
        els.modalCaption.textContent = card.dataset.caption || img.alt;
        els.chartModal.showModal();
      });
    });

    els.modalCloseBtn.addEventListener("click", () => els.chartModal.close());
    els.chartModal.addEventListener("click", (e) => {
      if (e.target === els.chartModal) {
        els.chartModal.close();
      }
    });
  }

  async function bootstrap() {
    wireInteractions();
    try {
      const [healthResp, infoResp, samplesResp] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/info"),
        fetch("/api/samples"),
      ]);
      if (!healthResp.ok || !infoResp.ok) {
        throw new Error("Không tải được trạng thái mô hình.");
      }
      const health = await healthResp.json();
      const info = await infoResp.json();
      const samplesData = samplesResp.ok ? await samplesResp.json() : { samples: [] };

      setStatus(
        Boolean(health.model_loaded),
        `Sẵn sàng · ${(health.device || "cpu").toUpperCase()}`
      );
      renderAudit(info);

      allSamples = samplesData.samples || [];
      if (!info.data_available || allSamples.length === 0) {
        els.dataNotice.classList.remove("hidden");
        els.samplesSummary.textContent =
          "Chưa có ảnh mẫu trên đĩa (thư mục data/ chưa tồn tại).";
      } else {
        els.dataNotice.classList.add("hidden");
        els.samplesSummary.textContent = `Có ${allSamples.length} ảnh mẫu thuộc tập Test độc lập (nhấn để chẩn đoán ngay).`;
      }
      renderSamples();
    } catch (err) {
      setStatus(false, "Lỗi kết nối API");
      showError(`Không thể khởi tạo dữ liệu ứng dụng: ${err.message}`);
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
