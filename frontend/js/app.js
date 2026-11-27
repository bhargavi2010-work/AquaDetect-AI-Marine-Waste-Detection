/**
 * AquaDetect AI - Exact UI Implementation
 * Vanilla JavaScript Architecture matching the 5-page dashboard design
 */

const TAXONOMY_CLASSES = [
  { id: 0, name: "plastic_bottle", category: "Plastic Waste" },
  { id: 1, name: "plastic_bag", category: "Plastic Waste" },
  { id: 2, name: "food_wrapper", category: "Plastic Waste" },
  { id: 3, name: "plastic_container", category: "Plastic Waste" },
  { id: 4, name: "fishing_related_plastic", category: "Plastic Waste" },
  { id: 5, name: "other_plastic_waste", category: "Plastic Waste" },
  { id: 6, name: "glass_bottle", category: "Glass Waste" },
  { id: 7, name: "metal_can", category: "Metal Waste" },
  { id: 8, name: "other_metal_waste", category: "Metal Waste" },
  { id: 9, name: "organic_waste", category: "Organic Waste" },
  { id: 10, name: "paper_cardboard", category: "Paper Waste" },
  { id: 11, name: "other_waste", category: "Other Waste" }
];

function getCategoryForClass(className) {
  const match = TAXONOMY_CLASSES.find(t => t.name === className);
  return match ? match.category : "Plastic Waste";
}

const API_BASE = window.location.origin.includes(":8000") 
  ? window.location.origin 
  : "http://127.0.0.1:8000";

// Session State initialized completely clean (0 until real detections run)
const appState = {
  totalWasteDetected: 0,
  confidenceSum: 0,
  detectionRunsCount: 0,
  avgConfidence: 0.0,
  totalImagesProcessed: 0,
  selectedFile: null,
  currentDetections: [],
  categoryCounts: {
    "Plastic": 0,
    "Metal": 0,
    "Organic": 0,
    "Glass": 0,
    "Other": 0
  },
  history: []
};

const STORAGE_KEY = "aqua_detect_state_v1";

let donutChartInstance = null;
let confusionChartInstance = null;
let lossChartInstance = null;

function saveStateToStorage() {
  try {
    const stateToSave = {
      totalWasteDetected: appState.totalWasteDetected,
      confidenceSum: appState.confidenceSum,
      detectionRunsCount: appState.detectionRunsCount,
      avgConfidence: appState.avgConfidence,
      totalImagesProcessed: appState.totalImagesProcessed,
      categoryCounts: appState.categoryCounts,
      history: appState.history.slice(0, 40)
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stateToSave));
  } catch (err) {
    console.warn("Could not save detection state to localStorage:", err);
  }
}

function loadStateFromStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (typeof parsed.totalWasteDetected === "number") appState.totalWasteDetected = parsed.totalWasteDetected;
    if (typeof parsed.confidenceSum === "number") appState.confidenceSum = parsed.confidenceSum;
    if (typeof parsed.detectionRunsCount === "number") appState.detectionRunsCount = parsed.detectionRunsCount;
    if (typeof parsed.avgConfidence === "number") appState.avgConfidence = parsed.avgConfidence;
    if (typeof parsed.totalImagesProcessed === "number") appState.totalImagesProcessed = parsed.totalImagesProcessed;
    if (parsed.categoryCounts && typeof parsed.categoryCounts === "object") {
      appState.categoryCounts = {
        "Plastic": parsed.categoryCounts["Plastic"] || 0,
        "Metal": parsed.categoryCounts["Metal"] || 0,
        "Organic": parsed.categoryCounts["Organic"] || 0,
        "Glass": parsed.categoryCounts["Glass"] || 0,
        "Other": parsed.categoryCounts["Other"] || 0
      };
    }
    if (Array.isArray(parsed.history)) {
      appState.history = parsed.history;
    }
  } catch (err) {
    console.warn("Could not load detection state from localStorage:", err);
  }
}

function createThumbnail(dataUrl, callback) {
  if (!dataUrl || !dataUrl.startsWith("data:image")) {
    callback(dataUrl);
    return;
  }
  const img = new Image();
  img.onload = () => {
    try {
      const maxDim = 140;
      let w = img.width;
      let h = img.height;
      if (w > h) {
        if (w > maxDim) {
          h = Math.round((h * maxDim) / w);
          w = maxDim;
        }
      } else {
        if (h > maxDim) {
          w = Math.round((w * maxDim) / h);
          h = maxDim;
        }
      }
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, w);
      canvas.height = Math.max(1, h);
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, w, h);
      callback(canvas.toDataURL("image/jpeg", 0.65));
    } catch (e) {
      callback(dataUrl);
    }
  };
  img.onerror = () => callback(dataUrl);
  img.src = dataUrl;
}

function formatTimestamp() {
  const now = new Date();
  return now.toLocaleDateString([], { month: "short", day: "numeric" }) + ", " + 
         now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

async function syncStateFromBackend() {
  try {
    const res = await fetch(`${API_BASE}/api/history`);
    if (!res.ok) throw new Error("Failed to load history from backend");
    const data = await res.json();

    if (typeof data.totalWasteDetected === "number") appState.totalWasteDetected = data.totalWasteDetected;
    if (typeof data.confidenceSum === "number") appState.confidenceSum = data.confidenceSum;
    if (typeof data.detectionRunsCount === "number") appState.detectionRunsCount = data.detectionRunsCount;
    if (typeof data.avgConfidence === "number") appState.avgConfidence = data.avgConfidence;
    if (typeof data.totalImagesProcessed === "number") appState.totalImagesProcessed = data.totalImagesProcessed;
    if (data.categoryCounts && typeof data.categoryCounts === "object") {
      appState.categoryCounts = {
        "Plastic": data.categoryCounts["Plastic"] || 0,
        "Metal": data.categoryCounts["Metal"] || 0,
        "Organic": data.categoryCounts["Organic"] || 0,
        "Glass": data.categoryCounts["Glass"] || 0,
        "Other": data.categoryCounts["Other"] || 0
      };
    }
    if (Array.isArray(data.history)) {
      appState.history = data.history;
    }

    saveStateToStorage();
    updateDashboardMetrics();
    renderRecentAnalysesDashboard();
    renderHistoryPage("all");
    updateDashboardDonut();
  } catch (err) {
    console.warn("[AquaDetect] Backend sync fallback to localStorage:", err);
  }
}

function setupClearHistoryButton() {
  window.resetDetectionData = async () => {
    appState.totalWasteDetected = 0;
    appState.confidenceSum = 0;
    appState.detectionRunsCount = 0;
    appState.avgConfidence = 0.0;
    appState.totalImagesProcessed = 0;
    appState.categoryCounts = {
      "Plastic": 0,
      "Metal": 0,
      "Organic": 0,
      "Glass": 0,
      "Other": 0
    };
    appState.history = [];
    
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch (e) {}

    try {
      await fetch(`${API_BASE}/api/history/clear`, { method: "POST" });
    } catch (e) {}

    updateDashboardMetrics();
    renderRecentAnalysesDashboard();
    renderHistoryPage("all");
    updateDashboardDonut();
  };

  const clearBtn = document.getElementById("btn-clear-history");
  clearBtn?.addEventListener("click", () => {
    if (!confirm("Are you sure you want to reset all detection statistics and history?")) return;
    window.resetDetectionData();
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  setupNavigation();
  setupUploadInteractions();
  setupConfidenceSlider();
  setupClearHistoryButton();
  setupActiveLearning();
  setupTrainingConsole();

  // Load from local cache immediately
  loadStateFromStorage();
  updateDashboardMetrics();
  renderRecentAnalysesDashboard();
  renderHistoryPage("all");
  initCharts();

  // Sync authoritative state from backend
  await syncStateFromBackend();
});

// NAVIGATION LOGIC
function setupNavigation() {
  const navButtons = document.querySelectorAll(".nav-tab-btn");
  const pages = document.querySelectorAll(".page-view");

  navButtons.forEach(btn => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      const targetId = btn.getAttribute("data-target");

      navButtons.forEach(b => b.classList.remove("active"));
      pages.forEach(p => p.classList.remove("active"));

      btn.classList.add("active");
      const targetPage = document.getElementById(targetId);
      if (targetPage) targetPage.classList.add("active");

      if (targetId === "page-dashboard") updateDashboardDonut();
    });
  });
}

// SLIDER
function setupConfidenceSlider() {
  const slider = document.getElementById("confidence-range");
  const badge = document.getElementById("confidence-badge");
  slider?.addEventListener("input", (e) => {
    badge.textContent = `${Math.round(e.target.value * 100)}%`;
  });
}

// UPLOAD HANDLING
function setupUploadInteractions() {
  const dropzone = document.getElementById("main-dropzone");
  const browseBtn = document.getElementById("btn-browse-file");
  const fileInput = document.getElementById("real-file-input");
  const runBtn = document.getElementById("btn-start-detection");

  browseBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropzone?.addEventListener("click", () => fileInput.click());

  dropzone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "#0284c7";
    dropzone.style.background = "#f0f9ff";
  });

  dropzone?.addEventListener("dragleave", () => {
    dropzone.style.borderColor = "#cbd5e1";
    dropzone.style.background = "#f8fafc";
  });

  dropzone?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "#cbd5e1";
    dropzone.style.background = "#f8fafc";
    if (e.dataTransfer.files.length) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  fileInput?.addEventListener("change", (e) => {
    if (e.target.files.length) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  runBtn?.addEventListener("click", executeDetection);
}

function handleSelectedFile(file) {
  if (!file.type.startsWith("image/")) {
    alert("Please upload an image file (JPG, PNG, WEBP, BMP). Video upload is not supported.");
    return;
  }

  appState.selectedFile = file;
  const dropLabel = document.getElementById("dropzone-label");
  const runBtn = document.getElementById("btn-start-detection");

  dropLabel.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  runBtn.disabled = false;

  // Preview original image
  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById("img-display-original").src = e.target.result;
  };
  reader.readAsDataURL(file);
}

// EXECUTE DETECTION ON FASTAPI BACKEND
async function executeDetection() {
  if (!appState.selectedFile) return;

  const spinner = document.getElementById("detection-spinner");
  const layout = document.getElementById("detection-layout");
  const downloadRow = document.getElementById("download-row");
  const runBtn = document.getElementById("btn-start-detection");
  const confVal = document.getElementById("confidence-range").value;

  spinner.style.display = "block";
  layout.style.display = "none";
  downloadRow.style.display = "none";
  runBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", appState.selectedFile);
  formData.append("confidence", confVal);

  try {
    const res = await fetch(`${API_BASE}/api/detect/image`, {
      method: "POST",
      body: formData
    });

    if (!res.ok) throw new Error("Detection request failed");
    const data = await res.json();
    renderImageResults(data);
  } catch (err) {
    alert("Detection error: " + err.message);
  } finally {
    spinner.style.display = "none";
    runBtn.disabled = false;
  }
}

function renderImageResults(data) {
  const layout = document.getElementById("detection-layout");
  const downloadRow = document.getElementById("download-row");
  const detectedImg = document.getElementById("img-display-detected");
  const downloadBtn = document.getElementById("btn-download-result");
  const tableRows = document.getElementById("detected-objects-rows");
  const totalCountElem = document.getElementById("detected-total-count");

  detectedImg.style.display = "block";

  // Show model reliability warnings returned by the API (e.g. under-trained model)
  let warnEl = document.getElementById("detection-warnings");
  if (!warnEl) {
    warnEl = document.createElement("div");
    warnEl.id = "detection-warnings";
    warnEl.style.cssText = "margin:0 0 12px;padding:10px 14px;border-radius:8px;" +
      "background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.5);color:#f59e0b;font-size:.85rem;";
    layout.parentNode.insertBefore(warnEl, layout);
  }
  warnEl.textContent = "";
  (data.warnings || []).forEach(w => {
    const line = document.createElement("div");
    line.textContent = "\u26A0 " + w;
    warnEl.appendChild(line);
  });
  warnEl.style.display = (data.warnings && data.warnings.length) ? "block" : "none";

  const base64Src = `data:image/jpeg;base64,${data.annotated_image_base64}`;
  detectedImg.src = base64Src;
  downloadBtn.href = base64Src;
  downloadBtn.download = `detected_${data.filename}`;

  const detections = data.detections || [];
  appState.currentDetections = JSON.parse(JSON.stringify(detections));
  totalCountElem.textContent = detections.length;

  const feedbackEl = document.getElementById("active-learning-feedback");
  if (feedbackEl) feedbackEl.style.display = "none";

  if (detections.length === 0) {
    tableRows.innerHTML = `<tr><td colspan="3" style="text-align:center; color: #94a3b8; padding: 14px;">No objects detected</td></tr>`;
  } else {
    tableRows.innerHTML = detections.map((d, idx) => {
      const activeCls = d.waste_type || d.class_name || "other_plastic_waste";
      const confPct = Math.round(d.confidence * 100);

      const optionsHtml = TAXONOMY_CLASSES.map(tc => {
        const isSel = tc.name === activeCls ? "selected" : "";
        const cleanName = tc.name.replace(/_/g, " ");
        return `<option value="${tc.name}" ${isSel}>${cleanName} (${tc.category.replace(" Waste", "")})</option>`;
      }).join("");

      return `
        <tr>
          <td style="vertical-align: middle;">
            <strong style="text-transform: capitalize; font-size: 0.83rem;">${activeCls.replace(/_/g, " ")}</strong>
          </td>
          <td style="vertical-align: middle;">
            <select class="row-class-select" data-index="${idx}" style="font-size: 0.75rem; padding: 3px 6px; border-radius: 4px; border: 1px solid #cbd5e1; background: #fff; width: 100%; max-width: 175px;">
              ${optionsHtml}
            </select>
          </td>
          <td style="vertical-align: middle; text-align: right; font-weight: 700; color: #0284c7; font-size: 0.8rem;">
            ${confPct}%
          </td>
        </tr>
      `;
    }).join("");

    // Attach change listener to update active learning data
    tableRows.querySelectorAll(".row-class-select").forEach(sel => {
      sel.addEventListener("change", (e) => {
        const i = parseInt(e.target.getAttribute("data-index"), 10);
        const newClass = e.target.value;
        if (appState.currentDetections[i]) {
          appState.currentDetections[i].waste_type = newClass;
          appState.currentDetections[i].class_name = newClass;
          appState.currentDetections[i].waste_category = getCategoryForClass(newClass);
        }
      });
    });
  }

  layout.style.display = "grid";
  downloadRow.style.display = "block";

  // Aggregate category counts from real detections
  detections.forEach(d => {
    const rawCat = (d.waste_category || "Plastic Waste").replace(" Waste", "");
    if (appState.categoryCounts.hasOwnProperty(rawCat)) {
      appState.categoryCounts[rawCat] += 1;
    } else {
      appState.categoryCounts["Other"] += 1;
    }
  });

  // Update metrics and sync with authoritative backend persistent store
  syncStateFromBackend();
}

function updateDashboardMetrics() {
  document.getElementById("dash-total-waste").textContent = appState.totalWasteDetected;
  document.getElementById("dash-total-images").textContent = appState.totalImagesProcessed;
  const catElem = document.getElementById("dash-total-categories");
  if (catElem) catElem.textContent = "5";
  document.getElementById("dash-avg-conf").textContent = `${appState.avgConfidence.toFixed(1)}%`;

  document.getElementById("dash-waste-sub").textContent = `↑ ${appState.totalWasteDetected} found`;
  document.getElementById("dash-conf-sub").textContent = `Fidelity score`;
  document.getElementById("dash-images-sub").textContent = `${appState.totalImagesProcessed} images analyzed`;

  updateDashboardDonut();
}

function renderRecentAnalysesDashboard() {
  const container = document.getElementById("dashboard-recent-list");
  if (!container) return;

  if (appState.history.length === 0) {
    container.innerHTML = `
      <div style="text-align: center; padding: 36px 16px; color: var(--text-muted);">
        <i class="bi bi-clock-history" style="font-size: 3rem; color: #cbd5e1; margin-bottom: 10px; display: block;"></i>
        <div style="font-weight: 600; color: var(--text-dark); margin-bottom: 4px;">No Recent Analyses</div>
        <div style="font-size: 0.82rem;">Analyses will appear here as you process media.</div>
      </div>
    `;
    return;
  }

  container.innerHTML = appState.history.slice(0, 5).map(item => `
    <div class="recent-item-tile" onclick="viewHistoryItem('${item.filename}')">
      <img src="${item.thumb}" class="recent-item-thumb" alt="thumbnail">
      <div class="recent-item-info">
        <div class="recent-item-filename">${item.filename}</div>
        <div class="recent-item-meta">${item.objectsCount} objects detected • ${item.avgConfidence}% avg. confidence</div>
      </div>
      <i class="bi bi-chevron-right text-muted"></i>
    </div>
  `).join("");
}

// HISTORY PAGE
function renderHistoryPage(filter) {
  const listContainer = document.getElementById("history-items-list");
  if (!listContainer) return;

  if (appState.history.length === 0) {
    listContainer.innerHTML = `
      <div style="text-align: center; padding: 48px 16px; color: var(--text-muted);">
        <i class="bi bi-folder2-open" style="font-size: 3.5rem; color: #cbd5e1; margin-bottom: 12px; display: block;"></i>
        <div style="font-weight: 700; font-size: 1.05rem; color: var(--text-dark); margin-bottom: 6px;">History is Empty</div>
        <div style="font-size: 0.85rem; max-width: 380px; margin: 0 auto;">No detection runs have been performed yet in this session. Upload an image to begin.</div>
      </div>
    `;
    return;
  }

  listContainer.innerHTML = appState.history.map(item => `
    <div class="history-item-row" style="cursor: pointer;" onclick="viewHistoryItem('${item.filename}')">
      <div class="history-left-block">
        <img src="${item.thumb}" class="history-thumb" alt="thumbnail">
        <div>
          <div style="font-weight: 700; font-size: 0.92rem; color: #1e293b;">${item.filename}</div>
          <div style="font-size: 0.8rem; color: #64748b; margin-top: 2px;">
            <span>Image</span> • <strong>${item.objectsCount} objects detected</strong>
          </div>
          <div style="font-size: 0.75rem; color: #94a3b8;">${item.date}</div>
        </div>
      </div>
    </div>
  `).join("");

  // Setup filter buttons
  document.querySelectorAll(".history-filter-btn").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".history-filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderHistoryPage(btn.getAttribute("data-filter"));
    };
  });
}

function viewHistoryItem(fname) {
  // Jump to upload tab
  document.querySelector(".nav-tab-btn[data-target='page-upload']")?.click();
}

// CHARTS SETUP (Matching screenshots)
function initCharts() {
  updateDashboardDonut();

  // 2. Confusion Matrix (Model Page)
  const confCanvas = document.getElementById("confusionMatrixChart")?.getContext("2d");
  if (confCanvas) {
    confusionChartInstance = new Chart(confCanvas, {
      type: "bar",
      data: {
        labels: ["plastic", "metal", "organic", "glass", "other", "bg"],
        datasets: [{
          label: "True Positive %",
          data: [92, 84, 88, 79, 81, 95],
          backgroundColor: ["#0c2b64", "#0284c7", "#00b4d8", "#38bdf8", "#7dd3fc", "#bae6fd"],
          borderRadius: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: { beginAtZero: true, max: 100, ticks: { callback: v => v + "%" } }
        }
      }
    });
  }

  // 3. Loss & mAP Curves (Model Page)
  const lossCanvas = document.getElementById("lossCurveChart")?.getContext("2d");
  if (lossCanvas) {
    lossChartInstance = new Chart(lossCanvas, {
      type: "line",
      data: {
        labels: [10, 20, 30, 40, 50],
        datasets: [
          {
            label: "mAP@50",
            data: [0.42, 0.65, 0.78, 0.83, 0.86],
            borderColor: "#0284c7",
            backgroundColor: "rgba(2, 132, 199, 0.1)",
            tension: 0.3,
            fill: true
          },
          {
            label: "Loss Curve",
            data: [1.8, 1.2, 0.85, 0.65, 0.52],
            borderColor: "#f59e0b",
            tension: 0.3
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "top", labels: { boxWidth: 12, font: { size: 10 } } }
        },
        scales: {
          y: { beginAtZero: true }
        }
      }
    });
  }
}

function updateDashboardDonut() {
  const emptyState = document.getElementById("donut-empty-state");
  const chartContainer = document.getElementById("donut-chart-container");
  const totalNumElem = document.getElementById("donut-total-count");
  const legendElem = document.getElementById("donut-legend-breakdown");

  const total = appState.totalWasteDetected;

  if (total === 0) {
    if (emptyState) emptyState.style.display = "block";
    if (chartContainer) chartContainer.style.display = "none";
    return;
  }

  if (emptyState) emptyState.style.display = "none";
  if (chartContainer) chartContainer.style.display = "block";
  if (totalNumElem) totalNumElem.textContent = total;

  const labels = Object.keys(appState.categoryCounts);
  const dataVals = Object.values(appState.categoryCounts);
  const colors = ["#0077b6", "#f59e0b", "#10b981", "#8b5cf6", "#64748b"];

  // Populate dynamic legend
  if (legendElem) {
    legendElem.innerHTML = labels.map((lbl, idx) => {
      const cnt = dataVals[idx];
      const pct = total > 0 ? Math.round((cnt / total) * 100) : 0;
      return `
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <span><i class="bi bi-circle-fill" style="color: ${colors[idx]}; font-size: 0.7rem; margin-right: 6px;"></i> ${lbl}</span>
          <strong>${cnt} (${pct}%)</strong>
        </div>
      `;
    }).join("");
  }

  const donutCanvas = document.getElementById("dashboardDonutChart")?.getContext("2d");
  if (!donutCanvas) return;

  if (donutChartInstance) {
    donutChartInstance.data.datasets[0].data = dataVals;
    donutChartInstance.update();
  } else {
    donutChartInstance = new Chart(donutCanvas, {
      type: "doughnut",
      data: {
        labels: labels,
        datasets: [{
          data: dataVals,
          backgroundColor: colors,
          borderWidth: 2,
          borderColor: "#ffffff"
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "75%",
        plugins: {
          legend: { display: false }
        }
      }
    });
  }
}

// =========================================================================
// ACTIVE LEARNING & IN-APP FINE-TUNING HANDLERS
// =========================================================================

function setupActiveLearning() {
  const saveBtn = document.getElementById("btn-save-sample");
  const finetuneBtn = document.getElementById("btn-quick-finetune");
  const feedbackEl = document.getElementById("active-learning-feedback");

  const submitAnnotation = async (autoFineTune) => {
    if (!appState.selectedFile) {
      alert("No image is currently selected.");
      return;
    }

    if (feedbackEl) {
      feedbackEl.style.display = "block";
      feedbackEl.style.background = "#eff6ff";
      feedbackEl.style.border = "1px solid #bfdbfe";
      feedbackEl.style.color = "#1d4ed8";
      feedbackEl.innerHTML = `<i class="bi bi-hourglass-split"></i> Saving sample to training set...`;
    }

    const formData = new FormData();
    formData.append("file", appState.selectedFile);
    formData.append("annotations", JSON.stringify(appState.currentDetections || []));
    formData.append("auto_fine_tune", autoFineTune ? "true" : "false");
    formData.append("fine_tune_epochs", "10");

    try {
      const res = await fetch(`${API_BASE}/api/train/sample`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) throw new Error("Failed to save annotated sample");
      const result = await res.json();

      if (feedbackEl) {
        feedbackEl.style.background = "#f0fdf4";
        feedbackEl.style.border = "1px solid #bbf7d0";
        feedbackEl.style.color = "#15803d";
        if (autoFineTune) {
          feedbackEl.innerHTML = `<i class="bi bi-check-circle-fill"></i> Sample saved! In-app fine-tuning started in the background. The model will learn this object automatically without restart.`;
          pollTrainingStatus();
        } else {
          feedbackEl.innerHTML = `<i class="bi bi-check-circle-fill"></i> Labeled sample saved to training set! Total samples now: ${result.total_dataset_samples}.`;
        }
      }
      loadDatasetStats();
    } catch (err) {
      if (feedbackEl) {
        feedbackEl.style.background = "#fef2f2";
        feedbackEl.style.border = "1px solid #fecaca";
        feedbackEl.style.color = "#b91c1c";
        feedbackEl.innerHTML = `<i class="bi bi-exclamation-triangle-fill"></i> Error: ${err.message}`;
      }
    }
  };

  saveBtn?.addEventListener("click", () => submitAnnotation(false));
  finetuneBtn?.addEventListener("click", () => submitAnnotation(true));
}

let trainingPollTimer = null;

function setupTrainingConsole() {
  const startBtn = document.getElementById("btn-start-training");
  const stopBtn = document.getElementById("btn-stop-training");
  const reloadBtn = document.getElementById("btn-hot-reload-model");
  const logsToggle = document.getElementById("btn-toggle-train-logs");
  const zipInput = document.getElementById("dataset-zip-file-input");

  startBtn?.addEventListener("click", async () => {
    const epochs = document.getElementById("train-epochs-input")?.value || 15;
    const batch = document.getElementById("train-batch-select")?.value || 4;
    const device = document.getElementById("train-device-select")?.value;
    const imgsz = document.getElementById("train-imgsz-select")?.value || 640;

    const formData = new FormData();
    formData.append("epochs", epochs);
    formData.append("batch_size", batch);
    formData.append("imgsz", imgsz);
    if (device && device !== "auto") formData.append("device", device);

    startBtn.disabled = true;
    startBtn.innerHTML = `<i class="bi bi-hourglass-split"></i> Launching...`;

    try {
      const res = await fetch(`${API_BASE}/api/train/start`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || "Could not start training");
      }
      pollTrainingStatus();
    } catch (err) {
      alert("Training launch error: " + err.message);
      startBtn.disabled = false;
      startBtn.innerHTML = `<i class="bi bi-play-fill"></i> Start In-App Fine-Tuning`;
    }
  });

  stopBtn?.addEventListener("click", async () => {
    if (!confirm("Are you sure you want to stop fine-tuning?")) return;
    try {
      await fetch(`${API_BASE}/api/train/stop`, { method: "POST" });
    } catch (e) {
      console.warn("Stop training error:", e);
    }
  });

  reloadBtn?.addEventListener("click", async () => {
    reloadBtn.disabled = true;
    reloadBtn.innerHTML = `<i class="bi bi-hourglass-split"></i> Reloading...`;
    try {
      const res = await fetch(`${API_BASE}/api/model/reload`, { method: "POST" });
      const data = await res.json();
      alert(`Model weights successfully reloaded! Active weights: ${data.model_path} (${data.device.toUpperCase()})`);
      loadModelMetrics();
    } catch (e) {
      alert("Hot-reload error: " + e.message);
    } finally {
      reloadBtn.disabled = false;
      reloadBtn.innerHTML = `<i class="bi bi-arrow-repeat"></i> Hot-Reload`;
    }
  });

  logsToggle?.addEventListener("click", () => {
    const term = document.getElementById("train-logs-terminal");
    if (!term) return;
    term.style.display = term.style.display === "none" ? "block" : "none";
  });

  zipInput?.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const statusEl = document.getElementById("dataset-upload-status");
    if (statusEl) {
      statusEl.style.display = "block";
      statusEl.style.background = "#eff6ff";
      statusEl.style.border = "1px solid #bfdbfe";
      statusEl.style.color = "#1d4ed8";
      statusEl.innerHTML = `<i class="bi bi-hourglass-split"></i> Uploading & extracting dataset zip...`;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("split", "train");

    try {
      const res = await fetch(`${API_BASE}/api/dataset/upload-zip`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) throw new Error("Dataset upload failed");
      const result = await res.json();

      if (statusEl) {
        statusEl.style.background = "#f0fdf4";
        statusEl.style.border = "1px solid #bbf7d0";
        statusEl.style.color = "#15803d";
        statusEl.innerHTML = `
          <strong><i class="bi bi-check-circle-fill"></i> Dataset successfully imported!</strong><br>
          Added <strong>${result.images_imported}</strong> images with <strong>${result.boxes_imported}</strong> annotations.
          Classes mapped to 12 marine categories.
        `;
      }
      loadDatasetStats();
    } catch (err) {
      if (statusEl) {
        statusEl.style.background = "#fef2f2";
        statusEl.style.border = "1px solid #fecaca";
        statusEl.style.color = "#b91c1c";
        statusEl.innerHTML = `<i class="bi bi-exclamation-triangle-fill"></i> Upload error: ${err.message}`;
      }
    } finally {
      zipInput.value = "";
    }
  });

  loadDatasetStats();
  loadModelMetrics();
  pollTrainingStatus();
}

async function pollTrainingStatus() {
  if (trainingPollTimer) clearTimeout(trainingPollTimer);

  try {
    const res = await fetch(`${API_BASE}/api/train/status`);
    if (!res.ok) return;
    const data = await res.json();

    const badge = document.getElementById("train-status-badge");
    const startBtn = document.getElementById("btn-start-training");
    const stopBtn = document.getElementById("btn-stop-training");
    const progContainer = document.getElementById("train-progress-container");
    const progBar = document.getElementById("train-progress-bar-fill");
    const progPhase = document.getElementById("train-progress-phase");
    const progPct = document.getElementById("train-progress-pct");
    const liveMetrics = document.getElementById("train-live-metrics");
    const terminal = document.getElementById("train-logs-terminal");
    const elapsedEl = document.getElementById("train-elapsed-time");

    if (elapsedEl && data.elapsed_time_sec > 0) {
      elapsedEl.textContent = `Elapsed: ${Math.round(data.elapsed_time_sec)}s`;
    }

    if (terminal && data.recent_logs && data.recent_logs.length) {
      terminal.textContent = data.recent_logs.join("\n");
      terminal.scrollTop = terminal.scrollHeight;
    }

    const isRunning = ["preparing", "training", "evaluating"].includes(data.status);

    if (badge) {
      badge.textContent = data.status.toUpperCase();
      if (data.status === "training" || data.status === "evaluating") {
        badge.style.background = "#dcfce7";
        badge.style.color = "#15803d";
      } else if (data.status === "preparing") {
        badge.style.background = "#fef3c7";
        badge.style.color = "#b45309";
      } else if (data.status === "completed") {
        badge.style.background = "#e0f2fe";
        badge.style.color = "#0369a1";
      } else if (data.status === "error") {
        badge.style.background = "#fee2e2";
        badge.style.color = "#b91c1c";
      } else {
        badge.style.background = "#e2e8f0";
        badge.style.color = "#475569";
      }
    }

    if (isRunning) {
      if (startBtn) {
        startBtn.disabled = true;
        startBtn.innerHTML = `<i class="bi bi-arrow-repeat spin"></i> Training (${data.current_epoch}/${data.total_epochs})`;
      }
      if (stopBtn) stopBtn.style.display = "inline-flex";
      if (progContainer) progContainer.style.display = "block";
      if (liveMetrics) liveMetrics.style.display = "grid";

      if (progBar) progBar.style.width = `${data.progress_pct}%`;
      if (progPct) progPct.textContent = `${Math.round(data.progress_pct)}%`;
      if (progPhase) progPhase.textContent = data.message || "Training...";

      const epochEl = document.getElementById("live-epoch");
      const lossEl = document.getElementById("live-loss");
      const mapEl = document.getElementById("live-map50");
      const precEl = document.getElementById("live-precision");

      if (epochEl) epochEl.textContent = `${data.current_epoch} / ${data.total_epochs}`;
      if (lossEl) lossEl.textContent = data.loss ? data.loss.toFixed(4) : "0.0000";
      if (mapEl) mapEl.textContent = data.map50 ? `${(data.map50 * 100).toFixed(1)}%` : "--";
      if (precEl) precEl.textContent = data.precision ? `${(data.precision * 100).toFixed(1)}%` : "--";

      trainingPollTimer = setTimeout(pollTrainingStatus, 1200);
    } else {
      if (startBtn) {
        startBtn.disabled = false;
        startBtn.innerHTML = `<i class="bi bi-play-fill"></i> Start In-App Fine-Tuning`;
      }
      if (stopBtn) stopBtn.style.display = "none";

      if (data.status === "completed") {
        if (progContainer) progContainer.style.display = "block";
        if (progBar) progBar.style.width = "100%";
        if (progPct) progPct.textContent = "100%";
        if (progPhase) progPhase.textContent = data.message;
        if (liveMetrics) liveMetrics.style.display = "grid";
        loadDatasetStats();
        loadModelMetrics();
      }
    }
  } catch (err) {
    console.warn("Training status polling notice:", err);
  }
}

async function loadDatasetStats() {
  const totalImgEl = document.getElementById("dataset-total-images");
  const totalBoxEl = document.getElementById("dataset-total-boxes");
  const gridEl = document.getElementById("dataset-classes-grid");

  try {
    const res = await fetch(`${API_BASE}/api/dataset/stats`);
    if (!res.ok) return;
    const data = await res.json();

    if (totalImgEl) totalImgEl.textContent = data.total_images || 0;
    if (totalBoxEl) totalBoxEl.textContent = data.total_boxes || 0;

    if (gridEl && data.instances_per_class) {
      gridEl.innerHTML = Object.entries(data.instances_per_class).map(([cname, count]) => {
        const cat = getCategoryForClass(cname).replace(" Waste", "");
        const hasSamples = count > 0;
        const bg = hasSamples ? "#eff6ff" : "#f8fafc";
        const border = hasSamples ? "#bfdbfe" : "#e2e8f0";
        const color = hasSamples ? "#1e40af" : "#94a3b8";

        return `
          <div style="background: ${bg}; border: 1px solid ${border}; border-radius: 6px; padding: 5px 10px; font-size: 0.75rem; display: flex; align-items: center; gap: 6px;">
            <strong style="color: ${color}; text-transform: capitalize;">${cname.replace(/_/g, " ")}</strong>
            <span style="background: #ffffff; border: 1px solid ${border}; padding: 1px 6px; border-radius: 12px; font-weight: 700; font-size: 0.7rem; color: #0284c7;">
              ${count}
            </span>
          </div>
        `;
      }).join("");
    }
  } catch (err) {
    console.warn("Could not load dataset stats:", err);
  }
}

async function loadModelMetrics() {
  try {
    const evalRes = await fetch(`${API_BASE}/api/evaluation`);
    const modelRes = await fetch(`${API_BASE}/api/model-info`);
    if (evalRes.ok) {
      const evalData = await evalRes.json();
      const pEl = document.querySelectorAll(".eval-val")[0];
      const rEl = document.querySelectorAll(".eval-val")[1];
      const m50El = document.querySelectorAll(".eval-val")[2];
      const m95El = document.querySelectorAll(".eval-val")[3];

      if (evalData.precision && pEl) pEl.textContent = evalData.precision.toFixed(2);
      if (evalData.recall && rEl) rEl.textContent = evalData.recall.toFixed(2);
      if (evalData.map50 && m50El) m50El.textContent = evalData.map50.toFixed(2);
      if (evalData.map50_95 && m95El) m95El.textContent = evalData.map50_95.toFixed(2);
    }
  } catch (e) {
    console.warn("Metrics load notice:", e);
  }
}

