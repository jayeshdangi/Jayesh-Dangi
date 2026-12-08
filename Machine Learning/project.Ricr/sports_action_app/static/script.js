const devicePill = document.getElementById("devicePill");
const dataPill = document.getElementById("dataPill");
const modelPill = document.getElementById("modelPill");
const banner = document.getElementById("banner");

const imageInput = document.getElementById("imageInput");
const dropzone = document.getElementById("dropzone");
const previewImg = document.getElementById("previewImg");
const dropzonePrompt = document.getElementById("dropzonePrompt");
const predictBtn = document.getElementById("predictBtn");
const clearImgBtn = document.getElementById("clearImgBtn");
const predictPlaceholder = document.getElementById("predictPlaceholder");
const predictOutput = document.getElementById("predictOutput");
const predLabel = document.getElementById("predLabel");
const predConf = document.getElementById("predConf");
const probList = document.getElementById("probList");

const downloadBtn = document.getElementById("downloadBtn");
const trainForm = document.getElementById("trainForm");
const trainBtn = document.getElementById("trainBtn");
const modelTypeSelect = document.getElementById("modelType");
const lrInput = document.getElementById("lrInput");
const epochsInput = document.getElementById("epochsInput");
const metricsSection = document.getElementById("metricsSection");

let selectedFile = null;
let previewObjectUrl = null;
let modelTrained = false;

function showBanner(message, type = "info") {
    banner.textContent = message;
    banner.className = `banner ${type}`;
    banner.hidden = false;
}

function hideBanner() {
    banner.hidden = true;
}

function updatePredictButtonState() {
    predictBtn.disabled = !(selectedFile && modelTrained);
}

function clearSelectedImage() {
    selectedFile = null;
    if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
        previewObjectUrl = null;
    }
    imageInput.value = "";
    previewImg.hidden = true;
    previewImg.removeAttribute("src");
    dropzonePrompt.hidden = false;
    clearImgBtn.hidden = true;
    predictOutput.hidden = true;
    predictPlaceholder.hidden = false;
    updatePredictButtonState();
}

function setSelectedFile(file) {
    if (!file || !file.type.startsWith("image/")) {
        showBanner("Please choose a valid image file (JPG, PNG, WEBP).", "error");
        return;
    }
    hideBanner();
    if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
    }
    selectedFile = file;
    previewObjectUrl = URL.createObjectURL(file);
    previewImg.src = previewObjectUrl;
    previewImg.hidden = false;
    dropzonePrompt.hidden = true;
    clearImgBtn.hidden = false;
    updatePredictButtonState();
}

async function fetchStatus() {
    try {
        const res = await fetch("/api/status");
        const status = await res.json();
        if (!res.ok) throw new Error(status.error || "Failed to load status");

        devicePill.textContent = `Device: ${status.device.toUpperCase()}`;
        devicePill.className = "pill ok";

        if (status.data_ready) {
            const totalTrain = Object.values(status.dataset_counts.TrainSet).reduce((a, b) => a + b, 0);
            const totalTest = Object.values(status.dataset_counts.TestSet).reduce((a, b) => a + b, 0);
            dataPill.textContent = `Dataset: Ready (${totalTrain} train / ${totalTest} test)`;
            dataPill.className = "pill ok";
        } else {
            dataPill.textContent = "Dataset: Not downloaded";
            dataPill.className = "pill warn";
        }

        modelTrained = Boolean(status.model_trained);
        modelPill.textContent = modelTrained ? "Model: Trained & Ready" : "Model: Not trained";
        modelPill.className = modelTrained ? "pill ok" : "pill warn";

        const resnetOption = modelTypeSelect.querySelector('option[value="resnet18"]');
        if (resnetOption && !status.has_torchvision) {
            resnetOption.disabled = true;
            resnetOption.textContent = "ResNet-18 (requires torchvision)";
        }

        updatePredictButtonState();

        if (status.metrics_available) {
            await loadSavedMetrics();
        }
    } catch (err) {
        showBanner(`Status check failed: ${err.message}`, "error");
    }
}

async function loadSavedMetrics() {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    const data = await res.json();
    renderEvaluation(data);
}

function renderLineChart(containerId, seriesA, seriesB, labelA, labelB) {
    const container = document.getElementById(containerId);
    const n = seriesA.length;
    if (!n) {
        container.innerHTML = "<p class='muted'>No curve data available.</p>";
        return;
    }

    const w = 520;
    const h = 230;
    const padL = 44;
    const padR = 16;
    const padT = 24;
    const padB = 30;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const allVals = [...seriesA, ...seriesB];
    let minV = Math.min(...allVals);
    let maxV = Math.max(...allVals);
    if (maxV - minV < 1e-6) {
        minV = Math.max(0, minV - 0.1);
        maxV = maxV + 0.1;
    }

    const toX = (idx) => (n === 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW);
    const toY = (val) => padT + plotH - ((val - minV) / (maxV - minV)) * plotH;

    const polyPoints = (arr) =>
        arr.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

    const ticks = [0, 0.5, 1].map((t) => {
        const v = minV + (maxV - minV) * t;
        const y = toY(v);
        return `
            <line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="#334155" stroke-dasharray="3 3" />
            <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" fill="#94a3b8" font-size="11" text-anchor="end">${v.toFixed(2)}</text>
        `;
    }).join("");

    container.innerHTML = `
        <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${labelA} vs ${labelB} chart">
            ${ticks}
            <polyline fill="none" stroke="#3b82f6" stroke-width="2.5" points="${polyPoints(seriesA)}" />
            <polyline fill="none" stroke="#10b981" stroke-width="2.5" points="${polyPoints(seriesB)}" />
            <circle cx="${padL}" cy="12" r="4" fill="#3b82f6" />
            <text x="${padL + 10}" y="16" fill="#cbd5e1" font-size="11">${labelA}</text>
            <circle cx="${padL + 85}" cy="12" r="4" fill="#10b981" />
            <text x="${padL + 95}" y="16" fill="#cbd5e1" font-size="11">${labelB}</text>
            <text x="${padL}" y="${h - 8}" fill="#94a3b8" font-size="11">Epoch 1</text>
            <text x="${w - padR}" y="${h - 8}" fill="#94a3b8" font-size="11" text-anchor="end">Epoch ${n}</text>
        </svg>
    `;
}

function renderConfusionMatrix(classes, matrix) {
    const maxVal = Math.max(1, ...matrix.flat());
    const header = classes.map((c) => `<th>Pred: ${c}</th>`).join("");
    const rows = matrix
        .map((row, rIdx) => {
            const cells = row
                .map((val) => {
                    const alpha = (0.12 + 0.72 * (val / maxVal)).toFixed(2);
                    return `<td class="cm-cell" style="background: rgba(16, 185, 129, ${alpha});">${val}</td>`;
                })
                .join("");
            return `<tr><th>True: ${classes[rIdx]}</th>${cells}</tr>`;
        })
        .join("");

    document.getElementById("confusionMatrixWrap").innerHTML = `
        <table>
            <thead><tr><th></th>${header}</tr></thead>
            <tbody>${rows}</tbody>
        </table>
    `;
}

function renderPerClassMetrics(perClass) {
    const rows = perClass
        .map(
            (m) => `
            <tr>
                <td><strong>${m.class_name}</strong></td>
                <td>${(m.precision * 100).toFixed(1)}%</td>
                <td>${(m.recall * 100).toFixed(1)}%</td>
                <td>${(m.f1 * 100).toFixed(1)}%</td>
                <td>${m.support}</td>
            </tr>
        `
        )
        .join("");

    document.getElementById("perClassWrap").innerHTML = `
        <table>
            <thead>
                <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
            </thead>
            <tbody>${rows}</tbody>
        </table>
    `;
}

function renderSeedRuns(seedRuns) {
    const rows = seedRuns
        .map(
            (r) => `
            <tr>
                <td>Seed ${r.seed}</td>
                <td>${(r.val_acc * 100).toFixed(2)}%</td>
                <td>${(r.test_acc * 100).toFixed(2)}%</td>
                <td>${r.elapsed_sec}s</td>
            </tr>
        `
        )
        .join("");

    document.getElementById("seedRunsWrap").innerHTML = `
        <table>
            <thead>
                <tr><th>Run</th><th>Best Val Accuracy</th><th>Unseen Test Accuracy</th><th>Duration</th></tr>
            </thead>
            <tbody>${rows}</tbody>
        </table>
    `;
}

function renderSampleGallery(samples) {
    const gallery = document.getElementById("sampleGallery");
    gallery.innerHTML = samples
        .map((s) => {
            const statusClass = s.correct ? "correct" : "wrong";
            const textClass = s.correct ? "ok" : "bad";
            const imgUrl = `/api/sample-image?path=${encodeURIComponent(s.image_path)}`;
            return `
                <article class="sample-card ${statusClass}">
                    <img src="${imgUrl}" alt="Test image true ${s.true}, predicted ${s.predicted}" loading="lazy">
                    <div class="sample-meta">
                        <div class="sample-pred ${textClass}">Pred: ${s.predicted} (${s.confidence}%)</div>
                        <div class="muted">True: ${s.true}</div>
                    </div>
                </article>
            `;
        })
        .join("");
}

function renderEvaluation(data) {
    metricsSection.hidden = false;
    document.getElementById("kpiValAcc").textContent = `${(data.best_val_acc * 100).toFixed(1)}%`;
    document.getElementById("kpiBestSeed").textContent = `Selected seed ${data.best_seed}`;
    document.getElementById("kpiBestTest").textContent = `${(data.best_test_acc * 100).toFixed(1)}%`;
    document.getElementById("kpiDatasetSplit").textContent =
        `${data.balanced_train_val_total} train+val / ${data.balanced_test_total} test`;
    document.getElementById("kpiMeanTest").textContent =
        `${(data.mean_test_acc * 100).toFixed(1)}% ± ${(data.std_test_acc * 100).toFixed(1)}%`;
    document.getElementById("kpiChance").textContent = `Chance baseline: ${(data.chance_acc * 100).toFixed(1)}%`;
    document.getElementById("kpiElapsed").textContent = `${data.total_elapsed_sec}s`;
    document.getElementById("kpiModelMeta").textContent =
        `${data.model_type.toUpperCase()} • ${data.epochs} epochs • ${data.device.toUpperCase()}`;

    renderLineChart("lossChart", data.history.train_loss, data.history.val_loss, "Train", "Validation");
    renderLineChart("accChart", data.history.train_acc, data.history.val_acc, "Train", "Validation");
    renderConfusionMatrix(data.classes, data.confusion_matrix);
    renderPerClassMetrics(data.per_class_metrics);
    renderSeedRuns(data.seed_runs);
    renderSampleGallery(data.sample_predictions);
}

modelTypeSelect.addEventListener("change", () => {
    if (modelTypeSelect.value === "resnet18") {
        epochsInput.value = "15";
        lrInput.value = "0.001";
    } else {
        epochsInput.value = "25";
        lrInput.value = "0.003";
    }
});

imageInput.addEventListener("change", (e) => {
    if (e.target.files.length) {
        setSelectedFile(e.target.files[0]);
    }
});

clearImgBtn.addEventListener("click", clearSelectedImage);

dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        imageInput.click();
    }
});

dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
        setSelectedFile(e.dataTransfer.files[0]);
    }
});

downloadBtn.addEventListener("click", async () => {
    downloadBtn.disabled = true;
    downloadBtn.textContent = "Downloading...";
    showBanner("Cloning sports action dataset from GitHub...", "info");
    try {
        const res = await fetch("/api/download-data", { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Download failed");
        showBanner("Dataset downloaded and ready.", "success");
        await fetchStatus();
    } catch (err) {
        showBanner(`Dataset download failed: ${err.message}`, "error");
    } finally {
        downloadBtn.disabled = false;
        downloadBtn.textContent = "Download Dataset";
    }
});

trainForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    trainBtn.disabled = true;
    trainBtn.textContent = "Training...";
    showBanner("Training CNN across seeds and evaluating on unseen test images...", "info");

    const payload = {
        model_type: modelTypeSelect.value,
        epochs: Number(epochsInput.value),
        lr: Number(lrInput.value),
        seeds: document.getElementById("seedsInput").value,
    };

    try {
        const res = await fetch("/api/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Training failed");
        renderEvaluation(data);
        showBanner(
            `Training complete! Mean test accuracy: ${(data.mean_test_acc * 100).toFixed(1)}% (best seed ${data.best_seed}).`,
            "success"
        );
        await fetchStatus();
    } catch (err) {
        showBanner(`Training failed: ${err.message}`, "error");
    } finally {
        trainBtn.disabled = false;
        trainBtn.textContent = "Train & Evaluate";
    }
});

predictBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    predictBtn.disabled = true;
    predictBtn.textContent = "Classifying...";
    hideBanner();

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
        const res = await fetch("/api/predict", {
            method: "POST",
            body: formData,
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Prediction failed");

        predictPlaceholder.hidden = true;
        predictOutput.hidden = false;
        predLabel.textContent = data.prediction;
        predConf.textContent = `${data.confidence_percent}%`;

        probList.innerHTML = data.probabilities
            .map(
                (item) => `
                <div>
                    <div class="prob-row-top">
                        <span>${item.class_name}</span>
                        <strong>${item.percent}%</strong>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill" style="width: ${item.percent}%"></div>
                    </div>
                </div>
            `
            )
            .join("");
    } catch (err) {
        showBanner(`Prediction failed: ${err.message}`, "error");
    } finally {
        predictBtn.textContent = "Classify Image";
        updatePredictButtonState();
    }
});

fetchStatus();
