// ===== DOM 引用 =====
const uploadArea = document.getElementById("uploadArea");
const imageInput = document.getElementById("imageInput");
const detectBtn = document.getElementById("detectBtn");
const placeholder = document.getElementById("placeholder");
const resultImage = document.getElementById("resultImage");
const outputImage = document.getElementById("outputImage");
const loadingOverlay = document.getElementById("loadingOverlay");
const statsPanel = document.getElementById("statsPanel");
const totalBadge = document.getElementById("totalBadge");
const shipCount = document.getElementById("shipCount");
const aircraftCount = document.getElementById("aircraftCount");
const vehicleCount = document.getElementById("vehicleCount");
const detailList = document.getElementById("detailList");
const imageSize = document.getElementById("imageSize");
const inferenceMethod = document.getElementById("inferenceMethod");
const confSlider = document.getElementById("confSlider");
const confValue = document.getElementById("confValue");
const iouSlider = document.getElementById("iouSlider");
const iouValue = document.getElementById("iouValue");

let selectedFile = null;

// ===== 滑块联动 =====
confSlider.addEventListener("input", () => {
    confValue.textContent = parseFloat(confSlider.value).toFixed(2);
});
iouSlider.addEventListener("input", () => {
    iouValue.textContent = parseFloat(iouSlider.value).toFixed(2);
});

// ===== 上传交互 =====
uploadArea.addEventListener("click", () => imageInput.click());

uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.classList.add("dragover");
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("dragover");
});

uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) handleFileSelect(file);
});

imageInput.addEventListener("change", (e) => {
    if (e.target.files[0]) handleFileSelect(e.target.files[0]);
});

function handleFileSelect(file) {
    if (!file.type.match(/image\/(jpeg|png)/)) {
        alert("请上传 JPG 或 PNG 格式的图片");
        return;
    }
    if (file.size > 20 * 1024 * 1024) {
        alert("图片超过 20MB 限制，请压缩后上传");
        return;
    }

    selectedFile = file;

    // 显示缩略图
    const reader = new FileReader();
    reader.onload = (e) => {
        uploadArea.innerHTML = `
            <img src="${e.target.result}" class="preview-thumb" alt="preview">
            <p class="upload-text" style="margin-top:8px;font-size:13px;">${file.name}</p>
            <p class="upload-hint">点击重新选择</p>
        `;
        uploadArea.classList.add("has-image");
        detectBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

// ===== 检测按钮 =====
detectBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    // 重置界面
    statsPanel.style.display = "none";
    resultImage.style.display = "none";
    placeholder.style.display = "none";
    loadingOverlay.style.display = "flex";

    const formData = new FormData();
    formData.append("image", selectedFile);
    formData.append("conf", confSlider.value);
    formData.append("iou", iouSlider.value);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData,
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.error || `服务器错误 ${response.status}`);
        }

        const data = await response.json();

        // 显示检测结果图
        outputImage.src = data.image;
        resultImage.style.display = "block";
        imageSize.textContent = `${data.width} × ${data.height}`;
        inferenceMethod.textContent = data.method === "tile" ? "分块推理" : "直接推理";

        // 显示统计
        totalBadge.textContent = data.total;

        // 大数统计
        shipCount.textContent = data.summary["舰船"];
        aircraftCount.textContent = data.summary["飞机"];
        vehicleCount.textContent = data.summary["发射车"];

        // 详细类别列表
        renderDetailList(data.class_counts);

        statsPanel.style.display = "block";
    } catch (err) {
        alert("检测失败: " + err.message);
        placeholder.style.display = "flex";
    } finally {
        loadingOverlay.style.display = "none";
    }
});

// ===== 渲染详细类别 =====
function renderDetailList(classCounts) {
    detailList.innerHTML = "";

    const entries = Object.entries(classCounts);
    if (entries.length === 0) {
        detailList.innerHTML = '<div class="detail-empty">未检测到目标</div>';
        return;
    }

    // 按数量降序排列
    entries.sort((a, b) => b[1] - a[1]);

    // 类别ID对应的颜色
    const classColors = {
        HM: "#00d4ff", LQS: "#00bcd4", QHS: "#0097a7", MS: "#26c6da",
        FSC: "#10b981",
    };
    const defaultColors = ["#f59e0b", "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6", "#f97316", "#6366f1"];

    entries.forEach(([name, count], idx) => {
        const color = classColors[name] || defaultColors[idx % defaultColors.length];
        const item = document.createElement("div");
        item.className = "detail-item";
        item.innerHTML = `
            <span class="cls-dot" style="background:${color}"></span>
            <span class="cls-name">${name}</span>
            <span class="cls-count">${count}</span>
        `;
        detailList.appendChild(item);
    });
}
