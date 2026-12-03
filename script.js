const imageInput = document.getElementById('imageInput');
const dropzone = document.getElementById('dropzone');
const previewWrap = document.getElementById('previewWrap');
const previewImage = document.getElementById('previewImage');
const fileMeta = document.getElementById('fileMeta');
const analyzeBtn = document.getElementById('analyzeBtn');
const hint = document.getElementById('hint');
const removeBtn = document.getElementById('removeBtn');
const resultPlaceholder = document.getElementById('resultPlaceholder');
const resultContent = document.getElementById('resultContent');
const predictionTitle = document.getElementById('predictionTitle');
const predictionDetails = document.getElementById('predictionDetails');
const connectionStatus = document.getElementById('connectionStatus');
const modelStatusText = document.getElementById('modelStatusText');
const modelStatusDot = document.getElementById('modelStatusDot');

let selectedFile = null;
let previewUrl = null;

async function checkHealth() {
  try {
    const response = await fetch('/health');
    const data = await response.json();
    if (!response.ok || !data.model_loaded) throw new Error(data.message || 'Model unavailable');
    connectionStatus.innerHTML = '<i></i> AI model connected';
    modelStatusText.textContent = 'Connected';
    modelStatusDot.style.background = '#45d483';
  } catch (error) {
    connectionStatus.innerHTML = '<i></i> Model unavailable';
    modelStatusText.textContent = 'Unavailable';
    modelStatusDot.style.background = '#e8b65b';
  }
}

function showImage(file) {
  if (!file) return;
  const allowedTypes = ['image/jpeg', 'image/png', 'image/webp'];
  if (!allowedTypes.includes(file.type)) {
    hint.textContent = 'Please choose a JPG, PNG, or WEBP image.';
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    hint.textContent = 'This image is larger than 10 MB. Please choose a smaller file.';
    return;
  }

  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  fileMeta.textContent = `${file.name} · ${(file.size / (1024 * 1024)).toFixed(2)} MB`;
  previewWrap.classList.remove('hidden');
  analyzeBtn.disabled = false;
  analyzeBtn.textContent = 'Analyze image →';
  hint.textContent = 'Image ready. Click Analyze image to run the AI model.';
  resultPlaceholder.classList.add('hidden');
  resultContent.classList.remove('hidden');
  predictionTitle.textContent = 'Ready to analyze';
  predictionDetails.textContent = 'Your image is ready. Click Analyze image to get the model prediction.';
}

imageInput.addEventListener('change', (event) => showImage(event.target.files[0]));

['dragenter', 'dragover'].forEach(eventName => {
  dropzone.addEventListener(eventName, event => {
    event.preventDefault();
    dropzone.classList.add('dragover');
  });
});

['dragleave', 'drop'].forEach(eventName => {
  dropzone.addEventListener(eventName, event => {
    event.preventDefault();
    dropzone.classList.remove('dragover');
  });
});

dropzone.addEventListener('drop', event => {
  const file = event.dataTransfer.files[0];
  showImage(file);
});

removeBtn.addEventListener('click', () => {
  selectedFile = null;
  imageInput.value = '';
  previewImage.removeAttribute('src');
  previewWrap.classList.add('hidden');
  analyzeBtn.disabled = true;
  hint.textContent = 'Choose an image to enable the next step.';
  resultContent.classList.add('hidden');
  resultPlaceholder.classList.remove('hidden');
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
});

analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  const originalText = 'Analyze image →';
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = 'Analyzing...';
  hint.textContent = 'Uploading image and running the trained model...';
  resultPlaceholder.classList.add('hidden');
  resultContent.classList.remove('hidden');
  predictionTitle.textContent = 'Analyzing image';
  predictionDetails.textContent = 'Please wait while the model processes the image.';

  try {
    const formData = new FormData();
    formData.append('image', selectedFile);
    const response = await fetch('/predict', { method: 'POST', body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction failed');

    predictionTitle.textContent = data.display_label || data.prediction;
    const confidence = Number(data.confidence);
    predictionDetails.textContent =
      `Model class: ${data.prediction} · Confidence: ${confidence.toFixed(2)}%`;
    hint.textContent = 'Analysis complete.';
  } catch (error) {
    predictionTitle.textContent = 'Analysis failed';
    predictionDetails.textContent = error.message;
    hint.textContent = 'Check the model connection and try again.';
  } finally {
    analyzeBtn.disabled = !selectedFile;
    analyzeBtn.textContent = originalText;
  }
});

checkHealth();
