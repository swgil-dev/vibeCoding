// Created: 2026-01-12

document.addEventListener('DOMContentLoaded', function() {
    const canvas = document.getElementById('drawingCanvas');
    const ctx = canvas.getContext('2d');
    const recognizeBtn = document.getElementById('recognizeBtn');
    const clearBtn = document.getElementById('clearBtn');
    const predictionResult = document.getElementById('predictionResult');
    const confidenceResult = document.getElementById('confidenceResult');
    const probabilityBars = document.getElementById('probabilityBars');

    let isDrawing = false;
    let lastX = 0;
    let lastY = 0;

    // Initialize canvas
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 15;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Initialize probability bars
    initProbabilityBars();

    // Mouse events
    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseout', stopDrawing);

    // Touch events for mobile
    canvas.addEventListener('touchstart', handleTouchStart);
    canvas.addEventListener('touchmove', handleTouchMove);
    canvas.addEventListener('touchend', stopDrawing);

    // Button events
    recognizeBtn.addEventListener('click', recognize);
    clearBtn.addEventListener('click', clearCanvas);

    function startDrawing(e) {
        isDrawing = true;
        [lastX, lastY] = getPosition(e);
    }

    function draw(e) {
        if (!isDrawing) return;

        const [x, y] = getPosition(e);

        ctx.beginPath();
        ctx.moveTo(lastX, lastY);
        ctx.lineTo(x, y);
        ctx.stroke();

        [lastX, lastY] = [x, y];
    }

    function stopDrawing() {
        isDrawing = false;
    }

    function handleTouchStart(e) {
        e.preventDefault();
        const touch = e.touches[0];
        const mouseEvent = new MouseEvent('mousedown', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    }

    function handleTouchMove(e) {
        e.preventDefault();
        const touch = e.touches[0];
        const mouseEvent = new MouseEvent('mousemove', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    }

    function getPosition(e) {
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;
        return [
            (e.clientX - rect.left) * scaleX,
            (e.clientY - rect.top) * scaleY
        ];
    }

    function clearCanvas() {
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        predictionResult.textContent = '-';
        confidenceResult.textContent = '-';
        resetProbabilityBars();
    }

    function initProbabilityBars() {
        probabilityBars.innerHTML = '';
        for (let i = 0; i < 10; i++) {
            const row = document.createElement('div');
            row.className = 'prob-row';
            row.innerHTML = `
                <span class="prob-digit">${i}:</span>
                <div class="prob-bar-container">
                    <div class="prob-bar" id="bar-${i}" style="width: 0%"></div>
                </div>
                <span class="prob-percent" id="percent-${i}">0%</span>
            `;
            probabilityBars.appendChild(row);
        }
    }

    function resetProbabilityBars() {
        for (let i = 0; i < 10; i++) {
            const bar = document.getElementById(`bar-${i}`);
            const percent = document.getElementById(`percent-${i}`);
            bar.style.width = '0%';
            bar.classList.remove('highlight');
            percent.textContent = '0%';
        }
    }

    function updateProbabilityBars(probabilities, prediction) {
        for (let i = 0; i < 10; i++) {
            const bar = document.getElementById(`bar-${i}`);
            const percent = document.getElementById(`percent-${i}`);
            const prob = probabilities[i] * 100;

            bar.style.width = `${prob}%`;
            percent.textContent = `${Math.round(prob)}%`;

            if (i === prediction) {
                bar.classList.add('highlight');
            } else {
                bar.classList.remove('highlight');
            }
        }
    }

    async function recognize() {
        const imageData = canvas.toDataURL('image/png');

        try {
            recognizeBtn.disabled = true;
            recognizeBtn.textContent = 'Processing...';

            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ image: imageData })
            });

            const result = await response.json();

            if (result.error) {
                alert('Error: ' + result.error);
                return;
            }

            predictionResult.textContent = result.prediction;
            confidenceResult.textContent = `${(result.confidence * 100).toFixed(1)}%`;
            updateProbabilityBars(result.probabilities, result.prediction);

        } catch (error) {
            alert('Error connecting to server: ' + error.message);
        } finally {
            recognizeBtn.disabled = false;
            recognizeBtn.textContent = 'Recognize';
        }
    }
});
