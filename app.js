import {
    FaceLandmarker,
    HandLandmarker,
    FilesetResolver,
    DrawingUtils,
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';

const video = document.getElementById('webcam');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const btnMeasure = document.getElementById('btn-measure');
const btnRecalibrate = document.getElementById('btn-recalibrate');
const habitListEl = document.getElementById('habit-list');
const aiStatusEl = document.getElementById('ai-status');
const debugScoresEl = document.getElementById('debug-scores');

const LABEL_MEASURE_START = '측정 시작 (정면 응시)';
const LABEL_MEASURE_STOP = '측정 종료 (카메라 끄기)';

const HABITS = [
    {
        id: 'frown',
        label: '😠 미간 찌푸림',
        status: 'implemented',
        type: 'blendshape',
        shapes: ['browDownLeft', 'browDownRight'],
        accentClass: 'text-red-400',
        enterDelta: 0.05,
        exitDelta: 0.02,
    },
    {
        id: 'browRaise',
        label: '😲 눈썹 치켜뜨기',
        status: 'implemented',
        type: 'blendshape',
        shapes: ['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'],
        accentClass: 'text-sky-400',
        enterDelta: 0.10,
        exitDelta: 0.05,
    },
    {
        id: 'eyeSquint',
        label: '😣 눈 찡그리기',
        status: 'implemented',
        type: 'blendshape',
        shapes: ['eyeSquintLeft', 'eyeSquintRight'],
        accentClass: 'text-amber-400',
        enterDelta: 0.10,
        exitDelta: 0.05,
    },
    {
        id: 'pucker',
        label: '😗 입 오므리기',
        status: 'implemented',
        type: 'blendshape',
        shapes: ['mouthPucker'],
        accentClass: 'text-pink-400',
        enterDelta: 0.10,
        exitDelta: 0.05,
    },
    {
        id: 'mouthFrown',
        label: '☹️ 입꼬리 내리기',
        status: 'implemented',
        type: 'blendshape',
        shapes: ['mouthFrownLeft', 'mouthFrownRight'],
        accentClass: 'text-purple-400',
        enterDelta: 0.03,
        exitDelta: 0.01,
    },
    {
        id: 'noseFlare',
        label: '👃 코 벌렁거리기 (찡긋)',
        status: 'implemented',
        type: 'blendshape',
        shapes: ['noseSneerLeft', 'noseSneerRight'],
        accentClass: 'text-orange-400',
        enterDelta: 0.03,
        exitDelta: 0.01,
    },
    {
        id: 'touch',
        label: '✋ 피부 만지기',
        status: 'implemented',
        type: 'handFaceOverlap',
        accentClass: 'text-emerald-400',
        enterMs: 80,
        exitMs: 200,
        bboxPadding: 0.04,
    },
    {
        id: 'shrug',
        label: '🤷 어깨 으쓱하기',
        status: 'planned',
        shapes: [],
        accentClass: 'text-indigo-400',
    },
];

const habitStates = HABITS.map((h) => ({
    ...h,
    baseline: null,
    count: 0,
    isActive: false,
    currentScore: 0,
    overlapStartTime: null,
    lastOverlapTime: null,
    countEl: null,
}));

let stream = null;
let faceLandmarker = null;
let handLandmarker = null;
let drawingUtils = null;
let rafId = null;
let lastVideoTime = -1;
let lastDebugUpdate = 0;
let faceDetected = false;
let measurementStartTime = null;

function renderHabitRows() {
    habitListEl.innerHTML = '';
    habitStates.forEach((h) => {
        const row = document.createElement('div');
        const isPlanned = h.status === 'planned';
        row.className = `flex justify-between items-center bg-gray-700 p-2 rounded-lg ${
            isPlanned ? 'opacity-50' : ''
        }`;

        const left = document.createElement('span');
        left.className = 'text-sm';
        left.textContent = h.label;

        const right = document.createElement('span');
        right.id = `count-${h.id}`;
        right.className = `font-bold ${h.accentClass}`;

        row.appendChild(left);
        row.appendChild(right);
        habitListEl.appendChild(row);

        h.countEl = right;
        updateHabitDisplay(h);
    });
}

function updateHabitDisplay(h) {
    if (h.status !== 'implemented') {
        h.countEl.textContent = '미구현';
        h.countEl.className = 'text-xs font-medium text-gray-400 bg-gray-600 px-2 py-0.5 rounded';
        return;
    }
    if (h.baseline === null) {
        h.countEl.textContent = '대기 중';
        h.countEl.className = `text-sm font-bold ${h.accentClass}`;
    } else {
        h.countEl.textContent = `${h.count}회`;
        h.countEl.className = `text-2xl font-bold ${h.accentClass}`;
    }
}

async function initModels() {
    try {
        const fileset = await FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
        );

        aiStatusEl.textContent = 'Face 모델 로드 중...';
        faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
            baseOptions: {
                modelAssetPath:
                    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
                delegate: 'GPU',
            },
            outputFaceBlendshapes: true,
            runningMode: 'VIDEO',
            numFaces: 1,
        });

        aiStatusEl.textContent = 'Hand 모델 로드 중...';
        handLandmarker = await HandLandmarker.createFromOptions(fileset, {
            baseOptions: {
                modelAssetPath:
                    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
                delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numHands: 2,
        });

        drawingUtils = new DrawingUtils(ctx);
        aiStatusEl.textContent = 'AI 모델 준비 완료 ✓';
        aiStatusEl.classList.remove('text-gray-500');
        aiStatusEl.classList.add('text-teal-400');
    } catch (err) {
        console.error('MediaPipe 초기화 실패:', err);
        aiStatusEl.textContent = 'AI 모델 로드 실패 ✗';
        aiStatusEl.classList.add('text-red-400');
        alert('AI 모델 로드 실패: ' + err.message);
    }
}

function computeFaceBbox(faceLandmarks, padding) {
    let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity;
    for (const lm of faceLandmarks) {
        if (lm.x < minX) minX = lm.x;
        if (lm.x > maxX) maxX = lm.x;
        if (lm.y < minY) minY = lm.y;
        if (lm.y > maxY) maxY = lm.y;
    }
    return {
        minX: minX - padding,
        maxX: maxX + padding,
        minY: minY - padding,
        maxY: maxY + padding,
    };
}

function checkHandFaceOverlap(faceBbox, handLandmarksList) {
    for (const hand of handLandmarksList) {
        for (const lm of hand) {
            if (
                lm.x >= faceBbox.minX &&
                lm.x <= faceBbox.maxX &&
                lm.y >= faceBbox.minY &&
                lm.y <= faceBbox.maxY
            ) {
                return true;
            }
        }
    }
    return false;
}

async function turnCameraOn() {
    stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
        audio: false,
    });
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    predictLoop();
}

function turnCameraOff() {
    if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
    }
    if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
    }
    video.srcObject = null;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    debugScoresEl.textContent = '';
    lastVideoTime = -1;
    faceDetected = false;
    habitStates.forEach((h) => {
        h.currentScore = 0;
        h.isActive = false;
        h.overlapStartTime = null;
        h.lastOverlapTime = null;
    });
}

function predictLoop() {
    if (!stream) return;
    if (!faceLandmarker || !video.videoWidth) {
        rafId = requestAnimationFrame(predictLoop);
        return;
    }

    if (canvas.width !== video.videoWidth) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
    }

    if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const tsMs = performance.now();
        const result = faceLandmarker.detectForVideo(video, tsMs);

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (result.faceLandmarks && result.faceLandmarks.length > 0) {
            faceDetected = true;
            const landmarks = result.faceLandmarks[0];
            const blendshapes = result.faceBlendshapes?.[0]?.categories ?? [];

            drawingUtils.drawConnectors(
                landmarks,
                FaceLandmarker.FACE_LANDMARKS_TESSELATION,
                { color: '#22d3ee33', lineWidth: 0.5 }
            );
            drawingUtils.drawConnectors(
                landmarks,
                FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
                { color: '#fbbf24', lineWidth: 2 }
            );
            drawingUtils.drawConnectors(
                landmarks,
                FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
                { color: '#fbbf24', lineWidth: 2 }
            );

            let handLandmarksList = [];
            if (handLandmarker) {
                const handResult = handLandmarker.detectForVideo(video, tsMs);
                handLandmarksList = handResult.landmarks ?? [];
                for (const hand of handLandmarksList) {
                    drawingUtils.drawConnectors(hand, HandLandmarker.HAND_CONNECTIONS, {
                        color: '#10b981',
                        lineWidth: 2,
                    });
                    drawingUtils.drawLandmarks(hand, { color: '#34d399', radius: 2 });
                }
            }

            const touchHabit = habitStates.find((h) => h.id === 'touch');
            const padding = touchHabit?.bboxPadding ?? 0.04;
            const faceBbox = computeFaceBbox(landmarks, padding);
            const handFaceOverlap = checkHandFaceOverlap(faceBbox, handLandmarksList);

            habitStates.forEach((h) => {
                if (h.status !== 'implemented') return;

                if (h.type === 'blendshape') {
                    const scores = h.shapes.map(
                        (name) => blendshapes.find((c) => c.categoryName === name)?.score ?? 0
                    );
                    h.currentScore = scores.reduce((a, b) => a + b, 0) / scores.length;

                    if (h.baseline === null) return;
                    const delta = h.currentScore - h.baseline;

                    if (!h.isActive && delta >= h.enterDelta) {
                        h.isActive = true;
                        h.count += 1;
                        updateHabitDisplay(h);
                        h.countEl.classList.add('animate-pulse');
                        setTimeout(() => h.countEl.classList.remove('animate-pulse'), 400);
                    } else if (h.isActive && delta <= h.exitDelta) {
                        h.isActive = false;
                    }
                } else if (h.type === 'handFaceOverlap') {
                    if (h.baseline === null) return;
                    if (handFaceOverlap) {
                        if (!h.overlapStartTime) h.overlapStartTime = tsMs;
                        h.lastOverlapTime = tsMs;
                        if (!h.isActive && tsMs - h.overlapStartTime >= h.enterMs) {
                            h.isActive = true;
                            h.count += 1;
                            updateHabitDisplay(h);
                            h.countEl.classList.add('animate-pulse');
                            setTimeout(() => h.countEl.classList.remove('animate-pulse'), 400);
                        }
                    } else {
                        h.overlapStartTime = null;
                        if (
                            h.isActive &&
                            h.lastOverlapTime &&
                            tsMs - h.lastOverlapTime >= h.exitMs
                        ) {
                            h.isActive = false;
                        }
                    }
                }
            });

            if (tsMs - lastDebugUpdate > 200) {
                lastDebugUpdate = tsMs;
                const lines = habitStates
                    .filter((h) => h.status === 'implemented')
                    .map((h) => {
                        const flag = h.isActive ? '🔴' : '  ';
                        if (h.type === 'blendshape') {
                            const base = h.baseline === null ? '----' : h.baseline.toFixed(2);
                            const cur = h.currentScore.toFixed(2);
                            const delta =
                                h.baseline === null
                                    ? '----'
                                    : (h.currentScore - h.baseline).toFixed(2);
                            return `${flag} ${h.id.padEnd(10)} cur:${cur} base:${base} Δ${delta}`;
                        } else if (h.type === 'handFaceOverlap') {
                            const overlap = handFaceOverlap ? 'YES' : ' no';
                            const hands = handLandmarksList.length;
                            return `${flag} ${h.id.padEnd(10)} hands:${hands} overlap:${overlap}`;
                        }
                        return `${flag} ${h.id}`;
                    });
                debugScoresEl.textContent = lines.join('\n');
            }
        }
    }

    rafId = requestAnimationFrame(predictLoop);
}

async function waitForFaceReady(maxWaitMs = 3000) {
    const start = performance.now();
    while (performance.now() - start < maxWaitMs) {
        if (faceDetected) return true;
        await new Promise((r) => setTimeout(r, 100));
    }
    return false;
}

function runCalibrationSample() {
    return new Promise((resolve) => {
        const samples = {};
        habitStates.forEach((h) => {
            if (h.status === 'implemented' && h.type === 'blendshape') samples[h.id] = [];
        });
        const startTime = performance.now();

        const collect = () => {
            habitStates.forEach((h) => {
                if (h.status === 'implemented' && h.type === 'blendshape') {
                    samples[h.id].push(h.currentScore);
                }
            });
            if (performance.now() - startTime < 1000) {
                requestAnimationFrame(collect);
            } else {
                habitStates.forEach((h) => {
                    if (h.status !== 'implemented') return;
                    if (h.type === 'blendshape') {
                        const ss = samples[h.id];
                        if (ss.length > 0) {
                            h.baseline = ss.reduce((a, b) => a + b, 0) / ss.length;
                        }
                        console.log(`[${h.id}] baseline: ${h.baseline.toFixed(4)} (${ss.length}개 평균)`);
                    } else {
                        // hand-face overlap: baseline은 의미 없지만 활성화 표시용으로 0 설정
                        h.baseline = 0;
                        console.log(`[${h.id}] 활성화 (baseline 불필요)`);
                    }
                    h.count = 0;
                    h.isActive = false;
                    h.overlapStartTime = null;
                    h.lastOverlapTime = null;
                    updateHabitDisplay(h);
                });
                resolve();
            }
        };
        collect();
    });
}

async function startMeasurement() {
    if (!faceLandmarker || !handLandmarker) {
        alert('AI 모델이 아직 로드 중입니다. 잠시 후 다시 시도해주세요.');
        return;
    }

    btnMeasure.disabled = true;
    btnMeasure.textContent = '카메라 켜는 중...';

    try {
        await turnCameraOn();
    } catch (err) {
        console.error('카메라 접근 실패:', err);
        if (err.name === 'NotAllowedError') {
            alert('카메라 권한이 거부되었습니다. 브라우저 주소창의 자물쇠 아이콘에서 권한을 허용해주세요.');
        } else if (err.name === 'NotFoundError') {
            alert('연결된 카메라를 찾을 수 없습니다.');
        } else {
            alert('카메라 시작 중 오류: ' + err.message);
        }
        btnMeasure.disabled = false;
        btnMeasure.textContent = LABEL_MEASURE_START;
        return;
    }

    btnMeasure.textContent = '얼굴 인식 중...';
    const detected = await waitForFaceReady();
    if (!detected) {
        alert('얼굴 인식에 실패했습니다. 정면을 보고 다시 시도해주세요.');
        stopMeasurement();
        return;
    }

    btnMeasure.textContent = '캘리브레이션 중... (정면 유지)';
    await runCalibrationSample();

    measurementStartTime = performance.now();
    btnMeasure.disabled = false;
    btnMeasure.textContent = LABEL_MEASURE_STOP;
    btnRecalibrate.disabled = false;
}

function formatDuration(ms) {
    const totalSec = Math.round(ms / 1000);
    const min = Math.floor(totalSec / 60);
    const sec = totalSec % 60;
    if (min > 0) return `${min}분 ${sec}초`;
    return `${sec}초`;
}

function showReport(elapsedMs, records) {
    document.getElementById('report-modal')?.remove();

    const total = records.reduce((a, r) => a + r.count, 0);
    const detected = records.filter((r) => r.count > 0).sort((a, b) => b.count - a.count);

    const overlay = document.createElement('div');
    overlay.id = 'report-modal';
    overlay.className =
        'fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4';

    const rowsHtml = detected.length
        ? detected
              .map(
                  (r) => `
        <div class="flex justify-between items-center bg-gray-700 px-3 py-2 rounded-lg">
            <span class="text-sm">${r.label}</span>
            <span class="text-lg font-bold ${r.accentClass}">${r.count}회</span>
        </div>`
              )
              .join('')
        : `<p class="text-center text-gray-400 py-4">감지된 습관이 없습니다. 훌륭해요! 🎉</p>`;

    overlay.innerHTML = `
    <div class="bg-gray-800 w-full max-w-md rounded-2xl shadow-2xl p-6 space-y-4 max-h-[90vh] overflow-y-auto">
        <div class="text-center space-y-1">
            <h2 class="text-2xl font-bold text-teal-400">📋 측정 리포트</h2>
            <p class="text-gray-300">
                <span class="font-semibold text-white">${formatDuration(elapsedMs)}</span> 동안
                총 <span class="font-semibold text-white">${total}회</span>의 무의식적 습관이 감지되었습니다.
            </p>
        </div>
        <div class="space-y-2">${rowsHtml}</div>
        <button id="report-close" type="button"
            class="w-full bg-teal-500 hover:bg-teal-600 text-white font-bold py-3 px-4 rounded-lg transition">
            닫기
        </button>
    </div>`;

    document.body.appendChild(overlay);
    const close = () => overlay.remove();
    overlay.querySelector('#report-close').addEventListener('click', close);
    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) close();
    });
}

function stopMeasurement() {
    if (measurementStartTime !== null) {
        const elapsedMs = performance.now() - measurementStartTime;
        const records = habitStates
            .filter((h) => h.status === 'implemented')
            .map((h) => ({ label: h.label, count: h.count, accentClass: h.accentClass }));
        showReport(elapsedMs, records);
    }
    measurementStartTime = null;

    turnCameraOff();
    habitStates.forEach((h) => {
        if (h.status !== 'implemented') return;
        h.baseline = null;
        h.count = 0;
        h.isActive = false;
        h.overlapStartTime = null;
        h.lastOverlapTime = null;
        updateHabitDisplay(h);
    });
    btnMeasure.disabled = false;
    btnMeasure.textContent = LABEL_MEASURE_START;
    btnRecalibrate.disabled = true;
}

btnMeasure.addEventListener('click', () => {
    if (stream) {
        stopMeasurement();
    } else {
        startMeasurement();
    }
});

btnRecalibrate.addEventListener('click', async () => {
    if (!stream) {
        alert('먼저 측정을 시작해주세요.');
        return;
    }
    btnRecalibrate.disabled = true;
    btnRecalibrate.textContent = '측정 중... (정면 유지)';
    await runCalibrationSample();
    btnRecalibrate.disabled = false;
    btnRecalibrate.textContent = '재캘리브레이션';
});

renderHabitRows();
initModels();
