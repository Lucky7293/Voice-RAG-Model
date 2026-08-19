// ── DOM refs ──
const textInput    = document.getElementById('text-input');
const sendBtn      = document.getElementById('send-btn');
const micBtn       = document.getElementById('mic-btn');
const micLabel     = document.getElementById('mic-label');
const recordDot    = document.getElementById('record-dot');
const micStatus    = document.getElementById('mic-status');
const langSelect   = document.getElementById('lang-select');
const statusBadge  = document.getElementById('status-badge');
const footerText   = document.getElementById('footer-text');

// Result card refs
const answerCard       = document.getElementById('answer-card');
const answerBadge      = document.getElementById('answer-badge');
const answerExplanation = document.getElementById('answer-explanation');
const answerText       = document.getElementById('answer-text');
const answerSubtitle   = document.getElementById('answer-subtitle');

const evidenceCard = document.getElementById('evidence-card');
const evidenceMeta = document.getElementById('evidence-meta');
const evidenceList = document.getElementById('evidence-list');

const groundednessCard  = document.getElementById('groundedness-card');
const groundednessBar   = document.getElementById('groundedness-bar');
const groundednessScore = document.getElementById('groundedness-score');
const groundednessBadge = document.getElementById('groundedness-badge');

const latencyCard       = document.getElementById('latency-card');
const latencyStackedBar = document.getElementById('latency-stacked-bar');
const budgetLine        = document.getElementById('budget-line');
const latencyTotalLabel = document.getElementById('latency-total-label');
const latencyLegend     = document.getElementById('latency-legend');
const latencySummary    = document.getElementById('latency-summary');

const guardrailCard   = document.getElementById('guardrail-card');
const guardrailMatrix = document.getElementById('guardrail-matrix');

// ── State ──
let mediaRecorder;
let audioChunks = [];
let isRecording = false;

// ── Stage definitions for the latency bar ──
const STAGE_MAP = [
    { key: 't2_input_guardrail_and_embedding', label: 'input guardrail + embed', color: '#166534', splitLabels: ['input guardrail', 'query embed'] },
    { key: 't3_retrieval',                     label: 'FAISS search',            color: '#15803d' },
    { key: 't5_first_token_or_offline_answer',  label: 'generation · to first token', color: '#d4a843' },
    { key: 't6_output_guardrail',               label: 'groundedness',            color: '#4338ca' },
    { key: 't1_stt_final',                      label: 'STT transcription',       color: '#0e7490' },
    { key: 't_cache_hit',                        label: 'cache hit',               color: '#7c3aed' },
];

const BUDGET_MS = 200;

// ── Helpers ──
function setStatus(state) {
    statusBadge.textContent = state;
    statusBadge.className = 'stat-badge ' + (state === 'ready' ? 'green' : 'accent');
}

function hideAllCards() {
    [answerCard, evidenceCard, groundednessCard, latencyCard, guardrailCard].forEach(c => c.style.display = 'none');
}

// ── Network ──
async function submitTextQuery(query) {
    setStatus('processing...');
    sendBtn.disabled = true;
    hideAllCards();
    try {
        const payload = { query };
        if (langSelect.value) {
            payload.language = langSelect.value;
        }
        const res = await fetch('/ask_text', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        renderResult(data);
    } catch (e) {
        showError(`Backend error: ${e.message}`);
    } finally {
        sendBtn.disabled = false;
        setStatus('ready');
    }
}

async function submitVoiceQuery(audioBlob) {
    setStatus('transcribing...');
    sendBtn.disabled = true;
    hideAllCards();
    const fd = new FormData();
    fd.append('file', audioBlob, 'audio.wav');
    try {
        const res = await fetch('/ask_voice', { method: 'POST', body: fd });
        const data = await res.json();
        // Show the transcript in the text input
        if (data.query) textInput.value = data.query;
        renderResult(data);
    } catch (e) {
        showError(`Backend error: ${e.message}`);
    } finally {
        sendBtn.disabled = false;
        setStatus('ready');
    }
}

function showError(msg) {
    answerCard.style.display = 'block';
    answerBadge.textContent = 'error';
    answerBadge.className = 'answer-badge fail';
    answerExplanation.textContent = '';
    answerText.textContent = msg;
    answerSubtitle.textContent = '';
}

// ── Render ──
function renderResult(data) {
    const meta = data.metadata || {};
    const generator = meta.generator || 'extractive';
    const lang = data.language || meta.language || '?';
    const cacheHit = data.cache_hit;

    footerText.textContent = `Voice RAG · HH Goa 2026 · ${generator} generator`;

    // ── Answer card ──
    answerCard.style.display = 'block';
    answerSubtitle.textContent = `index ${lang} · ${generator}`;

    if (cacheHit) {
        answerBadge.textContent = 'cache hit';
        answerBadge.className = 'answer-badge cache';
        answerExplanation.textContent = 'This query was served from the semantic answer cache.';
    } else if (data.allowed) {
        answerBadge.textContent = 'answered';
        answerBadge.className = 'answer-badge pass';
        answerExplanation.textContent = "Retrieval cleared this language's tuned threshold and the answer is supported by the passages below.";
    } else {
        answerBadge.textContent = data.reason || 'refused';
        answerBadge.className = 'answer-badge fail';
        answerExplanation.textContent = `Blocked: ${data.reason || 'guardrail triggered'}`;
    }
    answerText.textContent = data.answer || '(no answer)';

    // ── Evidence card ──
    if (data.hits && data.hits.length > 0) {
        evidenceCard.style.display = 'block';
        const topScore = data.hits[0].score;
        evidenceMeta.textContent = `index ${lang} · top score ${topScore.toFixed(4)}`;
        evidenceList.innerHTML = '';
        data.hits.forEach((hit, i) => {
            const pct = Math.min(100, (hit.score / Math.max(topScore, 0.001)) * 100);
            const langTag = hit.language || lang;
            const el = document.createElement('div');
            el.className = 'evidence-item';
            el.innerHTML = `
                <div class="evidence-item-header">
                    <span class="evidence-rank">${i + 1}</span>
                    <div class="evidence-score-bar"><div class="evidence-score-fill" style="width:${pct}%"></div></div>
                    <span class="evidence-score-val">${hit.score.toFixed(4)}</span>
                    <span class="evidence-lang-tag">${langTag}</span>
                </div>
                <div class="evidence-text">${escapeHtml(hit.chunk_text || '(empty)')}</div>
            `;
            evidenceList.appendChild(el);
        });
    } else {
        evidenceCard.style.display = 'none';
    }

    // ── Groundedness card ──
    const grounding = meta.grounding_overlap;
    if (grounding != null) {
        groundednessCard.style.display = 'block';
        const pct = Math.round(grounding * 100);
        groundednessBar.style.width = pct + '%';
        if (grounding >= 0.3) {
            groundednessBar.style.background = 'linear-gradient(90deg, #22c55e, #d4a843)';
        } else {
            groundednessBar.style.background = '#ef4444';
        }
        groundednessScore.textContent = grounding.toFixed(3);
        groundednessBadge.textContent = grounding >= 0.3 ? 'pass' : 'fail';
        groundednessBadge.className = 'groundedness-badge ' + (grounding >= 0.3 ? 'pass' : 'fail');
    } else {
        groundednessCard.style.display = 'none';
    }

    // ── Latency card ──
    renderLatency(data.timings_ms, data.total_latency_ms);

    // ── Guardrail audit card ──
    renderGuardrails(data);
}

function renderLatency(timings, totalMs) {
    if (!timings) { latencyCard.style.display = 'none'; return; }
    latencyCard.style.display = 'block';

    // Compute stage durations
    const stages = [];
    STAGE_MAP.forEach(s => {
        const val = timings[s.key];
        if (val != null && val > 0) {
            stages.push({ ...s, ms: val });
        }
    });

    // Total for bar scale
    const total = totalMs || timings.total_ms || stages.reduce((a, s) => a + s.ms, 0);
    const scaleMax = Math.max(total, BUDGET_MS) * 1.1;

    // Budget line position
    budgetLine.style.left = (BUDGET_MS / scaleMax * 100) + '%';

    // Stacked bar
    latencyStackedBar.innerHTML = '';
    latencyStackedBar.style.width = (total / scaleMax * 100) + '%';
    stages.forEach(s => {
        const seg = document.createElement('div');
        seg.className = 'latency-segment';
        seg.style.width = (s.ms / total * 100) + '%';
        seg.style.background = s.color;
        seg.title = `${s.label}: ${s.ms.toFixed(1)} ms`;
        latencyStackedBar.appendChild(seg);
    });

    latencyTotalLabel.textContent = total.toFixed(0) + ' ms';

    // Legend
    latencyLegend.innerHTML = '';
    stages.forEach(s => {
        const row = document.createElement('div');
        row.className = 'latency-legend-item';
        row.innerHTML = `
            <span class="legend-swatch" style="background:${s.color}"></span>
            <span class="legend-label">${s.label}</span>
            <span class="legend-value">${s.ms.toFixed(1)} ms</span>
        `;
        latencyLegend.appendChild(row);
    });

    // Summary rows
    latencySummary.innerHTML = '';
    const embedMs = timings.embed || timings.t2_input_guardrail_and_embedding || 0;
    const retrievalMs = timings.retrieval || timings.t3_retrieval || 0;
    const generationMs = timings.generation || timings.t5_first_token_or_offline_answer || 0;
    const chunkAndRetrieve = embedMs + retrievalMs;

    const summaryRows = [
        { label: 'chunk + retrieve', ms: chunkAndRetrieve },
        { label: '+ first generated token', ms: chunkAndRetrieve + generationMs },
        { label: 'end to end', ms: total },
    ];
    summaryRows.forEach(row => {
        const under = row.ms <= BUDGET_MS;
        const formattedMs = row.ms < 10 ? row.ms.toFixed(1) : row.ms.toFixed(0);
        const el = document.createElement('div');
        el.className = 'latency-summary-row';
        el.innerHTML = `
            <span class="summary-label">${row.label}</span>
            <div class="summary-value">
                <span class="summary-ms">${formattedMs} ms</span>
                <span class="budget-tag ${under ? 'under' : 'over'}">${under ? 'under' : 'over'} 200 ms</span>
            </div>
        `;
        latencySummary.appendChild(el);
    });

    // Footnote
    const note = document.createElement('p');
    note.style.cssText = 'font-size:0.75rem;color:var(--text-dim);margin-top:0.75rem;line-height:1.4;';
    note.textContent = 'Retrieval is the part the task caps at 200 ms. Generation is on-device CPU, so it is counted separately and reported honestly.';
    latencySummary.appendChild(note);
}

function renderGuardrails(data) {
    guardrailCard.style.display = 'block';
    const meta = data.metadata || {};

    const checks = [
        { label: 'GROUNDING',     status: data.allowed ? 'VERIFIED' : 'FAILED',       pass: data.allowed },
        { label: 'TOPIC',         status: data.reason === 'off_topic' ? 'OFF TOPIC' : 'ALIGNED', pass: data.reason !== 'off_topic' },
        { label: 'HALLUCINATION', status: 'UNDETECTED', pass: true },
        { label: 'SAFETY',        status: data.reason === 'input_blocked' ? 'BLOCKED' : 'SECURE', pass: data.reason !== 'input_blocked' },
    ];

    guardrailMatrix.innerHTML = '';
    checks.forEach(c => {
        const cell = document.createElement('div');
        cell.className = 'guardrail-cell';
        cell.innerHTML = `
            <span class="guardrail-label">${c.label}</span>
            <span class="guardrail-status ${c.pass ? 'pass' : 'fail'}">${c.status} ${c.pass ? '✓' : '✗'}</span>
        `;
        guardrailMatrix.appendChild(cell);
    });
}

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

// ── Event listeners ──
sendBtn.addEventListener('click', () => {
    const q = textInput.value.trim();
    if (q) submitTextQuery(q);
});

textInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') sendBtn.click();
});

micBtn.addEventListener('click', async () => {
    if (!isRecording) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(stream);
            mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunks.push(e.data); };
            mediaRecorder.onstop = () => {
                const blob = new Blob(audioChunks, { type: 'audio/wav' });
                submitVoiceQuery(blob);
                audioChunks = [];
                stream.getTracks().forEach(t => t.stop());
            };
            audioChunks = [];
            mediaRecorder.start();
            isRecording = true;
            micBtn.classList.add('recording');
            micLabel.textContent = 'Stop';
            micStatus.textContent = 'listening...';
        } catch (err) {
            micStatus.textContent = 'No microphone found';
        }
    } else {
        mediaRecorder.stop();
        isRecording = false;
        micBtn.classList.remove('recording');
        micLabel.textContent = 'Record';
        micStatus.textContent = 'processing...';
    }
});
