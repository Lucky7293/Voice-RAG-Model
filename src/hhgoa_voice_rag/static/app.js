const chatHistory = document.getElementById('chat-history');
const micBtn = document.getElementById('mic-btn');
const textInput = document.getElementById('text-input');
const sendBtn = document.getElementById('send-btn');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');

let mediaRecorder;
let audioChunks = [];
let isRecording = false;

// Helpers
function scrollToBottom() {
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

function appendMessage(role, text, context = null, latencyInfo = null) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}-message`;
    
    let innerHTML = `<div class="message-content">${text}</div>`;
    
    if (context) {
        innerHTML += `<div class="hit-context">${context}</div>`;
    }
    if (latencyInfo) {
        innerHTML = `<div class="latency-badge">${latencyInfo}</div>` + innerHTML;
    }
    
    msgDiv.innerHTML = innerHTML;
    chatHistory.appendChild(msgDiv);
    scrollToBottom();
}

function setStatus(state) {
    statusDot.className = 'status-dot';
    if (state === 'recording') {
        statusDot.classList.add('recording');
        statusText.innerText = 'Listening...';
        micBtn.classList.add('recording');
    } else if (state === 'processing') {
        statusDot.classList.add('processing');
        statusText.innerText = 'Processing...';
        micBtn.classList.remove('recording');
    } else {
        statusText.innerText = 'Ready';
        micBtn.classList.remove('recording');
    }
}

// Network Calls
async function sendTextRequest(query) {
    appendMessage('user', query);
    setStatus('processing');
    
    try {
        const response = await fetch('/ask_text', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query })
        });
        const data = await response.json();
        handleResponseData(data);
    } catch (e) {
        appendMessage('system', `Error connecting to backend: ${e.message}`);
    } finally {
        setStatus('ready');
    }
}

async function sendVoiceRequest(audioBlob) {
    appendMessage('user', '🎙️ (Voice Message)');
    setStatus('processing');
    
    const formData = new FormData();
    formData.append('file', audioBlob, 'audio.wav');
    
    try {
        const response = await fetch('/ask_voice', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();
        // Update the user message to show what they actually said
        const lastUserMsg = document.querySelector('.user-message:last-child .message-content');
        if (lastUserMsg) {
            lastUserMsg.innerText = data.query || '(unintelligible audio)';
        }
        handleResponseData(data);
    } catch (e) {
        appendMessage('system', `Error connecting to backend: ${e.message}`);
    } finally {
        setStatus('ready');
    }
}

function handleResponseData(data) {
    let latencyInfo = `Pipeline: ${data.total_latency_ms.toFixed(1)}ms`;
    if (data.timings_ms && data.timings_ms.t3_retrieval) {
        latencyInfo += ` | Retrieval: ${data.timings_ms.t3_retrieval.toFixed(1)}ms`;
    }
    
    if (!data.allowed) {
        appendMessage('system', `❌ Blocked: ${data.reason}\n\n${data.answer}`, null, latencyInfo);
        return;
    }
    
    let contextStr = null;
    if (data.hits && data.hits.length > 0) {
        contextStr = `<strong>Source Context:</strong><br>${data.hits[0].parent_id} (Score: ${data.hits[0].score.toFixed(2)})`;
    }
    
    appendMessage('ai', data.answer, contextStr, latencyInfo);
}

// Events
sendBtn.addEventListener('click', () => {
    const text = textInput.value.trim();
    if (text) {
        textInput.value = '';
        sendTextRequest(text);
    }
});

textInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        sendBtn.click();
    }
});

micBtn.addEventListener('click', async () => {
    if (!isRecording) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(stream);
            
            mediaRecorder.ondataavailable = (event) => {
                if (event.data.size > 0) {
                    audioChunks.push(event.data);
                }
            };
            
            mediaRecorder.onstop = () => {
                const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
                sendVoiceRequest(audioBlob);
                audioChunks = [];
                stream.getTracks().forEach(track => track.stop());
            };
            
            audioChunks = [];
            mediaRecorder.start();
            isRecording = true;
            setStatus('recording');
        } catch (err) {
            alert('Microphone access is required for Voice RAG.');
            console.error(err);
        }
    } else {
        mediaRecorder.stop();
        isRecording = false;
        setStatus('processing');
    }
});
