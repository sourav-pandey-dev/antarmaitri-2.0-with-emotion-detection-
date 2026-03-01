/* ===================== DOM ELEMENTS ===================== */
const logDiv = document.getElementById("log");
const emotionLabel = document.getElementById("emotion-label");
const micBtn = document.getElementById("mic-btn");
const micLabel = document.getElementById("mic-label");
const sendBtn = document.getElementById("send-btn");
const textBox = document.getElementById("text");
const voiceSelect = document.getElementById("voice-select");

/* ===================== EMOTION STABILIZER ===================== */
let emotionBuffer = [];
const WINDOW = 20;
let stableEmotion = "neutral";

/* ===================== SPEECH ===================== */
let mediaRecorder = null;
let audioChunks = [];
let isRecording = false;

/* Silence auto-stop */
let silenceTimer = null;
const SILENCE_MS = 1100;

/* ===================== TTS ===================== */
let voices = [];
let currentUtterance = null;

function loadVoices() {
    voices = speechSynthesis.getVoices();
    voiceSelect.innerHTML = "";

    voices.forEach(v => {
        let o = document.createElement("option");
        o.value = v.name;
        o.textContent = v.name;
        voiceSelect.appendChild(o);
    });
}
speechSynthesis.onvoiceschanged = loadVoices;

/* ===================== CHAT UI ===================== */
function addMessage(role, text) {
    const div = document.createElement("div");
    div.textContent = (role === "user" ? "You: " : "Antar Maitri: ") + text;
    logDiv.appendChild(div);
    logDiv.scrollTop = logDiv.scrollHeight;
}

/* ===================== POLL EMOTION ===================== */
async function pollEmotion() {
    try {
        const res = await fetch("/current_emotion");
        const data = await res.json();

        emotionBuffer.push(data.emotion);

        if (emotionBuffer.length > WINDOW) emotionBuffer.shift();

        const mode = getMode(emotionBuffer);
        stableEmotion = mode;
        emotionLabel.textContent = stableEmotion;

    } catch {}
    setTimeout(pollEmotion, 1200);
}
pollEmotion();

function getMode(arr) {
    let freq = {};
    arr.forEach(e => freq[e] = (freq[e] || 0) + 1);
    return Object.keys(freq).reduce((a,b) => freq[a] > freq[b] ? a : b);
}

/* ===================== SEND TEXT ===================== */
sendBtn.onclick = async () => {
    const text = textBox.value.trim();
    if (!text) return;

    addMessage("user", text);
    textBox.value = "";

    const fd = new FormData();
    fd.append("text", text);
    fd.append("emotion", stableEmotion);

    const res = await fetch("/chat", { method:"POST", body: fd });
    const data = await res.json();

    addMessage("bot", data.reply);
    speak(data.reply);
};

/* ===================== SPEAK (TTS) ===================== */
function speak(text) {
    speechSynthesis.cancel();
    let u = new SpeechSynthesisUtterance(text);

    let selected = voices.find(v => v.name === voiceSelect.value);
    if (selected) u.voice = selected;

    currentUtterance = u;
    speechSynthesis.speak(u);
}

/* ===================== MIC HANDLING ===================== */
micBtn.onclick = async () => {
    if (!isRecording) startRecording();
    else stopRecording();
};

async function startRecording() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio:true });
    audioChunks = [];

    mediaRecorder = new MediaRecorder(stream, { mimeType:"audio/webm" });

    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);

    mediaRecorder.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        let blob = new Blob(audioChunks, { type:"audio/webm" });

        let wav = await convertToWav(blob);

        addMessage("user", "[voice]");
        const fd = new FormData();
        fd.append("audio", wav, "voice.wav");
        fd.append("emotion", stableEmotion);

        const res = await fetch("/chat", { method:"POST", body:fd });
        const data = await res.json();

        addMessage("bot", data.reply);
        speak(data.reply);
    };

    mediaRecorder.start(150);

    isRecording = true;
    micBtn.classList.add("recording");
    micLabel.textContent = "Listening… tap to stop";

    speak("I'm listening, take your time.");

    restartSilenceTimer();
}

function stopRecording() {
    isRecording = false;
    micBtn.classList.remove("recording");
    micLabel.textContent = "Tap to talk";
    if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
    }
}

/* Silence-based auto stop */
function restartSilenceTimer() {
    if (silenceTimer) clearTimeout(silenceTimer);
    silenceTimer = setTimeout(() => {
        if (isRecording) stopRecording();
    }, SILENCE_MS);
}

/* ===================== WAV CONVERSION ===================== */
async function convertToWav(blob) {
    const audioCtx = new AudioContext({ sampleRate:16000 });
    const buffer = await blob.arrayBuffer();
    const decoded = await audioCtx.decodeAudioData(buffer);

    const offline = new OfflineAudioContext({
        numberOfChannels:1,
        length:decoded.length,
        sampleRate:16000
    });

    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start();

    const rendered = await offline.startRendering();
    return new Blob([audioBufferToWav(rendered)], { type:"audio/wav" });
}

function audioBufferToWav(buffer) {
    const samples = buffer.getChannelData(0);
    const out = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(out);

    function writeStr(o, s){ for(let i=0;i<s.length;i++) view.setUint8(o+i, s.charCodeAt(i)); }

    writeStr(0,"RIFF");
    view.setUint32(4, 36 + samples.length*2, true);
    writeStr(8,"WAVE");
    writeStr(12,"fmt ");
    view.setUint32(16,16,true);
    view.setUint16(20,1,true);
    view.setUint16(22,1,true);
    view.setUint32(24,16000,true);
    view.setUint32(28,16000*2,true);
    view.setUint16(32,2,true);
    view.setUint16(34,16,true);
    writeStr(36,"data");
    view.setUint32(40,samples.length*2,true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset+=2) {
        let s = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }

    return out;
}

/* ===================== INITIAL BOT GREETING ===================== */
setTimeout(() => {
    const msg = "Hi, I’m Antar Maitri. I'm here, and I can already sense your emotional tone. Speak when you're ready.";
    addMessage("bot", msg);
    speak(msg);
}, 700);
