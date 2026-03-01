import os
import json
import threading
import tempfile
from collections import Counter

from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import whisper
from langchain_groq import ChatGroq

# ============================
# CONFIG
# ============================
MODEL_PATH = "emotion_model.h5"
ARCH_JSON = "facialemotionmodel.json"  # <--- NEW CONFIG VARIABLE
CLASS_JSON = "class_indices.json"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", None)

if GROQ_API_KEY is None:
    print("⚠ GROQ_API_KEY not set — LLM will run in fallback mode.")


# ============================
# LOAD EMOTION MODEL + LABELS
# ============================
from tensorflow.keras.models import model_from_json # Import needed for model_from_json

# 1. Load Model Architecture (from the big JSON file)
try:
    with open(ARCH_JSON, "r") as json_file:
        loaded_model_json = json_file.read()
    model = model_from_json(loaded_model_json)
    
    # 2. Load Weights (from the H5 file)
    model.load_weights(MODEL_PATH)
    print("✅ Emotion model architecture and weights loaded successfully.")

except Exception as e:
    print(f"❌ Error loading model: {e}")
    # You might want to handle this error more robustly
    raise

# 3. Load Class Labels (This part was already correct for the small JSON)
with open(CLASS_JSON, "r") as f:
    class_indices = json.load(f)

idx_to_class = {v: k for k, v in class_indices.items()}
class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

print("✅ Emotion model labels loaded:", class_names)


# ============================
# LOAD WHISPER
# ============================
try:
    whisper_model = whisper.load_model("base")
    print("✅ Whisper STT loaded")
except Exception as e:
    print("❌ Whisper load error:", e)
    whisper_model = None

# ============================
# LLM CLIENT
# ============================
llm = None
if GROQ_API_KEY:
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        temperature=0.7,
        model_name="llama-3.3-70b-versatile",
    )
    print("✅ Groq LLM initialized")

# ============================
# GLOBAL EMOTION STATE
# ============================
current_emotion = "neutral"
emotion_history = []
emotion_lock = threading.Lock()

# ============================
# VIDEO CAPTURE
# ============================
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def preprocess_face(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return None

    x, y, w, h = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)[0]
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (picture_size, picture_size))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=-1)
    face = np.expand_dims(face, axis=0)
    return face, (x, y, w, h)


def update_emotion(frame_bgr):
    global current_emotion, emotion_history

    result = preprocess_face(frame_bgr)
    if result is None:
        return frame_bgr

    face, (x, y, w, h) = result
    preds = model.predict(face, verbose=0)
    label_index = np.argmax(preds)
    emotion = class_names[label_index]

    with emotion_lock:
        current_emotion = emotion
        emotion_history.append(emotion)

    cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(frame_bgr, emotion, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return frame_bgr


def gen_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame = update_emotion(frame)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


# ============================
# AUDIO LOADING WITHOUT FFMPEG
# ============================
def load_audio_without_ffmpeg(file_path):
    """Load audio using soundfile/scipy as fallback when FFmpeg is not available"""
    try:
        import soundfile as sf
        audio, sr = sf.read(file_path)
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        
        # Resample to 16kHz if needed (Whisper expects 16kHz)
        if sr != 16000:
            from scipy import signal
            audio = signal.resample(audio, int(len(audio) * 16000 / sr))
        
        return audio.astype(np.float32)
    except ImportError:
        print("⚠️ soundfile not installed, trying pydub...")
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(file_path)
            audio = audio.set_frame_rate(16000).set_channels(1)
            samples = np.array(audio.get_array_of_samples()).astype(np.float32)
            samples = samples / (2**15)  # Normalize to [-1, 1]
            return samples
        except ImportError:
            print("❌ No audio library available. Install soundfile or pydub.")
            return None


# ============================
# WHISPER TRANSCRIPTION
# ============================
def transcribe_audio(file_path):
    if whisper_model is None:
        print("❌ Whisper model is None")
        return ""

    try:
        # Verify file exists and has content
        if not os.path.exists(file_path):
            print(f"❌ File does not exist: {file_path}")
            return ""
        
        file_size = os.path.getsize(file_path)
        print(f"📁 Transcribing file: {file_path} (size: {file_size} bytes)")
        
        if file_size == 0:
            print("❌ File is empty (0 bytes)")
            return ""
        
        # Try to load audio with FFmpeg first, fallback to alternative methods
        try:
            result = whisper_model.transcribe(file_path)
            text = (result.get("text") or "").strip()
            print(f"✅ Whisper transcription: {repr(text)}")
            return text
        except FileNotFoundError as ffmpeg_error:
            if "WinError 2" in str(ffmpeg_error):
                print("⚠️ FFmpeg not found, trying alternative audio loading...")
                
                # Load audio without FFmpeg
                audio = load_audio_without_ffmpeg(file_path)
                if audio is None:
                    print("❌ Could not load audio file")
                    return ""
                
                # Transcribe with pre-loaded audio
                result = whisper_model.transcribe(audio, fp16=False)
                text = (result.get("text") or "").strip()
                print(f"✅ Whisper transcription (no FFmpeg): {repr(text)}")
                return text
            else:
                raise
                
    except Exception as e:
        print(f"❌ Whisper error: {e}")
        import traceback
        traceback.print_exc()
        return ""


# ============================
# FLASK APP
# ============================
app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/current_emotion")
def get_current_emotion():
    with emotion_lock:
        ce = current_emotion
    return jsonify({"emotion": ce})


@app.route("/chat", methods=["POST"])
def chat():
    global current_emotion

    user_text = (request.form.get("text") or "").strip()
    incoming_emotion = (request.form.get("emotion") or "").strip()

    audio_file = request.files.get("audio")
    transcribed_text = ""
    
    if audio_file:
        try:
            # Read the file content first to check if it's valid
            file_content = audio_file.read()
            print(f"📥 Received audio file: {audio_file.filename}, size={len(file_content)} bytes")
            
            if len(file_content) == 0:
                print("❌ Audio file is empty!")
            else:
                # Create a temporary file with proper extension
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                    tmp_path = tmp_file.name
                    tmp_file.write(file_content)
                    print(f"💾 Saved to temporary file: {tmp_path}")
                
                # Verify the file was written correctly
                if os.path.exists(tmp_path):
                    actual_size = os.path.getsize(tmp_path)
                    print(f"✅ Verified file exists: {tmp_path} ({actual_size} bytes)")
                    
                    # Transcribe
                    transcribed_text = transcribe_audio(tmp_path)
                    
                    # Clean up
                    try:
                        os.remove(tmp_path)
                        print(f"🗑️ Cleaned up temporary file: {tmp_path}")
                    except Exception as e:
                        print(f"⚠️ Could not delete temp file: {e}")
                else:
                    print(f"❌ Temporary file was not created: {tmp_path}")
                    
        except Exception as e:
            print(f"❌ Error processing audio file: {e}")
            import traceback
            traceback.print_exc()

    full_user_input = user_text
    if transcribed_text:
        full_user_input = (user_text + " | Audio: " + transcribed_text).strip()
        print(f"💬 Full user input: {full_user_input}")

    if not full_user_input and audio_file:
        full_user_input = "[User sent a voice message but transcription was unclear.]"

    if not full_user_input:
        return jsonify({"reply": "I didn't receive any valid text or audio."})

    with emotion_lock:
        ce = incoming_emotion or current_emotion
        emo_counts = Counter(emotion_history)

    if llm is None:
        reply = (
            f"You said: '{full_user_input}'. "
            f"Detected emotion: {ce}. Offline mode active."
        )
        return jsonify({"reply": reply})

    prompt = f"""
You are Antar Maitri, an empathetic emotional wellness assistant.

User said:
"{full_user_input}"

Detected emotion: {ce}
Recent emotion history: {dict(emo_counts)}

Respond warmly in 3-5 sentences and ask a follow-up question.
"""

    try:
        ai_msg = llm.invoke(prompt).content.strip()
    except Exception as e:
        print("❌ LLM error:", e)
        ai_msg = "I'm having some trouble generating a response right now, but I'm here with you."

    return jsonify({"reply": ai_msg})


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=True)
    finally:
        cap.release()