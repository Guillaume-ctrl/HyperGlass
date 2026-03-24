import os
# --- CORRECTION DU CONFLIT OMP (Erreur #15) ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import speech_recognition as sr
from faster_whisper import WhisperModel
import pathlib
from queue import Queue
from threading import Thread
import io

# --- 1. CONFIGURATION MANUELLE DES DLLs ---
try:
    import nvidia.cublas.lib
    import nvidia.cudnn.lib
    cublas_dir = pathlib.Path(nvidia.cublas.lib.__file__).parent
    cudnn_dir = pathlib.Path(nvidia.cudnn.lib.__file__).parent
    os.add_dll_directory(cublas_dir)
    os.add_dll_directory(cudnn_dir)
except Exception:
    pass 

# --- CONFIGURATION ---
MIC_INDEX = 0 
MODEL_SIZE = "base"

print(f"Loading Whisper Model: {MODEL_SIZE} on NVIDIA GPU...")
model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")

recognizer = sr.Recognizer()
recognizer.energy_threshold = 300 
recognizer.dynamic_energy_threshold = True

# NEW: How much silence (in seconds) constitutes the end of a sentence.
# Decrease this (e.g., 0.5) for faster updates, increase (e.g., 1.0) for longer continuous sentences.
recognizer.pause_threshold = 0.5 

source = None
audio_queue = Queue()

def begin():
    global source
    try:
        source = sr.Microphone(device_index=MIC_INDEX)
    except Exception:
        print(f"Error: Microphone index {MIC_INDEX} not found.")
        return False

    with source:
        print(f"\n=== LISTENING ON DEVICE {MIC_INDEX} (GPU MODE) ===")
        print("Calibrating... (Silence please)")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        print("Speak now! (Ctrl+C to stop)\n")
    return True


def recordVoice(source, recognizer):
    print("🎙️ Recording thread started...")
    with source:
        while True:
            try:
                # REMOVED phrase_time_limit. It will now listen until you pause naturally.
                audio = recognizer.listen(source)
                audio_queue.put(audio)
                
            except KeyboardInterrupt:
                print("\nStopping record loop...")
                break
            except Exception as e:
                print(f"Recording Error: {e}")


def processAndDisplayText(model):
    print("⚙️ Transcription thread waiting for data...")
    
    # NEW: Keep track of the last transcribed text to give Whisper context
    previous_text = ""
    
    while True:
        audio = audio_queue.get() 
        
        try:
            wav_data = io.BytesIO(audio.get_wav_data())
            
            # NEW: Pass the previous_text as an initial_prompt to help with word boundaries
            segments, info = model.transcribe(
                wav_data, 
                beam_size=5,
                condition_on_previous_text=True,
                initial_prompt=previous_text if previous_text else None
            )
            
            text = "".join([s.text for s in segments]).strip()
                    
            if text:
                print(f"\n[RESULT]: {text}")
                # Save this text to help the next chunk
                previous_text = text 
                
        except Exception as e:
            print(f"Transcription Error: {e}")
        finally:
            audio_queue.task_done()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    if begin():
        # Using daemon=True allows the script to exit cleanly when you hit Ctrl+C
        consumer_thread = Thread(target=processAndDisplayText, args=(model,), daemon=True)
        consumer_thread.start()

        recordVoice(source, recognizer)