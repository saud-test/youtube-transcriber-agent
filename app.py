import os
from flask import Flask, request, jsonify
import yt_dlp
import tempfile
from pydub import AudioSegment
import requests
import time

HF_API_KEY = os.environ.get("HF_API_KEY")
HF_API_URL = "https://api-inference.huggingface.co/models/openai/whisper-large-v3"

app = Flask(__name__)

@app.route('/transcribe', methods=['POST'])
def transcribe_endpoint():
    data = request.get_json()
    if not data or 'videoId' not in data:
        return jsonify({"error": "Request body must contain 'videoId'"}), 400

    video_id = data['videoId']
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path_template = os.path.join(temp_dir, 'audio_file')
            final_audio_path = f"{audio_path_template}.mp3"
            
            ydl_opts = {
                'format': 'bestaudio/best',
                'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'mp3'}],
                'outtmpl': audio_path_template,
                'quiet': True,
                'noprogress': True,
            }

            download_success = False
            for attempt in range(3):
                try:
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([video_url])
                    download_success = True
                    print("Download successful.")
                    break
                except Exception as e:
                    print(f"Download attempt {attempt + 1} failed: {e}")
                    if attempt < 2:
                        time.sleep(5)
            
            if not download_success:
                return jsonify({"error": "Failed to download audio after multiple attempts."}), 500

            sound = AudioSegment.from_mp3(final_audio_path)
            chunk_length_ms = 120 * 1000
            chunks = [sound[i:i + chunk_length_ms] for i in range(0, len(sound), chunk_length_ms)]
            
            full_transcript = ""
            for i, chunk in enumerate(chunks):
                chunk_path = os.path.join(temp_dir, f"chunk{i}.mp3")
                chunk.export(chunk_path, format="mp3")
                
                with open(chunk_path, "rb") as f:
                    audio_data = f.read()
                
                response = requests.post(HF_API_URL, headers=headers, data=audio_data)
                if response.status_code == 200:
                    full_transcript += response.json().get('text', '') + " "
                else:
                    print(f"Error on chunk {i}: {response.text}")
                    full_transcript += "[chunk error] "
            
            return jsonify({"transcript": full_transcript.strip()})

    except Exception as e:
        return jsonify({"error": f"An internal error occurred in the main process: {str(e)}"}), 500
