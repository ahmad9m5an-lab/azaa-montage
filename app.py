import streamlit as st
import numpy as np
import wave
import subprocess
import tempfile
import os
import sys
import re
from faster_whisper import WhisperModel
import arabic_reshaper
from bidi.algorithm import get_display

BASE_DIR = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
FFMPEG_BIN = os.path.join(BASE_DIR, "ffmpeg.exe") if os.path.exists(os.path.join(BASE_DIR, "ffmpeg.exe")) else "ffmpeg"

st.set_page_config(page_title="مونتاج العزاء الحسيني Pro", layout="centered")

st.title("🏴 مونتاج العزاء الحسيني (النسخة الاحترافية)")
st.write("مضبوطة لمعالج Core i7 (دقة Full HD 1080p + ذكاء اصطناعي عالي الدقة لتفريغ الأبيات).")

uploaded_file = st.file_uploader("اختر فيديو المجلس أو اللطمية من جهازك (MP4, MOV, MKV)", type=["mp4", "mov", "mkv"])

option = st.radio(
    "اختر تصنيف المونتاج المطلوب:",
    (
        "انستقرام (ريلز 9:16 Full HD - الفيديو كامل بدون قص + فلتر سينمائي + كتابة الأبيات)",
        "يوتيوب (فيديو طويل 16:9 Full HD - اختيار ودمج أقوى الفقرات + تحسين الصوت)"
    )
)

add_captions = st.checkbox("كتابة أبيات الرادود تلقائياً على الفيديو (دقة عالية)", value=True)

def get_video_info(path):
    no_win = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    cmd = [FFMPEG_BIN, "-i", path]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", creationflags=no_win)
    output = res.stderr
    
    w, h, dur = 1920, 1080, 30.0
    dim_match = re.search(r"Video:.*?\s(\d{3,4})x(\d{3,4})", output)
    if dim_match:
        w, h = int(dim_match.group(1)), int(dim_match.group(2))
        
    dur_match = re.search(r"Duration:\s(\d+):(\d+):(\d+\.\d+)", output)
    if dur_match:
        hrs, mins, secs = float(dur_match.group(1)), float(dur_match.group(2)), float(dur_match.group(3))
        dur = hrs * 3600 + mins * 60 + secs
    return w, h, dur

def find_best_moments(audio_path, clip_duration=60, top_n=3):
    with wave.open(audio_path, 'rb') as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
        y = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if n_channels > 1:
            y = y.reshape(-1, n_channels).mean(axis=1)
    
    total_seconds = len(y) // sr
    if total_seconds <= clip_duration:
        return [(0, total_seconds)]
    
    rms = [np.sqrt(np.mean(y[i*sr:(i+1)*sr]**2)) for i in range(total_seconds)]
    window_size = int(clip_duration)
    
    scores = [np.sum(rms[i:i+window_size]) for i in range(len(rms) - window_size)]
    best_indices = np.argsort(scores)[::-1]
    
    selected = []
    for idx in best_indices:
        if all(abs(idx - s[0]) > window_size for s in selected):
            selected.append((idx, idx + window_size))
        if len(selected) == top_n:
            break
    return sorted(selected)

def format_srt_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

@st.cache_resource
def load_whisper():
    return WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)

def generate_arabic_srt(audio_file, srt_file):
    model = load_whisper()
    segments, _ = model.transcribe(audio_file, language="ar")
    with open(srt_file, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start_t = format_srt_time(seg.start)
            end_t = format_srt_time(seg.end)
            reshaped = arabic_reshaper.reshape(seg.text.strip())
            bidi_text = get_display(reshaped)
            f.write(f"{i}\n{start_t} --> {end_t}\n{bidi_text}\n\n")

if uploaded_file is not None:
    if st.button("بدء المونتاج الاحترافي 🚀"):
        with st.spinner("جاري المونتاج بدقة Full HD وتفريغ أبيات الرادود... يرجى الانتظار"):
            work_dir = tempfile.mkdtemp()
            ext = os.path.splitext(uploaded_file.name)[1] or ".mp4"
            video_path = os.path.join(work_dir, f"input_video{ext}")
            with open(video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            audio_path = os.path.join(work_dir, "temp_audio.wav")
            edited_raw = os.path.join(work_dir, "temp_edited.mp4")
            edited_audio = os.path.join(work_dir, "temp_edited.wav")
            srt_path = os.path.join(work_dir, "captions.srt")
            output_path = os.path.join(work_dir, "output_azaa.mp4")
                
            w, h, total_dur = get_video_info(video_path)
            no_win = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            
            if "انستقرام" in option:
                crop_filter = "crop=ih*(9/16):ih," if w > h else ""
                fade_out_start = max(1.0, total_dur - 1.0)
                
                # فلتر سينمائي مستقر وسريع جداً بدون zoompan
                vf_base = (
                    f"{crop_filter}scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                    f"eq=contrast=1.14:saturation=0.82:brightness=-0.03,"
                    f"fade=t=in:st=0:d=1,fade=t=out:st={fade_out_start}:d=1"
                )
                af_base = f"loudnorm,afade=t=in:st=0:d=1,afade=t=out:st={fade_out_start}:d=1"
                
                res = subprocess.run([
                    FFMPEG_BIN, "-y", "-i", video_path,
                    "-vf", vf_base, "-af", af_base,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", edited_raw
                ], capture_output=True, text=True, encoding="utf-8", errors="ignore", creationflags=no_win)
                
                if not os.path.exists(edited_raw):
                    st.error(f"تفاصيل خطأ FFmpeg:\n{res.stderr[-500:]}")
                    st.stop()
                
            else:
                subprocess.run([FFMPEG_BIN, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", audio_path], creationflags=no_win)
                moments = find_best_moments(audio_path, clip_duration=60, top_n=3)
                temp_clips = []
                for idx, (start, end) in enumerate(moments):
                    clip_name = os.path.join(work_dir, f"temp_clip_{idx}.mp4")
                    duration = end - start
                    subprocess.run([
                        FFMPEG_BIN, "-y", "-ss", str(start), "-i", video_path, "-t", str(duration),
                        "-af", "loudnorm", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", clip_name
                    ], creationflags=no_win)
                    temp_clips.append(clip_name)
                
                concat_file = os.path.join(work_dir, "concat_list.txt")
                with open(concat_file, "w", encoding="utf-8") as f:
                    for c in temp_clips:
                        safe_c = c.replace("\\", "/")
                        f.write(f"file '{safe_c}'\n")
                
                subprocess.run([FFMPEG_BIN, "-y", "-f", "concat", "-safe", "0", "-i", concat_file, "-c", "copy", edited_raw], creationflags=no_win)

            if add_captions and os.path.exists(edited_raw):
                subprocess.run([FFMPEG_BIN, "-y", "-i", edited_raw, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", edited_audio], creationflags=no_win)
                generate_arabic_srt(edited_audio, srt_path)
                
                sub_style = "FontName=Tahoma,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H95000000,BorderStyle=4,Outline=1,Shadow=0,MarginV=70"
                escaped_srt = srt_path.replace("\\", "/").replace(":", "\\:")
                res_sub = subprocess.run([
                    FFMPEG_BIN, "-y", "-i", edited_raw,
                    "-vf", f"subtitles='{escaped_srt}':force_style='{sub_style}'",
                    "-preset", "fast", "-crf", "20", "-c:a", "copy", output_path
                ], capture_output=True, text=True, encoding="utf-8", errors="ignore", creationflags=no_win)
                
                if not os.path.exists(output_path):
                    st.warning("تعذر دمج الترجمة، تم حفظ الفيديو بدون ترجمة.")
                    os.rename(edited_raw, output_path)
            elif os.path.exists(edited_raw):
                os.rename(edited_raw, output_path)
            
            if os.path.exists(output_path):
                st.success("تم الانتهاء من المونتاج الاحترافي بنجاح! 🎉")
                st.video(output_path)
                with open(output_path, "rb") as f:
                    st.download_button("حفظ الفيديو النهائي على جهازك 📥", f, file_name="azaa_montage_pro.mp4")
            else:
                st.error("حدث خطأ أثناء معالجة الفيديو.")
