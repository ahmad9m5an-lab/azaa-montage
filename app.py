import streamlit as st
import numpy as np
from scipy.io import wavfile
import subprocess
import tempfile
import os
import json
from faster_whisper import WhisperModel
import arabic_reshaper
from bidi.algorithm import get_display

st.set_page_config(page_title="مونتاج العزاء الحسيني AI", layout="centered")

st.title("🏴 مونتاج العزاء الحسيني الذكي")
st.write("تطبيق مخصص لمونتاج المجالس واللطميات الحسينية لليوتيوب والانستقرام مع تفريغ الأبيات تلقائياً.")

local_videos = [f for f in os.listdir(".") if f.lower().endswith((".mp4", ".mov", ".mkv")) and f != "output_azaa.mp4"]

input_method = st.radio("طريقة إدخال الفيديو:", ("اختيار فيديو من مجلد المشروع (يدعم الأحجام الكبيرة)", "رفع فيديو صغير من الجهاز (أقل من 15MB)"))

video_path = None

if "مجلد المشروع" in input_method:
    st.info("💡 لرفع فيديو: اضغط بالزر الأيمن في قائمة الملفات اليسرى داخل Codespaces واختر Upload.")
    if st.button("تحديث قائمة الفيديوهات 🔄"):
        st.rerun()
    if local_videos:
        selected_video = st.selectbox("اختر الفيديو:", local_videos)
        video_path = selected_video
    else:
        st.warning("لا توجد فيديوهات في المجلد حالياً.")
else:
    uploaded_file = st.file_uploader("اختر ملف الفيديو", type=["mp4", "mov", "mkv"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        video_path = tfile.name

option = st.radio(
    "اختر تصنيف المونتاج المطلوب:",
    (
        "انستقرام (ريلز 9:16 - الفيديو كامل بدون قص + زووم سينمائي + كتابة الأبيات)",
        "يوتيوب (فيديو طويل 16:9 - اختيار ودمج أقوى الفقرات + تحسين الصوت)"
    )
)

add_captions = st.checkbox("كتابة أبيات الرادود تلقائياً على الفيديو (AI Captions)", value=True)

def get_video_info(path):
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(res.stdout)
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            return int(s["width"]), int(s["height"]), float(s.get("duration", 0))
    return 1920, 1080, 0

def find_best_moments(audio_path, clip_duration=60, top_n=3):
    sr, y = wavfile.read(audio_path)
    if len(y.shape) > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    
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
    return WhisperModel("small", device="cpu", compute_type="int8")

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

if video_path is not None:
    if st.button("بدء المونتاج التلقائي 🚀"):
        with st.spinner("جاري تنفيذ المونتاج، تحسين الصوت، وتفريغ كلام الرادود... يرجى الانتظار"):
            audio_path = "temp_audio.wav"
            edited_raw = "temp_edited.mp4"
            edited_audio = "temp_edited.wav"
            srt_path = "captions.srt"
            output_path = "output_azaa.mp4"
            
            for f in [output_path, edited_raw, edited_audio, srt_path, audio_path]:
                if os.path.exists(f):
                    os.remove(f)
                
            w, h, total_dur = get_video_info(video_path)
            
            if "انستقرام" in option:
                # إبقاء الفيديو كاملاً بدون قص المدة
                crop_filter = "crop=ih*(9/16):ih," if w > h else ""
                fade_out_start = max(1.0, total_dur - 1.0)
                
                # حركة زووم سينمائية بطيئة + فلتر لوني داكن + دخول وخروج ناعم
                vf_base = (
                    f"{crop_filter}scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                    f"zoompan=z='min(zoom+0.0005,1.12)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
                    f"eq=contrast=1.14:saturation=0.82:brightness=-0.03,"
                    f"fade=t=in:st=0:d=1,fade=t=out:st={fade_out_start}:d=1"
                )
                af_base = f"loudnorm,afade=t=in:st=0:d=1,afade=t=out:st={fade_out_start}:d=1"
                
                subprocess.run([
                    "ffmpeg", "-y", "-i", video_path,
                    "-vf", vf_base, "-af", af_base,
                    "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", edited_raw
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                
            else:
                # يوتيوب: استخراج الصوت وتحليل أقوى 3 فقرات ودمجها
                subprocess.run(["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", audio_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                moments = find_best_moments(audio_path, clip_duration=60, top_n=3)
                temp_clips = []
                for idx, (start, end) in enumerate(moments):
                    clip_name = f"temp_clip_{idx}.mp4"
                    duration = end - start
                    subprocess.run([
                        "ffmpeg", "-y", "-ss", str(start), "-i", video_path, "-t", str(duration),
                        "-af", "loudnorm", "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", clip_name
                    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    temp_clips.append(clip_name)
                
                with open("concat_list.txt", "w") as f:
                    for c in temp_clips:
                        f.write(f"file '{c}'\n")
                
                subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat_list.txt", "-c", "copy", edited_raw], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for c in temp_clips:
                    os.remove(c)

            # إضافة كلمات الرادود باللغة العربية
            if add_captions and os.path.exists(edited_raw):
                subprocess.run(["ffmpeg", "-y", "-i", edited_raw, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", edited_audio], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                generate_arabic_srt(edited_audio, srt_path)
                
                sub_style = "FontName=Noto Sans Arabic,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H90000000,BorderStyle=4,Outline=1,Shadow=0,MarginV=65"
                subprocess.run([
                    "ffmpeg", "-y", "-i", edited_raw,
                    "-vf", f"subtitles={srt_path}:force_style='{sub_style}'",
                    "-c:a", "copy", output_path
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif os.path.exists(edited_raw):
                os.rename(edited_raw, output_path)
            
            for temp_f in [audio_path, edited_raw, edited_audio]:
                if os.path.exists(temp_f):
                    os.remove(temp_f)
            
            if os.path.exists(output_path):
                st.success("تم الانتهاء من المونتاج بنجاح! 🎉")
                st.video(output_path)
                with open(output_path, "rb") as f:
                    st.download_button("تحميل الفيديو النهائي 📥", f, file_name="azaa_montage.mp4")
            else:
                st.error("حدث خطأ أثناء معالجة الفيديو.")
