import streamlit as st
import librosa
import numpy as np
from moviepy.editor import VideoFileClip, concatenate_videoclips
import tempfile
import os

st.set_page_config(page_title="مونتاج العزاء الحسيني AI", layout="centered")

st.title("🏴 مونتاج العزاء الحسيني الذكي")
st.write("ارفع مقطع المجلس أو القصيدة الطويل، وسيقوم النظام باختيار أقوى اللحظات ومونتاجها تلقائياً.")

uploaded_file = st.file_uploader("اختر ملف الفيديو (MP4, MOV)", type=["mp4", "mov", "mkv"])

option = st.radio(
    "اختر نوع المونتاج المطلوب:",
    ("يوتيوب (فيديو طويل 16:9 - تنظيف ودمج المقاطع القوية)", "انستقرام (ريلز قصير 9:16 - أقوى 45 ثانية)")
)

def find_best_moments(audio_path, clip_duration=45, top_n=1):
    y, sr = librosa.load(audio_path, sr=22050)
    hop_length = sr  # تحليل كل ثانية
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    
    window_size = int(clip_duration)
    if len(rms) <= window_size:
        return [(0, len(rms))]
    
    # حساب أعلى طاقة صوتية (اللطم والتفاعل والذروة)
    scores = [np.sum(rms[i:i+window_size]) for i in range(len(rms) - window_size)]
    best_indices = np.argsort(scores)[::-1]
    
    selected = []
    for idx in best_indices:
        if all(abs(idx - s[0]) > window_size for s in selected):
            selected.append((idx, idx + window_size))
        if len(selected) == top_n:
            break
    return sorted(selected)

if uploaded_file is not None:
    if st.button("بدء المونتاج التلقائي 🚀"):
        with st.spinner("جاري تحليل الصوت واكتشاف ذروة القصيدة واللطم... قد يستغرق هذا بضع دقائق"):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            
            video = VideoFileClip(video_path)
            audio_path = video_path + ".wav"
            video.audio.write_audiofile(audio_path, verbose=False, logger=None)
            
            output_path = "output_azaa.mp4"
            
            if "انستقرام" in option:
                # استخراج أقوى 45 ثانية وقصها عمودياً 9:16
                moments = find_best_moments(audio_path, clip_duration=45, top_n=1)
                start, end = moments[0]
                subclip = video.subclip(start, min(end, video.duration))
                
                # تحويل الأبعاد إلى عمودي 9:16 مع التركيز على المنتصف
                w, h = subclip.size
                target_w = int(h * 9 / 16)
                x_center = w / 2
                cropped = subclip.crop(x1=x_center - target_w/2, x2=x_center + target_w/2)
                cropped.write_videofile(output_path, codec="libx264", audio_codec="aac", verbose=False, logger=None)
                
            else:
                # استخراج أفضل 3 مقاطع (كل مقطع 60 ثانية) ودمجها لليوتيوب
                moments = find_best_moments(audio_path, clip_duration=60, top_n=3)
                clips = [video.subclip(s, min(e, video.duration)) for s, e in moments]
                final_clip = concatenate_videoclips(clips, method="compose")
                final_clip.write_videofile(output_path, codec="libx264", audio_codec="aac", verbose=False, logger=None)
            
            st.success("تم الانتهاء من المونتاج بنجاح!")
            st.video(output_path)
            
            with open(output_path, "rb") as f:
                st.download_button("تحميل الفيديو النهائي 📥", f, file_name="azaa_montage.mp4")
