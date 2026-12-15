import os
import sys

# ==============================================================================
# 【最優先】PyInstaller実行環境時の OpenCV haarcascades パス強制上書き
# （DeepFace や cv2 の本格的な読み込みより前に実行する必要があります）
# ==============================================================================
if getattr(sys, 'frozen', False):
    base_dir = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    
    # 展開先の cv2/data 絶対パスを作成
    cv2_data_dir = os.path.join(base_dir, 'cv2', 'data') + os.sep
    
    # C++コア層とPythonモジュールの両方にカスケードパスを適用
    os.environ['OPENCV_HAAR_CASCADES'] = cv2_data_dir
    try:
        import cv2
        cv2.data.haarcascades = cv2_data_dir
    except Exception:
        pass

    # DeepFace のホームディレクトリ設定
    bundled_deepface = os.path.join(base_dir, '.deepface')
    if os.path.exists(bundled_deepface):
        os.environ['DEEPFACE_HOME'] = base_dir
    else:
        os.environ['DEEPFACE_HOME'] = os.path.expanduser('~')

import cv2
import io
import csv
import datetime
import numpy as np
import traceback

class NullBuffer(io.BytesIO):
    def write(self, b): return len(b)

class NullStream(io.StringIO):
    def __init__(self):
        super().__init__()
        self.buffer = NullBuffer()
    def write(self, s): return len(s)
    def flush(self): pass

if sys.stdout is None or not hasattr(sys.stdout, 'buffer'):
    sys.stdout = NullStream()
if sys.stderr is None or not hasattr(sys.stderr, 'buffer'):
    sys.stderr = NullStream()

import tkinter as tk
from tkinter import simpledialog, messagebox

from collections import deque
from PIL import Image, ImageDraw, ImageFont
from deepface import DeepFace

from text_analyzer import TextAnalyzer
from audio_recognizer import AudioRecognizer

MIC_ID = 1
# detector_backend を opencv に変更（PyInstallerで最もトラブルが少ない）
DETECTOR_BACKEND = 'ssd'
LOG_FILE = "log_history.csv"

COLORS = {
    "Joy": (0, 215, 255),       
    "Sadness": (255, 120, 160), 
    "Anger": (80, 80, 255),     
    "Fear": (200, 100, 200),    
    "Neutral": (180, 190, 200), 
    "Accent": (255, 190, 0),    
    "BgCard": (35, 38, 45),     
    "BgMain": (18, 20, 25)      
}

EMOTION_JP = {
    "Joy": "喜び", "Sadness": "悲しみ", "Anger": "怒り", "Fear": "恐れ", "Neutral": "普通"
}

MODE_NAMES = {
    "presentation": "プレゼン（聴衆）", 
    "interview": "面接（採用担当）", 
    "casual": "雑談（友人）",
    "custom": "カスタム（自作プロンプト）"
}

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def show_config_dialog():
    config = {
        "api_key": None, 
        "model_name": "gemini/gemini-3.5-flash-lite", 
        "custom_prompt": ""
    }

    root = tk.Tk()
    root.title("AI Dashboard Settings (LiteLLM Supported)")
    root.geometry("480x380")
    root.resizable(False, False)
    root.eval('tk::PlaceWindow . center')

    tk.Label(root, text="AI Dashboard Configuration", font=("Helvetica", 14, "bold")).pack(pady=10)

    frame_model = tk.Frame(root)
    frame_model.pack(fill="x", padx=20, pady=4)
    tk.Label(frame_model, text="Model Name:", width=14, anchor="w").pack(side="left")
    entry_model = tk.Entry(frame_model)
    entry_model.insert(0, "gemini/gemini-2.0-flash")
    entry_model.pack(side="right", expand=True, fill="x")

    frame_key = tk.Frame(root)
    frame_key.pack(fill="x", padx=20, pady=4)
    tk.Label(frame_key, text="API Key:", width=14, anchor="w").pack(side="left")
    entry_key = tk.Entry(frame_key, show="*")
    entry_key.pack(side="right", expand=True, fill="x")

    frame_prompt = tk.Frame(root)
    frame_prompt.pack(fill="x", padx=20, pady=6)
    tk.Label(frame_prompt, text="Custom Prompt (Optional):", anchor="w").pack(anchor="w")
    txt_prompt = tk.Text(frame_prompt, height=4, font=("Consolas", 9))
    txt_prompt.insert("1.0", "あなたは対話コミュニケーションと心理状態分析のプロフェッショナルです。文脈（ビジネス・日常会話・相談など）を問わず、発言内容と言動のニュアンスを客観的に分析し、発言者の「真の状況の安定度・余裕度（＝客観的に見て本当に大丈夫な状態か）」を評価してください。")
    txt_prompt.pack(fill="x", pady=2)

    def on_submit():
        config["model_name"] = entry_model.get().strip()
        config["api_key"] = entry_key.get().strip()
        config["custom_prompt"] = txt_prompt.get("1.0", tk.END).strip()
        root.destroy()

    def on_skip():
        config["api_key"] = None
        root.destroy()

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)

    btn_ok = tk.Button(btn_frame, text="設定して起動", command=on_submit, width=14, bg="#4CAF50", fg="white")
    btn_ok.pack(side="left", padx=10)

    btn_skip = tk.Button(btn_frame, text="スキップ(AIなし)", command=on_skip, width=14)
    btn_skip.pack(side="right", padx=10)

    root.mainloop()
    return config

def draw_japanese_text(img, text, position, font_size=18, color=(255, 255, 255)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    font = None
    font_paths = ["meiryo.ttc", "msgothic.ttc", "YuGothM.ttc", "hiragino.otf"]
    for path in font_paths:
        try:
            font = ImageFont.truetype(path, font_size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
        
    rgb_color = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=rgb_color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def draw_card(img, pt1, pt2, color, border_color=None):
    cv2.rectangle(img, pt1, pt2, color, -1)
    if border_color:
        cv2.rectangle(img, pt1, pt2, border_color, 1, cv2.LINE_AA)

def init_log_file():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode='w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(["日時", "モード", "認識テキスト", "発話スコア", "AIアドバイス", "総合感情", "喜び", "悲しみ", "怒り", "恐れ", "普通"])

def save_log(mode, text, score, advice, dominant_emo, total_scores):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, mode='a', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            now, MODE_NAMES.get(mode, mode), text, score, advice, EMOTION_JP[dominant_emo],
            total_scores.get("Joy", 0), total_scores.get("Sadness", 0),
            total_scores.get("Anger", 0), total_scores.get("Fear", 0), total_scores.get("Neutral", 0)
        ])

def main():
    config = show_config_dialog()
    api_key = config["api_key"]
    model_name = config["model_name"]
    custom_prompt = config["custom_prompt"]

    print(f"ダッシュボードを起動中... (LiteLLMモデル: {model_name} / API使用: {bool(api_key)})")
    init_log_file()

    initial_mode = "custom" if custom_prompt else "presentation"

    text_analyzer = TextAnalyzer(
        api_key=api_key, 
        model_name=model_name, 
        custom_prompt=custom_prompt,
        mode=initial_mode
    )
    
    audio_recognizer = AudioRecognizer(
        mic_id=MIC_ID, 
        model_size="small", 
        text_analyzer=text_analyzer
    )

    def on_speech_detected(recognized_text):
        print(f"【リアルタイム文字起こし】: {recognized_text}")

    audio_recognizer.start_speech_to_text(on_speech_detected)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("カメラを開けませんでした。")
        return

    score_history = deque(maxlen=5)
    last_region = None

    window_name = "Emotion AI Analytics Dashboard"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    # 初回呼び出しエラーログの重複出力を防ぐフラグ
    deepface_error_printed = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w, _ = frame.shape
        panel_w = 400
        bottom_h = 100
        
        canvas = cv2.copyMakeBorder(frame, 0, bottom_h, 0, panel_w, cv2.BORDER_CONSTANT, value=COLORS["BgMain"])
        
        current_face_scores = None
        try:
            results = DeepFace.analyze(
                img_path=frame, 
                actions=['emotion'], 
                detector_backend=DETECTOR_BACKEND, 
                enforce_detection=False, 
                silent=True
            )
            if results and len(results) > 0:
                res = results[0]
                reg = res.get('region', {})
                frame_h, frame_w = frame.shape[:2]

                w_box = reg.get('w', 0)
                h_box = reg.get('h', 0)

                # 画面全体(0,0,w,h) または 極小領域を除外
                is_full_frame = (reg.get('x', 0) == 0 and reg.get('y', 0) == 0 and w_box >= frame_w - 20)
                is_valid_size = (w_box > 50 and h_box > 50)  # 少し大きめ（50px以上）に制限

                # 人間の顔らしいアスペクト比（極端に細長い四角形を除外）
                aspect_ratio = h_box / float(w_box) if w_box > 0 else 0
                is_face_shape = 0.6 < aspect_ratio < 2.0

                if not is_full_frame and is_valid_size and is_face_shape:
                    emo = res.get('emotion', {})
                    if emo:
                        current_face_scores = {
                            "Joy": emo.get('happy', 0) / 100.0, 
                            "Sadness": emo.get('sad', 0) / 100.0,
                            "Anger": emo.get('angry', 0) / 100.0, 
                            "Fear": emo.get('fear', 0) / 100.0, 
                            "Neutral": emo.get('neutral', 0) / 100.0
                        }
                        last_region = reg
        except Exception as e:
            pass

        if current_face_scores:
            score_history.append(current_face_scores)
        
        face_scores = {"Joy": 0, "Sadness": 0, "Anger": 0, "Fear": 0, "Neutral": 1.0}
        if len(score_history) > 0:
            for key in face_scores:
                face_scores[key] = round(sum(s[key] for s in score_history) / len(score_history), 3)

        if last_region and len(score_history) > 0:
            reg = last_region
            cv2.rectangle(canvas, (reg['x'], reg['y']), (reg['x']+reg['w'], reg['y']+reg['h']), COLORS["Accent"], 2, cv2.LINE_AA)

        txt_scores = text_analyzer.last_res
        txt_only_scores = text_analyzer.text_only_res
        vol_score = audio_recognizer.volume_score
        current_text = text_analyzer.last_text

        total_scores = {}
        dominant_emo = "Neutral"
        max_s = -1

        for emo in ["Joy", "Sadness", "Anger", "Fear"]:
            base = face_scores[emo] * 0.6 + txt_scores[emo] * 0.4
            boosted = base * (1.0 + vol_score * 0.5)
            total_scores[emo] = min(1.0, round(boosted, 3))
            if total_scores[emo] > max_s:
                max_s = total_scores[emo]
                dominant_emo = emo
        
        total_scores["Neutral"] = round(face_scores["Neutral"] * 0.6 + txt_scores["Neutral"] * 0.4, 3)
        if total_scores["Neutral"] > max_s:
            dominant_emo = "Neutral"

        if text_analyzer.has_new_log:
            save_log(
                text_analyzer.current_mode, text_analyzer.last_text,
                text_analyzer.score, text_analyzer.advice, dominant_emo, total_scores
            )
            text_analyzer.has_new_log = False

        px = w + 15
        py = 15

        draw_card(canvas, (px, py), (px + 370, py + 55), COLORS["BgCard"], COLORS["Accent"])
        canvas = draw_japanese_text(canvas, f"TARGET: {MODE_NAMES.get(text_analyzer.current_mode, '')}", (px + 12, py + 8), font_size=15, color=COLORS["Accent"])
        canvas = draw_japanese_text(canvas, "[1]プレゼン [2]面接 [3]雑談 [4]カスタム", (px + 12, py + 32), font_size=11, color=(160, 170, 180))

        g_py = py + 68
        draw_card(canvas, (px, g_py), (px + 370, g_py + 85), COLORS["BgCard"])
        canvas = draw_japanese_text(canvas, "TOTAL EMOTION", (px + 15, g_py + 10), font_size=12, color=(140, 150, 160))
        canvas = draw_japanese_text(canvas, EMOTION_JP[dominant_emo], (px + 15, g_py + 30), font_size=32, color=COLORS[dominant_emo])
        
        canvas = draw_japanese_text(canvas, "熱量 (AUDIO)", (px + 180, g_py + 10), font_size=12, color=(140, 150, 160))
        cv2.rectangle(canvas, (px + 180, g_py + 42), (px + 180 + 140, g_py + 58), (50, 55, 65), -1)
        v_w = int(140 * vol_score)
        if v_w > 0:
            cv2.rectangle(canvas, (px + 180, g_py + 42), (px + 180 + v_w, g_py + 58), COLORS["Joy"], -1)
        canvas = draw_japanese_text(canvas, f"{int(vol_score*100)}%", (px + 330, g_py + 40), font_size=12, color=(255, 255, 255))

        d_py = g_py + 98
        draw_card(canvas, (px, d_py), (px + 370, d_py + 210), COLORS["BgCard"])
        canvas = draw_japanese_text(canvas, "EMOTION BREAKDOWN (Face / Total / Text)", (px + 15, d_py + 8), font_size=12, color=(140, 150, 160))
        
        for i, emo in enumerate(["Joy", "Sadness", "Anger", "Fear", "Neutral"]):
            y = d_py + 32 + i * 35
            color = COLORS[emo]
            
            canvas = draw_japanese_text(canvas, EMOTION_JP[emo], (px + 15, y), font_size=14, color=(220, 225, 230))
            
            gx = px + 75
            gw = 210
            cv2.rectangle(canvas, (gx, y + 2), (gx + gw, y + 18), (50, 55, 65), -1)
            
            f_w = int(gw * face_scores[emo])
            if f_w > 0: cv2.rectangle(canvas, (gx, y + 3), (gx + f_w, y + 6), color, -1)

            t_w = int(gw * total_scores[emo])
            if t_w > 0: cv2.rectangle(canvas, (gx, y + 8), (gx + t_w, y + 13), color, -1)

            x_w = int(gw * txt_only_scores[emo])
            if x_w > 0: cv2.rectangle(canvas, (gx, y + 15), (gx + x_w, y + 17), COLORS["Accent"], -1)

            canvas = draw_japanese_text(canvas, f"{int(total_scores[emo]*100)}%", (gx + gw + 8, y + 1), font_size=12, color=(200, 210, 220))

        draw_card(canvas, (10, h + 10), (w + panel_w - 10, h + bottom_h - 10), COLORS["BgCard"])

        display_txt = current_text if len(current_text) < 32 else current_text[:30] + "..."
        canvas = draw_japanese_text(canvas, f"発話内容: {display_txt}", (25, h + 20), font_size=15, color=(255, 255, 255))
        
        score_color = (0, 230, 120) if text_analyzer.score >= 70 else (0, 180, 255)
        canvas = draw_japanese_text(canvas, f"スコア: {text_analyzer.score}点", (w + 15, h + 20), font_size=16, color=score_color)

        canvas = draw_japanese_text(canvas, f"AI Feedback: {text_analyzer.advice}", (25, h + 52), font_size=15, color=COLORS["Accent"])

        if text_analyzer.is_processing:
            canvas = draw_japanese_text(canvas, "AI Analyzing...", (w - 100, h + 20), font_size=13, color=COLORS["Joy"])

        cv2.imshow(window_name, canvas)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            text_analyzer.set_mode("presentation")
        elif key == ord('2'):
            text_analyzer.set_mode("interview")
        elif key == ord('3'):
            text_analyzer.set_mode("casual")
        elif key == ord('4'):
            text_analyzer.set_mode("custom")

    cap.release()
    audio_recognizer.stop()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()