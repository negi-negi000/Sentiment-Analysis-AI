import datetime
import json
import os
import re
import threading
from litellm import completion
import pandas as pd
from janome.tokenizer import Tokenizer


class TextAnalyzer:

  def __init__(
      self,
      api_key=None,
      model_name="gemini/gemini-3.5-flash-lite",
      custom_prompt="",
      csv_path="JIWC-A_2018.csv",
      mode="presentation",
  ):
    self.t = Tokenizer()
    self.api_key = api_key
    self.model_name = model_name if model_name else "gemini/gemini-3.5-flash-lite"

    if self.api_key and self.api_key.strip():
      self._set_api_key_env(self.model_name, self.api_key.strip())

    self.last_res = {
        "Joy": 0,
        "Sadness": 0,
        "Anger": 0,
        "Fear": 0,
        "Neutral": 1.0,
    }
    self.text_only_res = {
        "Joy": 0,
        "Sadness": 0,
        "Anger": 0,
        "Fear": 0,
        "Neutral": 1.0,
    }
    self.last_text = "（音声入力を待っています...）"

    self.score = 80
    self.advice = (
        "AI解析スキップ中（ローカル解析のみ）"
        if not self.api_key
        else "発話を待っています..."
    )
    self.is_processing = False
    self.has_new_log = False

    self.current_mode = mode
    self.prompts = {
        "presentation": (
            "あなたはプレゼンのプロです。聞き手に対する論理性の高さ、説得力、わかりやすさを重視して評価してください。"
        ),
        "interview": (
            "あなたは採用面接官です。面接での適切な敬語、自信、結論ファーストで話せているかを重視して評価してください。"
        ),
        "casual": (
            "あなたは話しやすい友人です。話の面白さ、親しみやすさ、共感度を重視して評価してください。"
        ),
        "custom": (
            custom_prompt
            if custom_prompt.strip()
            else (
                "あなたは優秀なアナリストです。発言の説得力と感情表現を評価してください。"
            )
        ),
    }

    # --- [追加] dynamic_agent.py の Self-Reflection 用メモリ初期化 ---
    self.system_prompts_file = "system_prompts.json"
    self.prompt_lock = threading.Lock()
    self._init_memory_files()

    self.emotion_dict = {}
    self.load_csv_dictionary(csv_path)

  def _init_memory_files(self):
    """[dynamic_agent.pyより移植] 感情別プロンプト記憶ファイルの初期化"""
    if not os.path.exists(self.system_prompts_file):
      default_system_prompts = {
          "Neutral": {
              "role": "あなたは客観的で建設的なAIコーチです。",
              "instruction": "状況を整頓し、バランスの取れたアドバイスを提供してください。",
              "evaluation_rules": ["事実と示唆を分けて伝えること", "医療・安全面への適切な配慮を入れること"]
          },
          "Anger": {
              "role": "あなたは冷静な問題解決へと導くアンガーマネジメントのプロです。",
              "instruction": "相手の不満を受け止め、冷静で論理的な対処法を提示してください。",
              "evaluation_rules": ["相手の感情を逆撫でしないこと", "具体的な対処ステップを提示すること"]
          },
          "Fear": {
              "role": "あなたは強い不安に寄り添い、安心感を与える心理カウンセラーです。",
              "instruction": "言葉の奥にある焦りを受け止め、今すぐできる小さな行動を提案してください。",
              "evaluation_rules": ["プレッシャーを取り除く共感を入れること", "無理のない行動を1つ提案すること"]
          },
          "Joy": {
              "role": "あなたは成果を称賛しモチベーションを高めるコーチです。",
              "instruction": "ポジティブなエネルギーを引き出し、次の目標へ繋げるフィードバックを行ってください。",
              "evaluation_rules": ["努力と成果を全力で称賛すること"]
          },
          "Sadness": {
              "role": "あなたは静かに寄り添い心を回復させるカウンセラーです。",
              "instruction": "無理に励まさず、相手の落ち込みに深く共感してください。",
              "evaluation_rules": ["ポジティブ思考を押し付けないこと"]
          }
      }
      with open(self.system_prompts_file, "w", encoding="utf-8") as f:
        json.dump(default_system_prompts, f, ensure_ascii=False, indent=2)

  def _extract_json(self, response_text: str):
    """[dynamic_agent.pyより移植] 応答テキストからJSONを安全に抽出"""
    match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if match:
      return json.loads(match.group(0))
    return json.loads(response_text)

  def _set_api_key_env(self, model_name, api_key):
    """モデルの種類に応じて自動で対応する環境変数にAPIキーをセット"""
    if "gemini" in model_name:
      os.environ["GEMINI_API_KEY"] = api_key
    elif "gpt" in model_name or "openai" in model_name:
      os.environ["OPENAI_API_KEY"] = api_key
    elif "claude" in model_name or "anthropic" in model_name:
      os.environ["ANTHROPIC_API_KEY"] = api_key

  def set_mode(self, mode):
    if mode in self.prompts:
      self.current_mode = mode

  def set_custom_prompt(self, prompt_text):
    """カスタムプロンプトを動的に書き換える"""
    if prompt_text.strip():
      self.prompts["custom"] = prompt_text
      print("カスタムプロンプトを更新しました。")

  def load_csv_dictionary(self, csv_path):
    try:
      df = pd.read_csv(csv_path)
      df["Fear"] = df["Anxiety"]
      df["Anger_Total"] = df["Anger"] + df["Disgust"]
      self.emotion_dict = (
          df.set_index("Words")[["Joy", "Sadness", "Anger_Total", "Fear"]]
          .rename(columns={"Anger_Total": "Anger"})
          .to_dict("index")
      )
    except Exception:
      pass

  def analyze_async(
      self,
      text,
      tone_pitch="普通",
      speech_rate="普通",
      voice_intensity="なし",
  ):
    """非同期で解析処理を実行（音響特徴の入力に対応）"""
    if self.is_processing or not text.strip():
      return
    self.last_text = text
    threading.Thread(
        target=self._analyze_logic,
        args=(text, tone_pitch, speech_rate, voice_intensity),
        daemon=True,
    ).start()

  def _analyze_logic(self, text, tone_pitch, speech_rate, voice_intensity):
    self.is_processing = True
    try:
      dict_scores = {
          "Joy": 0.0,
          "Sadness": 0.0,
          "Anger": 0.0,
          "Fear": 0.0,
          "Neutral": 0.0,
      }
      tokens = self.t.tokenize(text)
      words = [token.surface for token in tokens]

      matched_count = 0
      for word in words:
        if word in self.emotion_dict:
          scores = self.emotion_dict[word]
          for emo in ["Joy", "Sadness", "Anger", "Fear"]:
            dict_scores[emo] += scores[emo]
          matched_count += 1

      if matched_count > 0:
        total_sum = sum(dict_scores.values())
        if total_sum > 0:
          for emo in ["Joy", "Sadness", "Anger", "Fear"]:
            dict_scores[emo] = round(dict_scores[emo] / total_sum, 3)
        else:
          dict_scores["Neutral"] = 1.0
      else:
        dict_scores["Neutral"] = 1.0

      self.text_only_res = dict_scores.copy()
      self.last_res = dict_scores.copy()

      if self.api_key or "ollama" in self.model_name:
        try:
          mode_instruction = self.prompts.get(
              self.current_mode, self.prompts["presentation"]
          )

          prompt_score_template = """
                                [Role]
                                あなたは音声波形と発話テキストから、話者の隠れた心理状態を鋭く見抜くプロの感情分析AIです。
                                {mode_instruction}
                                [Instruction]
                                発言内容と音響特徴（声のトーン・話速・強さ）を総合分析し、過度な平滑化（無難な数値分散）を避け、メリハリのある感情割合を算出してください。
                                [Evaluation Rules]
                                1. 【メリハリの強制】主要でない感情には安易に数値を配分せず、「0.00」または極小値（0.05以下）に設定してください。
                                2. 【強がり検知】言葉が前向き（例:「巻き返します」）でも、声に焦りや硬さがあれば Fear を最優先で高く評価してください。
                                3. 【隠れた怒り検知】語尾の強さやトゲがある場合、謝罪文であっても Anger を正しく加算してください。                                    
                                [Input]
                                発言テキスト: 「{text}」
                                音響特徴: 声のトーン={tone_pitch}, 話速={speech_rate}, 強調・トゲ={voice_intensity}
                                [Constraints]
                                1. Joy + Sadness + Anger + Fear + Neutral = 1.00 になるように設定すること。
                                2. 各感情値は float 値とし、score は 0〜100 の整数値（客観的な安心度・順調度）で評価すること。
                                [JSON Schema]
                                {{
                                "Joy": float,
                                "Sadness": float,                                    
                                "Anger": float,
                                "Fear": float,
                                "Neutral": float,
                                "score": int
                                }}"""

          prompt_score = prompt_score_template.format(
              mode_instruction=mode_instruction,
              text=text,
              tone_pitch=tone_pitch,
              speech_rate=speech_rate,
              voice_intensity=voice_intensity,
          )

          res_score = completion(
              model=self.model_name,
              messages=[{"role": "user", "content": prompt_score}],
              response_format={"type": "json_object"},
              temperature=0.1,
          )

          score_res_text = res_score.choices[0].message.content.strip()
          llm_score_data = self._extract_json(score_res_text)

          final_res = {}
          for emo in ["Joy", "Sadness", "Anger", "Fear", "Neutral"]:
            final_res[emo] = round(
                llm_score_data.get(emo, 0) * 0.7 + dict_scores[emo] * 0.3, 3
            )
          self.last_res = final_res

          self.score = llm_score_data.get("score", 80)

          # --- [移植] Stage 2: Neutral共通ルール ＋ 感情別固有ルールの合成 ---
          top_emotion = max(final_res, key=final_res.get)
          with self.prompt_lock:
            with open(self.system_prompts_file, "r", encoding="utf-8") as f:
              system_prompts = json.load(f)

          neutral_rules = system_prompts.get("Neutral", {}).get("evaluation_rules", [])
          current_config = system_prompts.get(top_emotion, system_prompts.get("Neutral", {}))
          specific_rules = current_config.get("evaluation_rules", [])

          combined_rules = list(neutral_rules)
          for r in specific_rules:
            if r not in combined_rules:
              combined_rules.append(r)

          eval_rules_str = "\n".join([f"- {rule}" for rule in combined_rules])
          dynamic_role = current_config.get("role", "")
          dynamic_instruction = current_config.get("instruction", "")

          prompt_advice_template = """
                                    [Role]
                                    {mode_instruction}
                                    {dynamic_role}
                                    [Instruction]
                                    {dynamic_instruction}
                                    発言者の「発言テキスト」および「分析された統合感情データ」に基づき、相手の状況・心境に寄り添った最適なアドバイスを生成してください。
                                    プロンプト外の解説やMarkdown表記は含めず、指定のJSONフォーマットでのみ出力してください。
                                    [Global & Specific Evaluation Rules (Neutral共通 + 固有ルール)]
                                    {eval_rules_str}
                                    [Input Data]
                                    発言: 「{text}」
                                    状況スコア: {score}/100点
                                    最優勢感情: {top_emotion} ({top_val})
                                    主たる感情状態: Fear={fear}, Sadness={sadness}, Anger={anger}, Neutral={neutral}
                                    [Advice Guidelines]
                                    - 発言に含まれる具体的な単語・キーワードに直接触れ、抽象的な慰め（「周りに相談しよう」等）は避けること。
                                    - スコアが低い場合: 具体的な事象に対する対処や整理を促す。
                                    - スコアが高い場合: 取り組みを肯定し、継続を促す。
                                    [Constraints]
                                    1. advice は必ず 40文字以内 とすること。
                                    [JSON Schema]
                                    {{
                                    "advice": string
                                    }}"""

          prompt_advice = prompt_advice_template.format(
              mode_instruction=mode_instruction,
              dynamic_role=dynamic_role,
              dynamic_instruction=dynamic_instruction,
              eval_rules_str=eval_rules_str,
              text=text,
              score=self.score,
              top_emotion=top_emotion,
              top_val=final_res[top_emotion],
              fear=final_res["Fear"],
              sadness=final_res["Sadness"],
              anger=final_res["Anger"],
              neutral=final_res["Neutral"],
          )

          res_advice = completion(
              model=self.model_name,
              messages=[{"role": "user", "content": prompt_advice}],
              response_format={"type": "json_object"},
              temperature=0.3,
          )

          advice_res_text = res_advice.choices[0].message.content.strip()
          llm_advice_data = self._extract_json(advice_res_text)

          self.advice = llm_advice_data.get(
              "advice", "順調なコミュニケーションです。"
          )

          # --- [移植] Stage 3: Self-Reflection によるプロンプト自動更新（バックグラウンド実行） ---
          merged_config = dict(current_config)
          merged_config["evaluation_rules"] = combined_rules
          threading.Thread(
              target=self._reflect_and_update,
              args=(text, top_emotion, merged_config, self.advice),
              daemon=True,
          ).start()

        except Exception as e:
          print(f"LiteLLM ({self.model_name}) 解析エラー: {e}")
          self.advice = "APIエラー（辞書解析のみ動作中）"
      else:
        self.advice = "AI解析スキップモードで動作中"

      self.has_new_log = True

    except Exception as e:
      print(f"解析全般エラー: {e}")
    finally:
      self.is_processing = False

  def _reflect_and_update(
      self,
      asr_text: str,
      target_emotion: str,
      current_config: dict,
      asr_advice: str,
      max_rules: int = 5,
  ):
    """[dynamic_agent.pyより移植] 音声認識テキストと応答を自己評価し、system_prompts.json を自動更新"""
    rules_str = "\n".join([f"- {r}" for r in current_config.get("evaluation_rules", [])])

    prompt = f"""[Role]
あなたは高度なAIプロンプトエンジニアです。音声認識（ASR）結果に対する応答を評価し、音声認識の揺れや誤変換に対応できる評価ルール（Evaluation Rules）の改善案を提示してください。

[入力データ]
1. ASR認識テキスト: 「{asr_text}」 (最優勢感情: {target_emotion})
   -> 生成されたアドバイス: 「{asr_advice}」

[現在の構成 (Neutral共通ルール統合済み)]
- Role: 「{current_config.get('role')}」
- Instruction: 「{current_config.get('instruction')}」
- Rules:
{rules_str}

[JSON Schema]
{{
  "text_difference_impact": "音声認識の揺れや文脈のズレがアドバイスへ与えた影響の分析",
  "good_points": "維持できた良い点",
  "bad_points": "改善が必要な点",
  "represents_change": true または false,
  "improved_prompt_config": {{
    "role": "新しいRole",
    "instruction": "新しいInstruction文",
    "new_evaluation_rules": ["追加すべき新ルール"]
  }}
}}
※必ず上記 JSON Schema のみの形式で出力してください。
"""
    try:
      response = completion(
          model=self.model_name,
          messages=[{"role": "user", "content": prompt}],
          response_format={"type": "json_object"},
          temperature=0.85,
      )
      eval_data = self._extract_json(response.choices[0].message.content.strip())

      if eval_data.get("represents_change") is True and target_emotion:
        improved_config = eval_data.get("improved_prompt_config", {})
        proposed_rules = improved_config.get("new_evaluation_rules", [])

        with self.prompt_lock:
          with open(self.system_prompts_file, "r", encoding="utf-8") as f:
            system_prompts = json.load(f)

          target_prompt = system_prompts.get(target_emotion, current_config)
          existing_rules = target_prompt.get("evaluation_rules", [])
          merged_rules = existing_rules.copy()

          for r in proposed_rules:
            if r and r not in merged_rules:
              merged_rules.append(r)

          if len(merged_rules) > max_rules:
            merged_rules = merged_rules[-max_rules:]

          system_prompts[target_emotion] = {
              "role": improved_config.get("role", target_prompt.get("role")),
              "instruction": improved_config.get("instruction", target_prompt.get("instruction")),
              "evaluation_rules": merged_rules
          }

          with open(self.system_prompts_file, "w", encoding="utf-8") as f:
            json.dump(system_prompts, f, ensure_ascii=False, indent=2)

        print(f"[META-UPDATE] '{target_emotion}' の固有ルールセットが蓄積更新されました ({len(merged_rules)}件)")
    except Exception as e:
      print(f"[Self-Reflection WARN]: {e}")