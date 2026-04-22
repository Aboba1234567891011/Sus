from pickle import encode_long

from flask import Flask,render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re
app = Flask(__name__)

sent_analyz = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

tokenizers = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
@app.route("/",methods=["GET","POST"])
def index():
    rec = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]
        result = sent_analyz(user_text)[0]
        label = result["label"]
        if label == "POSITIVE":
            rec = "хорошое"
        elif label == "NEGATIVE":
            rec = "плохое"
        else:
            rec = "нейтральное"

        value_button = request.form.get("action")

        if value_button == "film":
                ai_text = Genafilm(rec,"film")
        elif value_button == "book":
                ai_text = Genafilm(rec,"book")

        text = title_film(ai_text)
        rec = f"Под настроение {rec},мы рекомендуем {text}"
    return render_template("index.html", rec = rec, user_text=user_text)

@app.route("/sumbit",methods=["POST"])
def result():
    user_massage = request.form.get("message","")

    if not user_massage.strip():
        reply = "Ёрику нечего читать"
    else:
        reply = f"Ерик читает твой текс:{user_massage}.Скоро Ерик научится читать и ты получишь ответ"
    return render_template("result.html", user_message=user_massage, reply=reply)

def Genafilm(mood,action):
    if action == "book":
        prompt = (f"Посоветуй одну популярную книгу для человека,у которого {mood} настроение. Назови только книгу и кратко обьясни почему.")
    else:
        prompt = (f"Посоветуй одни популярный фильм для человека,у которого {mood} настроение. Назови только фильм и кратко обьясни почему.")
    inputs = tokenizers(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length = 70,
        do_sample = True,
        top_p = 0.7,
        temperature=0.5,
        num_return_sequences = 1,
    )
    text = tokenizers.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()

def title_film(gena_text):
    if not gena_text:
        return ""
    m = re.search(r'«([^»]{2,100})»', gena_text)
    if m:
        return m.group(1).strip()
    return gena_text.strip().splitlines()[0][:80].strip()


if __name__ == "__main__":
    app.run(debug=True)