import os, re
import streamlit as st
import torch
from lemminflect import getAllInflections
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_ID = os.environ.get("MODEL_ID", "emantahir123/commongen-bart-base")


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).float().eval()
    return tokenizer, model


def word_forms(word):
    forms = {word, word + "s", word + "es", word + "ed", word + "d", word + "ing"}
    for group in getAllInflections(word).values():
        forms.update(f.lower() for f in group)
    return forms


st.title("Keywords to Sentence")
st.write("Type 3 to 5 keywords, separated by commas, and get one sentence.")
st.caption("Eman Tahir · FA24-BSE-034")

with st.form("keywords_form"):
    text = st.text_input("Keywords", placeholder="lake, paddle, canoe")
    clicked = st.form_submit_button("Generate", type="primary")

if clicked:
    text = text.lower()
    parts = text.split(",") if "," in text else text.split()
    words = [p.strip() for p in parts if p.strip()]
    if not 2 <= len(words) <= 8:
        st.warning("Please type 3 to 5 keywords, separated by commas.")
    else:
        tokenizer, model = load_model()
        enc = tokenizer("generate a sentence with: " + ", ".join(words), return_tensors="pt",
                        truncation=True, max_length=64)
        with st.spinner("Writing..."), torch.no_grad():
            out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 num_beams=5, max_new_tokens=40, early_stopping=True)
        sentence = tokenizer.decode(out[0], skip_special_tokens=True).strip()
        tokens = set(re.findall(r"[a-z]+", sentence.lower()))
        missing = [w for w in words if not (word_forms(w) & tokens)]
        st.success(sentence)
        report = f"{len(words) - len(missing)} of {len(words)} keywords used"
        if missing:
            report += " | missing: " + ", ".join(missing)
        st.write(report)
