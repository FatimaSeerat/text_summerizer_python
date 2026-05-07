from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer
from transformers import pipeline
import os
import uuid
import logging
import torch


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


UPLOAD_FOLDER = 'uploads' 
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


device = 0 if torch.cuda.is_available() else -1 
abstract_summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=device)

tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
MAX_TOKENS = tokenizer.model_max_length 


def count_tokens(text):
    return len(text.split())


def abstract_summarization(text, length_type, max_length=50, min_length=25, temperature=3.0, top_k=40, top_p=0.75):
    length_options = {
        "1": (50, 20), 
        "2": (100, 50),
        "3": (200, 100)
    }
    max_length, min_length = length_options.get(length_type, (100, 50)) 
    
   
    inputs = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=1024, padding=True)

   
    input_length = inputs.shape[1] 
    if input_length < min_length:
        return f"Input is too short. Please provide at least {min_length} tokens for generating a summary."

   
    summary_ids = abstract_summarizer.model.generate(
        inputs,
        max_length=max_length,
        min_length=min_length,
        num_beams=4,        
        do_sample=True,     
        temperature=temperature, 
        top_k=top_k,        
        top_p=top_p,        
        no_repeat_ngram_size=3 
    )
    
   
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    if summary[-1] not in [".", "!", "?"]:
        summary += "."
    return summary

def extractive_summarization(text, length_type="2", max_length=50, min_length=25):
    
    length_options = {
    "1": (50, 10), 
    "2": (100, 25),
    "3": (200, 50)
}

    max_length, min_length = length_options.get(length_type, (100, 50))
    
    if len(text.strip()) < 20:
        return "Text is too short to summarize meaningfully."
    
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    
    summary = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
    
    summary_text = summary[0]['summary_text']
    
    summary_words = summary_text.split()
    
    if len(summary_words) > max_length:
        summary_text = " ".join(summary_words[:max_length])
    
    if len(summary_text.split()) < min_length:
        return summary_text  
    
    if summary_text[-1] not in [".", "!", "?"]:
        summary_text += "."

    return summary_text

def read_file(file):
    try:
       
        unique_filename = f"{uuid.uuid4()}_{file.filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(file_path)

       
        if not file.filename.endswith('.txt'):
            return "Invalid file type. Please upload a .txt file."

       
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        logger.info("File content read: %s", content[:100]) 
        return content
    except Exception as e:
        logger.error("Error reading file: %s", str(e))
        return f"Error reading file: {str(e)}"


@app.route("/", methods=["GET", "POST"])
def index():
    summary = ""
    text = ""
    choice = ""
    length_type = ""

    if request.method == "POST":
        choice = request.form.get("summarization_type")
        length_type = request.form.get("length_type", "2") 
        text = request.form.get("text", "").strip()

       
        file = request.files.get("file")
        if file:
            logger.info("File uploaded: %s", file.filename) 
            text = read_file(file) 

       
        if not text:
            summary = "Please provide text to summarize."
        elif count_tokens(text) > MAX_TOKENS:
            summary = f"Input text exceeds the maximum token limit of {MAX_TOKENS} tokens. Please shorten the text."
        else:
            try:
                if choice == "1": 
                    summary = abstract_summarization(text, length_type)
                elif choice == "2": 
                    summary = extractive_summarization(text)
                else:
                    summary = "Invalid choice! Please select a summarization type."
            except Exception as e:
                logger.error("Error during summarization: %s", str(e))
                summary = f"An error occurred during summarization: {str(e)}"

    return render_template("index.html", summary=summary, text=text, choice=choice, length_type=length_type)


if __name__ == "__main__":
    app.run(debug=True)
