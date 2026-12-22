from flask import Flask, render_template, request
from rag import load_chunks, retrieve, answer

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
chunks = []  # single-user demo: the current document is kept in memory


@app.route("/", methods=["GET", "POST"])
def index():
    result, passages, message = None, [], ""
    if request.method == "POST":
        try:
            pdf = request.files.get("pdf")
            question = request.form.get("question", "").strip()
            if pdf and pdf.filename:
                chunks[:] = load_chunks(pdf)
                message = f"Loaded {pdf.filename}" if chunks else "No readable text in that PDF."
            if question:
                if chunks:
                    passages = retrieve(question, chunks)
                    result = answer(question, passages)
                else:
                    message = "Upload a PDF first."
        except Exception as error:
            app.logger.exception(error)
            message = "Something went wrong. Check the file and that Ollama is running."
    return render_template("index.html", result=result, passages=passages, message=message)


if __name__ == "__main__":
    app.run()
