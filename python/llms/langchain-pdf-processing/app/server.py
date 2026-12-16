import os
import uuid

from dotenv import load_dotenv
from flask import Flask, abort, render_template, request, send_from_directory
from model import cv_extractor

load_dotenv(dotenv_path=".env")

app = Flask(__name__)
model = cv_extractor.CVExtractorModel()

# Folder to store uploaded files temporarily
UPLOAD_FOLDER = "./uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create the uploads folder if it doesn't exist
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Only these bundled files can be picked from the "sample CV" form
SAMPLE_CVS = {"./data/cv_1.pdf", "./data/cv_2.pdf", "./data/cv_3.pdf"}


def process_cv(pdf_path):
    return model.extract(pdf_path).dict()


@app.route("/", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        # Check if a file was uploaded
        if "file" in request.files:
            file = request.files["file"]
            if file.filename != "":
                # Save the file with a unique name
                filename = str(uuid.uuid4()) + ".pdf"
                file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(file_path)

                # Process the uploaded CV
                cv_details = process_cv(file_path)

                return render_template("result.html", **cv_details, filename=filename)

        # If a sample CV was selected
        if "sample_cv" in request.form:
            sample_cv = request.form["sample_cv"]
            if sample_cv not in SAMPLE_CVS:
                abort(400, "Unknown sample CV")

            # Process the selected sample CV
            cv_details = process_cv(sample_cv)

            return render_template("result.html", **cv_details, filename=sample_cv)

    return render_template("upload.html")


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    # send_from_directory rejects paths that resolve outside the uploads folder
    return send_from_directory(
        os.path.abspath(app.config["UPLOAD_FOLDER"]),
        filename,
        mimetype="application/pdf",
        as_attachment=True,
    )


if __name__ == "__main__":
    app.run(debug=True)
