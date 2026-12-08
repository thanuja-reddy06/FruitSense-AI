
from flask import Flask, render_template, request
from detector import predict, load_models

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/health")
def health():
    try:
        load_models()
        return {
            "status": "online",
            "detector": "ready",
            "classifier": "ready"
        }
    except Exception:
        return {"status": "offline"}, 503


@app.post("/predict")
def prediction():

    try:
        file = request.files.get("file")

        if not file or not file.filename:
            return {"error": "Choose an image"}, 400

        return predict(file.stream)

    except FileNotFoundError:
        return {"error": "Model files missing"}, 503

    except (ValueError, OSError):
        return {"error": "Invalid image"}, 400

    except Exception:
        app.logger.exception("Prediction failed")
        return {"error": "Prediction failed"}, 500


@app.errorhandler(413)
def too_large(error):
    return {"error": "Maximum image size is 10 MB"}, 413


if __name__ == "__main__":
    print("Loading both AI models...")
    load_models()
    print("Both AI models ready!")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
