FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create a directory for models if it doesn't exist (though it should be copied)
RUN mkdir -p models

# Expose port 7860 for Hugging Face Spaces
EXPOSE 7860

# Run the application
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]
