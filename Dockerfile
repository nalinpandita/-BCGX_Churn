# ─────────────────────────────────────────────────────────────────────────────
# Base image
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# Metadata
LABEL maintainer="BCG PowerCo Churn Team"
LABEL description="PowerCo Customer Churn Prediction — Streamlit App"

# ─────────────────────────────────────────────────────────────────────────────
# Set working directory
# ─────────────────────────────────────────────────────────────────────────────
WORKDIR /app

# ─────────────────────────────────────────────────────────────────────────────
# Install Python dependencies
# ─────────────────────────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ─────────────────────────────────────────────────────────────────────────────
# Copy project files
# ─────────────────────────────────────────────────────────────────────────────
COPY app.py .
COPY src/ ./src/
COPY data/ ./data/
COPY models/ ./models/

# ─────────────────────────────────────────────────────────────────────────────
# Streamlit configuration
# ─────────────────────────────────────────────────────────────────────────────
RUN mkdir -p /app/.streamlit
RUN echo '\
[server]\n\
port = 8501\n\
enableCORS = false\n\
enableXsrfProtection = false\n\
headless = true\n\
\n\
[browser]\n\
gatherUsageStats = false\n\
' > /app/.streamlit/config.toml

# ─────────────────────────────────────────────────────────────────────────────
# Expose Streamlit port
# ─────────────────────────────────────────────────────────────────────────────
EXPOSE 8501

# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# ─────────────────────────────────────────────────────────────────────────────
# Run the app
# ─────────────────────────────────────────────────────────────────────────────
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
