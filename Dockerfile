# Base image
FROM python-3.13.5

# Prevent Python from buffering stdout/stderr
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Copy dependencies and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose Streamlit port
EXPOSE 8501

# Set environment variables for API keys (or use Docker secrets)
# ENV GOOGLE_API_KEY=your_key_here
# ENV HUGGINGFACEHUB_API_TOKEN=your_token_here

# Streamlit config (disable CORS for easier local testing)
RUN mkdir -p ~/.streamlit && \
    echo "[server]\nheadless = true\nenableCORS = false\nport = 8501" > ~/.streamlit/config.toml

# Command to run the app
CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
