# Use official Python image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy required files
COPY ./scripts ./scripts/
COPY ./src ./src/
COPY ./pyproject.toml ./

# Install project dependencies
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir .

# Set PYTHONPATH so your script can import from src
ENV PYTHONPATH=/app/src
ENV GIT_PYTHON_REFRESH=quiet

# Run the script
CMD ["python", "scripts/main_script.py"]
