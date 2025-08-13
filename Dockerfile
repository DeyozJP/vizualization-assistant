FROM python:3.11-slim

# Set enviroment variable to supress the prompts 
ENV DEBIAN_FRONTEND=noninteractive 

# Set working directory inside the container 
WORKDIR /app 

# Copy requiremens.txt first to leverage Docker cache 
COPY requirements.txt . 

# Install Python dependencies 
RUN pip install --no-cache-dir -r requirements.txt 


# Copy the rest of the project files into the container

COPY . .

# Expose ports for FASTAPI and Streamlit 
EXPOSE 8000 
EXPOSE 8501 

# Start FastAPI and run Streamlit in background via the scripts 
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]