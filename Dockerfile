FROM python:3.10

WORKDIR /app

# Install system-level dependencies
RUN apt-get update && apt-get install -y git

# Install Python packages
RUN pip install mlflow torch torchvision numpy pandas scikit-learn wandb

COPY . /app

ENV WANDB_MODE=online

ENTRYPOINT ["python"]
