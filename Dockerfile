FROM python:3.10-slim

RUN apt-get update && apt-get install -y unixodbc unixodbc-dev libssl-dev build-essential python3-dev

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PORT=8080
# Use shell form so $PORT is expanded at runtime by the shell
CMD sh -c "hypercorn main:app --bind 0.0.0.0:$PORT --workers 2"

