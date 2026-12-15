FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Копируем requirements.txt из корня (где мы сейчас находимся)
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt

# Копируем весь остальной проект
COPY app ./app
COPY trained_models/xgboost_tuned/bundle ./trained_models/xgboost_tuned/bundle

# Переходим в папку с manage.py
WORKDIR /app/app

RUN python manage.py collectstatic --noinput

CMD ["sh", "-c", "python manage.py migrate --noinput && exec gunicorn --bind 0.0.0.0:8000 --worker-class gthread --workers 2 --threads 4 config.wsgi:application"]
