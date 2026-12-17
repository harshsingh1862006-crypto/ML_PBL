FROM python:3.13

WORKDIR /.

COPY requirements.txt .


RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY stock_lstm.keras .
COPY stock_scaler.pkl .

EXPOSE 8092

CMD ["python3", "app.py"]