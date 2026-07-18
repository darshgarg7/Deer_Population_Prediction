FROM python:3.11-slim

WORKDIR /Deer_Population_Prediction

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY . /Deer_Population_Prediction/

CMD ["python", "population_prediction.py"]

# docker build -f devcontainer/Dockerfile -t deer-population-prediction .
# docker run --rm deer-population-prediction
