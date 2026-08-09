from flask import Flask 
import requests
import json

def emotion_detector(text_to_analyze):
 # URL of the sentiment analysis service 
 url = 'https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict'

 # Constructing the request payload in the expected format myobj
 myobj = { "raw_document": { "text": text_to_analyze } }

 # Custom header specifying the model ID for the sentiment analysis service header
 header = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}

 # Sending a POST request to the sentiment analysis service header
 response = requests.post(url, json=myobj, headers = header)

 if response.status_code == 400:
    return {
        'anger': None,
        'disgust': None,
        'fear': None,
        'joy': None,
        'sadness': None,
        'dominant_emotion': None
    }

 # Converting response text into a dictionary
 formatted_response = json.loads(response.text) 

 # Getting certain keys from response
 emotions = formatted_response['emotionPredictions'][0]['emotion']
 anger = emotions['anger']
 disgust = emotions['disgust']
 fear = emotions['fear']
 joy = emotions['joy']
 sadness = emotions['sadness']
 

 # Dominant Emotion 
 dominant_emotion = max(emotions, key = emotions.get)
 

 return {'anger': anger, 'disgust': disgust, 'fear': fear, 'joy': joy, 'sadness': sadness, 'dominant_emotion': dominant_emotion}

