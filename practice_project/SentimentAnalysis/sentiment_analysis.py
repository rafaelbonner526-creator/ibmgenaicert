from flask import Flask
import requests
import json

def sentiment_analyzer(text_to_analyse): 
    # URL of the sentiment analysis service 
    url = 'https://sn-watson-sentiment-bert.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/SentimentPredict' 
    
    # Constructing the request payload in the expected format myobj
    myobj = { "raw_document": { "text": text_to_analyse } }

    # Custom header specifying the model ID for the sentiment analysis service header
    header = {"grpc-metadata-mm-model-id": "sentiment_aggregated-bert-workflow_lang_multi_stock"}
    
    # Sending a POST request to the sentiment analysis service header
    response = requests.post(url,json = myobj, headers = header)

    # Parsing the JSON response from the API 
    formatted_response = json.loads(response.text) 

    # Getting certain keys from response
    label = formatted_response['documentSentiment']['label']
    score = formatted_response['documentSentiment']['score']

    # Returning a dictionary containing sentiment analysis resutls 
    return {'label': label, 'score': score}



