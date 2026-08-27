from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "facebook/blenderbot-400M-distill"


# Load model (download on first run and reference local installation for subsequent runs)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name) # model is an instance of the class AutoModelForSeq2SeqLM
tokenizer = AutoTokenizer.from_pretrained(model_name) # tokenizer is an instance of class AutoTokenizer which optimizes your input and passes it to the language model efficiently

# Start empty. The loop reads this on its first pass, so it has to exist before
# the loop runs or the very first turn raises NameError.
conversation_history = []

while True:
    # keep only last few exchanges (prevents confusion)
    conversation_history = conversation_history[-6:]

    history_string = "\n".join(conversation_history)

    input_text = input(">")

    # This will help you exit by typing exit in the prompt
    if input_text.lower() == "exit":
        break

    # history_string: previous conversation history used to provide context
    prompt = history_string + f"\nUser: {input_text}\nBot:"

    inputs = tokenizer( #tokenizer: converts raw text into numerical tokens the model can understand
        prompt,
        return_tensors="pt", # return pytorch sensors (required by the model)
        truncation=True, # truncates input if it exceeds model limits
        max_length=512 # maximum number of tokens allowed as input
    )

    outputs = model.generate(
        **inputs, # sends the user message and chat history to the model. helps chatbot fully understand the fill conversation before replying
        max_new_tokens=60, # sets the maximum length of the reply
        no_repeat_ngram_size=3, # stops the model from repating the same 3-word phrases again and again
        repetition_penalty=1.3, # reduces repeated words in the response so the output sounds more natural
        do_sample=True, # makes the chatbot responses more random and less fixed, so replies feel more natural
        temperature=0.6, # controls how creative the response is. lower = safer answers, higher = more creative answers
        top_p=0.85 # keeps the most likely word choices when generating text which helps the response stay clear and meaningful
    )

    # tokenizer.decode(output[0]): converts the model's output from numbers (tokens) back into readable text
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    print("Bot:", response)

    conversation_history.append(f"User: {input_text}")
    conversation_history.append(f"Bot: {response}")
    print(conversation_history)
